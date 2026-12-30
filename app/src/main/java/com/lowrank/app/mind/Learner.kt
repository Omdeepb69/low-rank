package com.lowrank.app.mind

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.setValue
import com.lowrank.app.data.Card
import com.lowrank.app.data.Content
import com.lowrank.app.data.Store

/**
 * What we believe about the learner, and why.
 *
 * Each node carries four separate estimates, because being able to explain attention, to derive its shapes,
 * to build it and to repair a broken version are four different abilities. Recall fades with time, so the
 * strength shown in the matrix cools down unless it is used.
 */
class Learner(val content: Content, val store: Store, val clock: () -> Long = System::currentTimeMillis) {
    enum class Facet(val id: String, val says: String) {
        Explain("explain", "explain it"), Derive("derive", "work out its shapes and maths"), Build("build", "build it"), Fix("fix", "repair it");
        companion object { fun of(id: String) = entries.first { it.id == id } }
    }

    class Estimate(var m: Double = 0.0, var n: Double = 0.0)
    class NodeState { val facets = Array(4) { Estimate() }; var seen = false; var last = 0L }

    /** Bumped after every change, so Compose reads stay current. */
    var version by mutableIntStateOf(0); private set

    private val states = HashMap<String, NodeState>()
    val cards = HashMap<String, Store.CardState>()
    val work = HashMap<String, Store.Work>()
    val progress = HashMap<String, Store.Progress>()
    var claims: Set<String> = emptySet(); private set
    private val errors = ArrayDeque<Triple<String, String, Long>>()   // tag, node, time

    init { reload() }

    fun reload() {
        states.clear(); cards.clear(); work.clear(); progress.clear(); errors.clear()
        store.evidence().forEach(::apply)
        store.cards().forEach { cards[it.id] = it }
        store.work().forEach { work[it.problem] = it }
        store.progress().forEach { progress[it.session] = it }
        claims = store.claims()
        version++
    }

    private fun apply(e: Store.Evidence) {
        val s = states.getOrPut(e.node) { NodeState() }
        val f = s.facets[Facet.of(e.facet).ordinal]
        // The first pieces of evidence move the estimate a lot, later ones less.
        val k = e.weight / (e.weight + minOf(f.n, 2.0))
        f.m += k * (e.score - f.m)
        f.n += e.weight
        s.last = maxOf(s.last, e.at)
        if (e.score < .5 && e.tag.isNotEmpty() && e.tag !in setOf("todo", "syntax")) {
            errors.addLast(Triple(e.tag, e.node, e.at))
            if (errors.size > 60) errors.removeAt(0)
        }
    }

    fun record(node: String, facet: Facet, score: Double, weight: Double, tag: String = "", source: String = "") {
        if (node !in content.nodes) return
        val e = Store.Evidence(node, facet.id, score.coerceIn(0.0, 1.0), weight, tag, source, clock())
        store.addEvidence(e)
        apply(e)
        if (node in claims && score < .4 && weight >= .5) { store.unclaim(node); claims = claims - node }
        version++
    }

    fun claim(nodes: Collection<String>) {
        store.claim(nodes, clock())
        claims = claims + nodes
        // A claim is tested, not trusted: its cards come up over the next days.
        val now = clock()
        nodes.flatMap { content.cardsOf[it].orEmpty().take(1) }.forEachIndexed { i, c ->
            if (c.id !in cards) save(Store.CardState(c.id, 3.0, 5.0, now, now + (i / 12) * Fsrs.DAY, 0, 0))
        }
        version++
    }

    // ---- memory

    private fun save(c: Store.CardState) { cards[c.id] = c; store.putCard(c) }

    fun introduce(node: String) {
        val now = clock()
        content.cardsOf[node].orEmpty().forEach { if (it.id !in cards) save(Store.CardState(it.id, 0.0, 0.0, 0, now + 8 * 3_600_000L, 0, 0)) }
        version++
    }

    fun due(now: Long = clock()): List<Card> {
        val list = cards.values.filter { it.due <= now }.sortedBy { it.due }.mapNotNull { content.cards[it.id] }
        return interleave(list) { it.node.substringBefore('.') }
    }

    /** A question about something the learner only said they know. It is a check, not a memory about to fade. */
    fun unchecked(card: Card) = card.node in claims && !touched(card.node) && (cards[card.id]?.reps ?: 0) == 0

    fun nextInterval(card: Card, g: Fsrs.Grade): Long {
        val (m, now) = memoryAfter(card, g) to clock()
        return Fsrs.due(now, m, g) - now
    }

    private fun memoryAfter(card: Card, g: Fsrs.Grade): Fsrs.Memory {
        val c = cards[card.id]
        return if (c == null || c.reps == 0) Fsrs.first(g)
        else Fsrs.next(Fsrs.Memory(c.stability, c.difficulty), (clock() - c.last) / Fsrs.DAY.toDouble(), g)
    }

    fun grade(card: Card, g: Fsrs.Grade) {
        val now = clock()
        val old = cards[card.id]
        val m = memoryAfter(card, g)
        save(Store.CardState(card.id, m.stability, m.difficulty, now, Fsrs.due(now, m, g), (old?.reps ?: 0) + 1, (old?.lapses ?: 0) + if (g == Fsrs.Grade.Forgot) 1 else 0))
        val score = when (g) { Fsrs.Grade.Forgot -> 0.0; Fsrs.Grade.Hard -> .6; Fsrs.Grade.Good -> .9; Fsrs.Grade.Easy -> 1.0 }
        record(card.node, Facet.of(card.facet), score, .5, if (score < .5) "concept" else "", "card")
    }

    // ---- estimates

    fun facet(node: String, f: Facet): Estimate? = states[node]?.facets?.get(f.ordinal)?.takeIf { it.n > 0 }
    fun touched(node: String) = states.containsKey(node)

    private fun retention(node: String, now: Long): Double {
        val own = content.cardsOf[node].orEmpty().mapNotNull { cards[it.id] }.filter { it.reps > 0 }
        if (own.isNotEmpty()) return own.sumOf { Fsrs.recall((now - it.last) / Fsrs.DAY.toDouble(), it.stability) } / own.size
        val last = states[node]?.last ?: return 0.0
        return Fsrs.recall((now - last) / Fsrs.DAY.toDouble(), 12.0)
    }

    /** Skill without forgetting, 0 to 1. Building counts most, and a facet never tried counts as unknown. */
    fun skill(node: String): Double {
        val s = states[node] ?: return if (node in claims) .55 else 0.0
        val hasCode = content.problemsOf[node].orEmpty().isNotEmpty()
        val weights = doubleArrayOf(.3, .15, if (hasCode) .45 else 0.0, .1)
        var num = 0.0; var den = 0.0
        s.facets.forEachIndexed { i, e ->
            val expected = i == 0 || (i == 2 && hasCode)
            if (e.n > 0 || expected) { den += weights[i]; num += weights[i] * e.m * minOf(1.0, .5 + e.n / 2) }
        }
        val v = if (den == 0.0) 0.0 else num / den
        return if (node in claims) maxOf(v, .55) else v
    }

    /** Skill that is still there today. This is the temperature of a cell. */
    fun strength(node: String, now: Long = clock()): Double = if (touched(node)) skill(node) * retention(node, now) else skill(node)

    fun ready(node: String) = content.nodes[node]?.needs.orEmpty().all { skill(it) >= KNOWN }
    fun missing(node: String) = content.nodes[node]?.needs.orEmpty().filter { skill(it) < KNOWN }

    data class Gap(val node: String, val strong: Facet, val weak: Facet)

    /** Nodes where one ability runs ahead of another. These get targeted practice instead of another lesson. */
    fun gaps(): List<Gap> = states.keys.mapNotNull { id ->
        val known = Facet.entries.filter { (facet(id, it)?.m ?: 0.0) >= .65 }
        val strong = known.firstOrNull() ?: return@mapNotNull null
        val open = content.problemsOf[id].orEmpty().any { !solved(it.id) }
        val weak = when {
            (facet(id, Facet.Build)?.m ?: 0.0) < .5 && open -> Facet.Build
            (facet(id, Facet.Explain)?.m ?: 0.0) < .5 && Facet.Build in known -> Facet.Explain
            facet(id, Facet.Fix).let { it != null && it.m < .5 } -> Facet.Fix
            else -> return@mapNotNull null
        }
        if (strong == weak) null else Gap(id, strong, weak)
    }.sortedBy { content.order[it.node] }

    data class Residual(val tag: String, val count: Int, val nodes: List<String>)

    /** Recent mistakes by kind, newest counting most: what is left unexplained after everything learned. */
    fun residuals(): List<Residual> {
        val now = clock()
        return errors.groupBy { it.first }.map { (tag, l) ->
            Triple(tag, l, l.sumOf { Math.pow(.5, (now - it.third) / (10.0 * Fsrs.DAY)) })
        }.sortedByDescending { it.third }.map { (tag, l, _) -> Residual(tag, l.size, l.map { it.second }.distinct()) }
    }

    // ---- problems and sessions

    fun solved(problem: String) = (work[problem]?.solved ?: 0L) > 0
    fun finished(session: String) = (progress[session]?.done ?: 0L) > 0

    fun saveWork(w: Store.Work) { work[w.problem] = w; store.putWork(w); version++ }
    fun saveCode(problem: String, code: String) {
        val w = work[problem] ?: Store.Work(problem, code, 0, 0, 0, false, 0)
        val n = w.copy(code = code, at = clock()); work[problem] = n; store.putWork(n)
    }

    fun saveProgress(p: Store.Progress) { progress[p.session] = p; store.putProgress(p); version++ }

    companion object {
        const val KNOWN = .3
        val TAGS = mapOf(
            "shape" to "axes that do not fit", "view" to "memory layout", "index" to "wrong positions", "dtype" to "number types",
            "numerics" to "overflow and rounding", "sign" to "flipped signs", "grad" to "lost gradients", "api" to "names and arguments",
            "logic" to "program logic", "math" to "missing factors", "concept" to "the idea itself", "init" to "starting values",
            "mask" to "masking", "perf" to "slow code", "leak" to "information leaks",
        )

        /** Spread equal keys apart so that neighbours differ. */
        fun <T> interleave(items: List<T>, key: (T) -> String): List<T> {
            val lanes = items.groupBy(key).values.map { ArrayDeque(it) }.toMutableList()
            val out = ArrayList<T>(items.size)
            while (lanes.isNotEmpty()) {
                lanes.forEach { it.removeFirstOrNull()?.let(out::add) }
                lanes.removeAll { it.isEmpty() }
            }
            return out
        }
    }
}
