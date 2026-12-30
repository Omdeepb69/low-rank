package com.lowrank.app.mind

import com.lowrank.app.data.Content
import com.lowrank.app.data.ProblemMeta
import com.lowrank.app.data.SessionMeta
import com.lowrank.app.mind.Learner.Companion.KNOWN
import com.lowrank.app.mind.Learner.Facet

/** Turns the learner model into the next few minutes, with a reason for every choice. */
class Planner(private val content: Content, private val mind: Learner) {

    enum class Kind(val label: String) { Recall("Recall"), Learn("Learn"), Build("Build"), Paper("Paper"), Check("Quick check"); val asks get() = this == Recall || this == Check }
    data class Item(val kind: Kind, val id: String, val title: String, val minutes: Int, val why: String, val node: String)
    data class Plan(val headline: String, val items: List<Item>) { val minutes get() = items.sumOf { it.minutes } }

    data class Goal(val id: String, val name: String, val about: String, val targets: (Content) -> List<String>)

    companion object {
        val GOALS = listOf(
            Goal("all", "Everything", "Every node in the matrix") { c -> c.core.nodes.map { it.id } },
            Goal("llm", "Language models", "Build, tune and serve transformers") { c ->
                c.core.nodes.filter { it.land in setOf("tfm", "llm", "infer") }.map { it.id } },
            Goal("gen", "Vision and generation", "Images, diffusion, multimodal models") { c ->
                c.core.nodes.filter { it.land in setOf("vision", "gen", "multi") }.map { it.id } + "noise.research" },
            Goal("sys", "Systems", "GPUs, distributed training, inference") { c ->
                c.core.nodes.filter { it.land in setOf("gpu", "dist", "infer") }.map { it.id } },
            Goal("research", "Research", "Read, reproduce and extend papers") { c ->
                c.core.nodes.filter { it.land == "research" }.map { it.id } + listOf("compose.llm", "noise.gen", "measure.torch") },
        )
        private val STAGES = listOf("predict", "complete", "component", "scratch", "torch", "debug", "optimize", "combine", "blind")
        const val CARD_SECONDS = 25
        const val CHECKS = 5
    }

    fun goal(): Goal = GOALS.firstOrNull { it.id == mind.store.get("goal", "all") } ?: GOALS[0]
    fun route(): Set<String> = content.closure(goal().targets(content))

    data class Remaining(val nodes: Int, val of: Int, val minutes: Int)

    /** What is left on the shortest route to the goal. */
    fun remaining(): Remaining {
        val r = route()
        val open = r.filter { mind.skill(it) < KNOWN }.toSet()
        val sessions = content.core.sessions.filter { s -> !s.isPaper && !mind.finished(s.id) && s.teaches.any { it in open } }
        return Remaining(open.size, r.size, sessions.sumOf { it.minutes + it.problems.sumOf { p -> if (mind.solved(p)) 0 else content.problems[p]?.minutes ?: 0 } })
    }

    fun nextSession(skip: Set<String> = emptySet()): SessionMeta? {
        val started = content.core.sessions.filter { it.id !in skip && !mind.finished(it.id) && (mind.progress[it.id]?.step ?: 0) > 0 }
            .maxByOrNull { mind.progress[it.id]!!.at }
        if (started != null) return started
        val route = route()
        val open = content.core.sessions.filter { s ->
            s.id !in skip && !s.isPaper && !mind.finished(s.id) && s.teaches.any { it in route && mind.skill(it) < KNOWN }
        }
        // Fewest missing foundations first, then graph order. A session may teach its own prerequisites.
        return open.minByOrNull { s ->
            val lacking = s.teaches.flatMap { mind.missing(it) }.count { it !in s.teaches }
            lacking * 1000 + s.teaches.minOf { content.order[it] ?: 0 }
        }
    }

    /** The best next problem on known ground: gentle enough to be solvable, hard enough to teach. */
    fun nextProblem(node: String? = null, preferTag: String? = null, skip: Set<String> = emptySet(), avoidIdea: String? = null): ProblemMeta? =
        content.core.problems.filter { p ->
            p.id !in skip && !mind.solved(p.id) && (node == null || p.node == node || node in p.also) &&
                (node != null || (mind.touched(p.node) || p.node in mind.claims)) && p.node.substringBefore('.') != avoidIdea
        }.minByOrNull { p ->
            val skill = mind.skill(p.node)
            val target = 2 + 6 * skill                      // desired load grows with skill
            var cost = kotlin.math.abs(p.load - target) + STAGES.indexOf(p.stage) * .15
            if (node != null && p.node != node) cost += 4.0        // only when the node has nothing of its own
            if (preferTag != null && preferTag in p.tags) cost -= 2.5
            if ((mind.work[p.id]?.attempts ?: 0) > 0) cost -= 1.0  // finish what was started
            cost
        }

    fun plan(budget: Int): Plan {
        val items = ArrayList<Item>()
        var left = budget
        val (checks, recall) = mind.due().partition(mind::unchecked)
        val due = recall.size
        if (due > 0) {
            val n = minOf(due, maxOf(4, budget * 60 / 4 / CARD_SECONDS))
            val m = maxOf(1, Math.round(n * CARD_SECONDS / 60f))
            items += Item(Kind.Recall, "$n", if (n == 1) "1 question" else "$n questions", m,
                if (due > n) "The $n most urgent of $due. Each is close to being forgotten, which is when recall helps most." else "These are close to being forgotten, which is when recall helps most.", recall.first().node)
            left -= m
        }
        val gap = mind.gaps().firstOrNull()
        val gapProblem = gap?.takeIf { it.weak == Facet.Build || it.weak == Facet.Fix }?.let { nextProblem(it.node) }
        val session = nextSession()
        var fresh: Item? = null
        if (session != null) {
            val p = mind.progress[session.id]
            val resumed = p != null && p.step > 0
            val m = if (resumed) maxOf(3, session.minutes * (session.blocks - p!!.step) / maxOf(1, session.blocks)) else session.minutes
            val known = session.teaches.map { it.substringBefore('.') }.distinct()
                .firstOrNull { idea -> content.core.nodes.any { it.idea == idea && it.id !in session.teaches && mind.touched(it.id) } }
            fresh = Item(if (session.isPaper) Kind.Paper else Kind.Learn, session.id, session.title, m,
                when {
                    resumed -> "You stopped at step ${p!!.step} of ${session.blocks}."
                    known != null -> "You already know this idea: ${content.ideas[known]!!.name.lowercase()}. Here it does a new job."
                    else -> session.hook
                }, session.teaches.first())
        }
        if (gapProblem != null && gapProblem.minutes <= left + 5) {
            items += Item(Kind.Build, gapProblem.id, gapProblem.title, gapProblem.minutes,
                "You can ${gap.strong.says}. Now ${gap.weak.says}.", gapProblem.node)
            left -= gapProblem.minutes
        }
        if (fresh != null && (left >= fresh.minutes * 2 / 3 || items.none { !it.kind.asks })) { items += fresh; left -= fresh.minutes }
        val tag = mind.residuals().firstOrNull()?.takeIf { it.count >= 3 }?.tag
        while (left >= 5) {
            val used = items.map { it.id }.toSet()
            val p = nextProblem(preferTag = tag, skip = used, avoidIdea = items.lastOrNull()?.node?.substringBefore('.')) ?: break
            if (p.minutes > left + 4) break
            items += Item(Kind.Build, p.id, p.title, p.minutes,
                if (tag != null && tag in p.tags) "Your recent mistakes are mostly ${Learner.TAGS[tag]}. This one trains exactly that." else "A different idea on purpose: switching makes you choose the method yourself.", p.node)
            left -= p.minutes
        }
        // What the learner claims to know is checked after the work, never before it: a first day must not begin with an exam.
        if (checks.isNotEmpty()) { val n = minOf(checks.size, CHECKS); items += Item(Kind.Check, "$n", if (n == 1) "1 question" else "$n questions", maxOf(1, Math.round(n * CARD_SECONDS / 60f)),
            "About things you said you know. If you miss one, its lesson comes back into the plan.", checks.first().node) }
        return Plan(headline(items, gap, gapProblem), items)
    }

    private fun headline(items: List<Item>, gap: Learner.Gap?, gapProblem: ProblemMeta?): String {
        val main = items.firstOrNull { !it.kind.asks }
        val title = gap?.let { content.nodes[it.node]?.title }
        return when {
            gapProblem != null && title != null && items.any { it.id == gapProblem.id } && gap.weak == Facet.Build -> "$title: you can explain it. Time to build it."
            gapProblem != null && title != null && items.any { it.id == gapProblem.id } -> "$title: you know it. Can you repair it?"
            main == null && items.isNotEmpty() -> "Nothing new today. Keep what you have."
            main == null -> "You have worked through the whole route."
            else -> main.title
        }
    }
}
