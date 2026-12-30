package com.lowrank.app.ui.screens

import androidx.compose.animation.animateContentSize
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.data.Block
import com.lowrank.app.data.Session
import com.lowrank.app.data.Store
import com.lowrank.app.lab.Job
import com.lowrank.app.lab.Lab
import com.lowrank.app.mind.Learner
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.labs.LABS
import com.lowrank.app.ui.page
import kotlinx.coroutines.launch
import org.json.JSONObject
import kotlin.math.abs
import kotlin.random.Random

/** Remembers answers per step, so a session can be left and resumed anywhere. */
@Stable
class Run(val s: Services, val session: Session) {
    private val saved = s.mind.progress[session.id]
    var step by mutableIntStateOf(if ((saved?.done ?: 0) > 0) session.blocks.size else (saved?.step ?: 0)); private set
    val answers = mutableStateMapOf<Int, String>()
    private val before = session.teaches.associateWith { s.mind.strength(it) }
    private var sum = 0.0; private var n = 0

    init { saved?.answers?.takeIf { it.isNotEmpty() }?.let { val o = JSONObject(it); o.keys().forEach { k -> answers[k.toInt()] = o.getString(k) } } }

    private fun save(done: Long = saved?.done ?: 0) = s.mind.saveProgress(Store.Progress(session.id, step, done, s.mind.clock(), JSONObject(answers.mapKeys { it.key.toString() }).toString()))

    fun answer(i: Int, a: String, score: Double?, facet: Learner.Facet, tag: String = "", weight: Double = .35) {
        val again = i in answers
        answers[i] = a
        if (score != null && !again) {
            s.mind.record(session.blocks[i].node.ifEmpty { session.teaches.first() }, facet, score, weight, tag, "session:${session.id}")
            sum += score; n++
        }
        save()
    }

    fun next() { if (step < session.blocks.size) { step++; if (step == session.blocks.size) finish() else save() } }

    private fun finish() {
        val first = !s.mind.finished(session.id)
        if (first) {
            // Topics taught together share the result, unless a step already spoke for one of them.
            val score = if (n == 0) .7 else sum / n
            session.teaches.forEach { if ((s.mind.facet(it, Learner.Facet.Explain)?.n ?: 0.0) < .6) s.mind.record(it, Learner.Facet.Explain, score, .6, source = "session:${session.id}") }
            session.teaches.forEach(s.mind::introduce)
        }
        save(s.mind.clock())
    }
    fun gained() = session.teaches.map { Triple(it, before[it] ?: 0.0, s.mind.strength(it)) }
}

/** Active steps must be answered before the page grows. Text only needs a tap. */
private fun answered(b: Block, r: Run, i: Int) = b.passive || b.k in setOf("code", "lab", "problem") || i in r.answers

@Composable
fun SessionScreen(id: String) {
    val s = LocalServices.current; val k = ink
    val session = remember(id) { s.content.session(id) }
    val run = remember(id) { Run(s, session) }
    val list = rememberLazyListState(initialFirstVisibleItemIndex = if (run.step in 1 until session.blocks.size) run.step + 1 else 0)
    val scope = rememberCoroutineScope()
    val total = session.blocks.size
    LaunchedEffect(Unit) { if (session.blocks.any { it.k == "code" && !it.slow }) s.lab.warm() }
    Column(Modifier.fillMaxSize()) {
        PageTop(if (session.kind == "paper") "${session.authors}, ${session.year}" else session.title) { Say("${minOf(run.step + 1, total)}/$total", Type.codeSmall, k.muted) }
        Canvas(Modifier.fillMaxWidth().height(3.dp)) {
            val w = size.width / total
            for (i in 0 until total) drawRect(if (i < run.step) k.heat(.35f + .6f * i / total) else k.raised, Offset(i * w, 0f), Size(w - 2f, size.height))
        }
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), list, contentPadding = PaddingValues(top = 26.dp, bottom = 48.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            item(key = "head") {
                Column(Modifier.page().padding(bottom = 26.dp)) {
                    Say(session.title, Type.title.copy(fontSize = Type.poster.fontSize * .84, lineHeight = Type.poster.lineHeight * .86))
                    RichLine(session.hook, Type.voice, k.muted, Modifier.padding(top = 12.dp))
                    if (session.url.isNotEmpty()) Say(session.url.removePrefix("https://"), Type.codeSmall, k.muted, Modifier.padding(top = 10.dp))
                }
            }
            itemsIndexed(session.blocks.take(run.step + 1), key = { i, _ -> i }) { i, b ->
                Column(Modifier.page().animateContentSize().padding(bottom = 30.dp)) {
                    BlockView(b, i, run)
                    if (i == run.step) {
                        val ready = answered(b, run, i)
                        if (ready) { Spacer(Modifier.height(18.dp)); Quiet(if (i == total - 1) "Finish" else "Continue", color = k.act) { run.next(); scope.launch { list.animateScrollToItem(run.step + 1) } } }
                    }
                }
            }
            if (run.step >= total) item(key = "end") { Column(Modifier.page()) { Summary(s, run) } }
        }
    }
}

@Composable
private fun Summary(s: Services, run: Run) {
    val k = ink; val c = s.content
    s.mind.version
    Rule(space = 6.dp)
    Say("What changed", Type.title, modifier = Modifier.padding(top = 18.dp, bottom = 10.dp))
    run.gained().forEach { (id, a, b) ->
        Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).tap { s.nav.go(Route.Node(id)) }, verticalAlignment = Alignment.CenterVertically) {
            Canvas(Modifier.size(44.dp, 20.dp)) { drawRect(k.heat(if (a <= 0) 0f else .16f + .84f * a.toFloat()), size = Size(size.width / 2 - 1, size.height)); drawRect(k.heat(.16f + .84f * b.toFloat()), Offset(size.width / 2, 0f), Size(size.width / 2, size.height)) }
            Spacer(Modifier.width(14.dp)); Say(c.nodes[id]!!.title, Type.body, modifier = Modifier.weight(1f)); Say("${(b * 100).toInt()}%", Type.codeBold, k.muted)
        }
    }
    val family = run.session.teaches.flatMap { t -> c.core.nodes.filter { it.idea == t.substringBefore('.') && it.id !in run.session.teaches && !s.mind.touched(it.id) } }.distinct().take(4)
    if (family.isNotEmpty()) {
        Say("You already understand part of these", Type.head, modifier = Modifier.padding(top = 22.dp))
        Say("They use the same idea, so they will take less time.", Type.small, k.muted, Modifier.padding(top = 2.dp, bottom = 4.dp))
        family.forEach { NodeLine(s, it.id) }
    }
    val open = run.session.blocks.filter { it.k == "problem" && !s.mind.solved(it.id) }
    if (open.isNotEmpty()) { Say("Still open", Type.head, modifier = Modifier.padding(top = 22.dp)); open.forEach { b -> c.problems[b.id]?.let { p -> ProblemLine(p, false) { s.nav.go(Route.Problem(p.id)) } } } }
    Spacer(Modifier.height(26.dp))
    val next = s.queue.getOrNull(1)
    Act(if (next != null) "Next: ${next.kind.label.lowercase()}, ${next.minutes} min" else "Done", Modifier.fillMaxWidth()) { s.advance() }
}

// ------------------------------------------------------------------ blocks

@Composable
fun BlockView(b: Block, i: Int, r: Run) {
    val s = r.s
    when (b.k) {
        "text" -> Prose(b.md)
        "predict" -> Predict(b, r.answers[i]) { a, score, tag -> r.answer(i, a, score, Learner.Facet.Explain, tag) }
        "number" -> Number(b, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Derive, if (score < .5) "math" else "") }
        "code" -> RunCode(b, s)
        "fill" -> Fill(b, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Build, if (score < .5) "logic" else "", .3) }
        "parsons" -> Parsons(b, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Build, if (score < .5) "logic" else "", .3) }
        "shapes" -> Shapes(b, s, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Derive, if (score < .7) "shape" else "") }
        "bug" -> Bug(b, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Fix, if (score < .5) b.tag else "") }
        "lab" -> { val lab = LABS[b.id]; Prose(b.mission); Spacer(Modifier.height(16.dp)); if (lab != null) lab.view() else Say("This lab is missing.", Type.small, ink.bad) }
        "reflect" -> Reflect(b, r.answers[i]) { a, score -> r.answer(i, a, score, Learner.Facet.Explain, if (score != null && score < .5) "concept" else "", .3) }
        "compare" -> CompareTable(b.head, s.content.tableRows(b))
        "problem" -> s.content.problems[b.id]?.let { p -> s.mind.version
            Say(if (s.mind.solved(p.id)) "Built" else "Now build it", Type.head); Spacer(Modifier.height(4.dp)); ProblemLine(p, s.mind.solved(p.id)) { s.nav.go(Route.Problem(p.id)) } }
    }
}

@Composable private fun Ask(q: String) = Prose(q, style = Type.body.copy(fontWeight = FontWeight(600)))

@Composable
private fun Predict(b: Block, saved: String?, done: (String, Double, String) -> Unit) {
    val k = ink
    // Options keep a stable random order, so the position never gives the answer away.
    val order = remember(b) { b.opts.indices.shuffled(Random(b.q.hashCode())) }
    var tried by remember { mutableStateOf<List<Int>>(saved?.split(',')?.mapNotNull { it.toIntOrNull() } ?: emptyList()) }
    val solved = tried.any { b.opts[it].ok }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Ask(b.q)
        order.forEach { i ->
            val o = b.opts[i]; val on = i in tried
            Column(Modifier.fillMaxWidth().border(if (on) 2.dp else 1.dp, if (on) (if (o.ok) k.good else k.bad) else k.line, Corner)
                .tap(o.t, enabled = !solved && !on) {
                    tried = tried + i
                    if (o.ok) done(tried.joinToString(","), when (tried.size) { 1 -> 1.0; 2 -> .35; else -> 0.0 }, if (tried.size > 1) b.opts[tried.first()].tag else "")
                }.padding(horizontal = 14.dp, vertical = 12.dp)) {
                RichLine(o.t, Type.body, if (solved && !on) k.muted else k.text)
                if (on) RichLine(o.why, Type.voice, modifier = Modifier.padding(top = 8.dp))
            }
        }
        if (tried.isNotEmpty() && !solved) Say("Try again. The feedback above narrows it down.", Type.small, k.muted)
    }
}

@Composable
private fun Number(b: Block, saved: String?, done: (String, Double) -> Unit) {
    val k = ink; var t by remember { mutableStateOf(saved ?: "") }; var tries by remember { mutableIntStateOf(0) }; var over by remember { mutableStateOf(saved != null) }; var note by remember { mutableStateOf("") }
    fun value() = t.trim().replace(',', '.').replace(" ", "").let { x -> if ('/' in x) x.split('/').let { (it[0].toDoubleOrNull() ?: return@let null) / (it.getOrNull(1)?.toDoubleOrNull() ?: return@let null) } else x.toDoubleOrNull() }
    fun check() {
        val v = value() ?: run { note = "Type a number."; return }
        tries++
        val ok = abs(v - b.answer) <= maxOf(b.tol, abs(b.answer) * 1e-6)
        if (ok || tries >= 3) { over = true; note = if (ok) "Yes." else "The answer is ${num(b.answer.toFloat())}."; done(t, if (!ok) 0.0 else if (tries == 1) 1.0 else .5) }
        else note = if (abs(v) > abs(b.answer)) "Too large. Try once more." else "Too small. Try once more."
    }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Entry(t, { if (!over) t = it }, Modifier.width(170.dp), "your answer", Type.codeBold, number = false, onDone = ::check)
            if (b.unit.isNotEmpty()) Say(b.unit, Type.body, k.muted)
            if (!over) Quiet("Check") { check() }
        }
        if (note.isNotEmpty()) Say(note, Type.voice, if (over && note == "Yes.") k.good else k.text)
        if (over) RichLine(b.why, Type.voice)
    }
}

@Composable
fun LabStatus(state: Lab.State) { val t = when (state) { Lab.State.Warming -> "Starting PyTorch. The first time takes a few seconds."; Lab.State.Busy -> "Running"; else -> "" }; if (t.isNotEmpty()) Say(t, Type.small, ink.muted) }

@Composable
fun RunCode(b: Block, s: Services) {
    val k = ink; val out = remember { Outcome() }; var going by remember { mutableStateOf<kotlinx.coroutines.Job?>(null) }; var recorded by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (b.title.isNotEmpty()) Say(b.title, Type.head)
        CodeView(b.src)
        if (b.slow) Say("This one needs hardware a phone does not have. Read it as you would read a colleague's code.", Type.small, k.muted)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            if (!b.slow) Quiet(if (going != null) "Stop" else if (out.empty) "Run" else "Run again", color = k.act) {
                if (going != null) { going?.cancel(); going = null } else { out.clear(); going = scope.launch { try { s.lab.submit(Job.Run(mapOf("main.py" to b.src), "main.py")).collect(out::add) } finally { going = null } } }
            }
            Quiet("Edit in Bench") { s.bench.open(b.title.ifEmpty { "From a session" }, b.src); s.nav.go(Route.Tab.Bench) }
        }
        if (going != null) LabStatus(s.lab.state)
        OutcomeView(out, variables = false)
        if (b.out.isNotBlank() && out.empty) { if (recorded) { Say("Recorded when this lesson was written", Type.small, k.muted); CodeView(b.out.trimEnd()) } else Link("Show the recorded output instead", color = k.muted) { recorded = true } }
    }
}

@Composable
private fun Fill(b: Block, saved: String?, done: (String, Double) -> Unit) {
    val k = ink; val values = remember { mutableStateListOf<String>().apply { addAll(saved?.split('\u0001') ?: List(b.blanks.size) { "" }) } }
    var tries by remember { mutableIntStateOf(0) }; var over by remember { mutableStateOf(saved != null) }; var checked by remember { mutableStateOf(saved != null) }
    fun norm(x: String) = x.replace(Regex("\\s+"), "").replace('"', '\'')
    fun right(i: Int) = b.blanks[i].any { norm(it) == norm(values[i]) }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        val shown = remember(values.toList(), over, k) {
            buildAnnotatedString {
                val parts = b.src.split('\u0001')
                val full = StringBuilder(); val spots = ArrayList<IntRange>()
                parts.forEachIndexed { i, p -> full.append(p); if (i < b.blanks.size) { val a = full.length; full.append(values[i].ifEmpty { " ${i + 1} " }); spots.add(a until full.length) } }
                append(codeInk(full.toString(), k))
                spots.forEach { addStyle(SpanStyle(background = k.line, color = k.act, fontWeight = FontWeight.Bold), it.first, it.last + 1) }
            }
        }
        Box(Modifier.fillMaxWidth().background(k.raised).horizontalScroll(rememberScrollState()).padding(14.dp)) { BasicText(shown, style = Type.code.copy(color = k.text), softWrap = false) }
        b.blanks.indices.forEach { i ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Say("${i + 1}", Type.codeBold, k.act, Modifier.width(26.dp))
                Entry(values[i], { if (!over) { values[i] = it; checked = false } }, Modifier.weight(1f), if (b.blanks[i].any { it.isEmpty() }) "may be empty" else "", Type.code)
                if (checked) Say(if (right(i)) "\u2713" else "\u2717", Type.codeBold, if (right(i)) k.good else k.bad, Modifier.padding(start = 12.dp))
            }
        }
        if (!over) Quiet("Check") {
            checked = true; tries++
            val ok = b.blanks.indices.count(::right)
            if (ok == b.blanks.size || tries >= 3) { over = true; done(values.joinToString("\u0001"), ok.toDouble() / b.blanks.size * if (tries == 1) 1.0 else .6) }
        }
        if (over) { b.blanks.indices.filter { !right(it) }.forEach { Say("${it + 1}:  ${b.blanks[it].first().ifEmpty { "(nothing)" }}", Type.code, k.good) }; if (b.why.isNotEmpty()) RichLine(b.why, Type.voice) }
    }
}

@Composable
private fun Parsons(b: Block, saved: String?, done: (String, Double) -> Unit) {
    val k = ink; val all = remember { (b.lines + b.extra) }; val order = remember { all.indices.shuffled(Random(b.lines.hashCode())) }
    val mine = remember { mutableStateListOf<Int>().apply { if (saved != null) addAll(b.lines.indices) } }
    var tries by remember { mutableIntStateOf(0) }; var over by remember { mutableStateOf(saved != null) }; var wrongAt by remember { mutableIntStateOf(-1) }
    @Composable fun line(i: Int, mark: Boolean, f: () -> Unit) = Box(Modifier.fillMaxWidth().heightIn(min = 44.dp).background(if (mark) k.bad.copy(alpha = .25f) else k.raised).tap(all[i], enabled = !over, onClick = f).horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 11.dp)) {
        BasicText(remember(i, k) { codeInk(all[i], k) }, style = Type.code.copy(color = k.text), softWrap = false)
    }
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Ask(b.q); Spacer(Modifier.height(8.dp))
        mine.forEachIndexed { n, i -> line(i, n == wrongAt) { mine.remove(i); wrongAt = -1 } }
        if (!over) {
            Say(if (mine.isEmpty()) "Tap the lines in the order they should run." else "Tap a line above to take it back.", Type.small, k.muted, Modifier.padding(vertical = 10.dp))
            order.filter { it !in mine }.forEach { i -> Box(Modifier.border(1.dp, k.line)) { line(i, false) { mine.add(i); wrongAt = -1 } } }
            Spacer(Modifier.height(10.dp))
            Quiet("Check", enabled = mine.isNotEmpty()) {
                tries++
                val text = mine.map { all[it] }
                val at = text.indices.firstOrNull { it >= b.lines.size || text[it] != b.lines[it] } ?: if (text.size < b.lines.size) text.size else -1
                if (at < 0) { over = true; done("ok", if (tries == 1) 1.0 else if (tries == 2) .6 else .3) }
                else if (tries >= 4) { over = true; mine.clear(); mine.addAll(b.lines.indices); done("shown", 0.0) }
                else wrongAt = at
            }
            if (wrongAt >= 0) Say(if (wrongAt < mine.size) "Correct up to the marked line." else "Correct so far. Something is still missing.", Type.voice, modifier = Modifier.padding(top = 8.dp))
        } else if (b.why.isNotEmpty()) RichLine(b.why, Type.voice, modifier = Modifier.padding(top = 10.dp))
    }
}

@Composable
private fun Shapes(b: Block, s: Services, saved: String?, done: (String, Double) -> Unit) {
    val k = ink; val rows = remember { s.content.shapeRows(b) }
    val mine = remember { mutableStateListOf<String>().apply { addAll(if (saved != null) rows.map { it.dims.joinToString(", ") } else rows.map { "" }) } }
    val state = remember { mutableStateListOf<Int>().apply { addAll(rows.map { if (saved != null) 1 else 0 }) } }   // 0 open, 1 right, 2 wrong once, 3 shown
    fun check(i: Int) {
        if (state[i] == 1 || state[i] == 3 || mine[i].isBlank()) return
        val got = Regex("\\d+").findAll(mine[i]).map { it.value.toInt() }.toList()
        state[i] = if (got == rows[i].dims) (if (state[i] == 2) 4 else 1) else if (state[i] == 2) 3 else 2
        if (state[i] == 3) mine[i] = rows[i].dims.joinToString(", ")
        if (state.all { it == 1 || it >= 3 }) done("ok", state.sumOf { (when (it) { 1 -> 1.0; 4 -> .5; else -> 0.0 }) } / rows.size)
    }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Ask(b.q)
        if (b.setup.isNotEmpty()) CodeView(b.setup)
        rows.forEachIndexed { i, r ->
            val closed = state[i] == 1 || state[i] >= 3
            Column(Modifier.fillMaxWidth().background(k.raised).padding(12.dp)) {
                Box(Modifier.horizontalScroll(rememberScrollState())) { BasicText(remember(r, k) { codeInk(r.src, k) }, style = Type.code.copy(color = k.text), softWrap = false) }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
                    if (closed) { ShapeText(r.dims); Say(if (state[i] == 3) "  this is the shape" else "  \u2713", Type.small, if (state[i] == 3) k.muted else k.good) }
                    else {
                        Entry(mine[i], { mine[i] = it }, Modifier.weight(1f).border(1.dp, if (state[i] == 2) k.bad else k.line, Corner), "2, 3", Type.codeBold, number = false, onDone = { check(i) })
                        Spacer(Modifier.width(10.dp)); Quiet("Check") { check(i) }
                    }
                }
                if (state[i] == 2) Say("Not yet. Which axis was summed, moved or merged?", Type.small, k.muted, Modifier.padding(top = 6.dp))
            }
        }
        if (state.all { it == 1 || it >= 3 } && b.why.isNotEmpty()) RichLine(b.why, Type.voice)
    }
}

@Composable
private fun Bug(b: Block, saved: String?, done: (String, Double) -> Unit) {
    val k = ink; var tried by remember { mutableStateOf(if (saved != null) listOf(b.line) else emptyList<Int>()) }; val found = b.line in tried
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        Column(Modifier.fillMaxWidth().background(k.raised).padding(vertical = 6.dp)) {
            b.src.lines().forEachIndexed { i, l ->
                val hit = i in tried
                Row(Modifier.fillMaxWidth().heightIn(min = if (l.isBlank()) 12.dp else 34.dp).background(if (hit) (if (i == b.line) k.good else k.bad).copy(alpha = .2f) else androidx.compose.ui.graphics.Color.Transparent)
                    .tap("Line ${i + 1}", enabled = !found && l.isNotBlank() && !hit) { tried = tried + i; if (i == b.line) done("ok", when (tried.size) { 1 -> 1.0; 2 -> .5; else -> .1 }) }, verticalAlignment = Alignment.CenterVertically) {
                    Say("${i + 1}", Type.codeSmall, k.muted, Modifier.width(34.dp).padding(start = 12.dp))
                    Box(Modifier.weight(1f).horizontalScroll(rememberScrollState())) { BasicText(remember(l, k) { codeInk(l, k) }, style = Type.code.copy(color = k.text), softWrap = false) }
                }
            }
        }
        if (tried.isNotEmpty() && !found) Say("That line does its job. Look again.", Type.voice)
        if (found) { Say("It should be", Type.small, k.muted); CodeView(b.fix); RichLine(b.why, Type.voice) }
    }
}

@Composable
private fun Reflect(b: Block, saved: String?, done: (String, Double?) -> Unit) {
    val k = ink; var t by remember { mutableStateOf(saved?.substringAfter('|') ?: "") }; var open by remember { mutableStateOf(saved != null) }; var graded by remember { mutableStateOf(saved?.substringBefore('|') ?: "") }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        Entry(t, { if (!open) t = it }, Modifier.fillMaxWidth().heightIn(min = 96.dp), "Say it in your own words. One or two sentences are enough.", Type.body, single = false)
        if (!open) Quiet("Compare", enabled = t.trim().length >= 12) { open = true }
        else {
            Column(Modifier.border(1.dp, k.line, Corner).padding(14.dp)) { Say("One good answer", Type.small, k.muted); Prose(b.model, Modifier.padding(top = 6.dp), Type.voice) }
            if (graded.isEmpty()) {
                Say("Be strict with yourself. Did you name the reason, not only the fact?", Type.small, k.muted)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("Yes" to 1.0, "Partly" to .55, "I missed it" to .1).forEach { (n, v) -> Quiet(n) { graded = n; done("$n|$t", v) } }
                }
            } else Say("You said: $graded", Type.small, k.muted)
        }
    }
}

@Composable
fun CompareTable(head: List<String>, rows: List<List<String>>) {
    val k = ink
    if (head.size <= 2) Column { (listOf(head) + rows).forEachIndexed { i, r -> Row(Modifier.padding(vertical = 8.dp)) { r.forEach { RichLine(it, if (i == 0) Type.smallBold else Type.small, if (i == 0) k.muted else k.text, Modifier.weight(1f).padding(end = 10.dp)) } }; Rule() } }
    else Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {   // wide tables become labelled groups on a phone
        rows.forEach { r -> Column { RichLine(r[0], Type.head); r.drop(1).forEachIndexed { i, x -> Row(Modifier.padding(top = 5.dp)) { RichLine(head[i + 1], Type.small, k.muted, Modifier.width(112.dp).padding(end = 8.dp)); RichLine(x, Type.small, modifier = Modifier.weight(1f)) } } } }
    }
}
