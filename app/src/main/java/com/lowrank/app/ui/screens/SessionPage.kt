package com.lowrank.app.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.animateScrollBy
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
import androidx.compose.ui.layout.LocalPinnableContainer
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.json.JSONObject
import kotlin.math.abs
import kotlin.random.Random

/** Remembers answers and drafts per step, so a session can be left and resumed anywhere. */
@Stable
class Run(val s: Services, val session: Session) {
    private val saved = s.mind.progress[session.id]
    private var done = saved?.done ?: 0L
    val total = session.blocks.size
    var step by mutableIntStateOf((saved?.step ?: 0).coerceIn(0, total)); private set
    val answers = mutableStateMapOf<Int, String>()
    private val drafts = HashMap<Int, JSONObject>()
    private val steps = HashMap<Int, Step>()
    private val before = session.teaches.associateWith { s.mind.strength(it) }
    private var sum = 0.0; private var n = 0

    init {
        saved?.answers?.takeIf { it.isNotEmpty() }?.let { runCatching { JSONObject(it) }.getOrNull() }?.let { o -> o.keys().forEach { k ->
            k.toIntOrNull()?.let { i -> answers[i] = o.getString(k) }
            if (k == "drafts") o.getJSONObject(k).let { d -> d.keys().forEach { i -> drafts[i.toInt()] = d.getJSONObject(i) } }
        } }
    }

    /** The state of one step. It belongs to the session and not to the screen, so scrolling cannot lose it. */
    fun at(i: Int): Step = steps.getOrPut(i) { val b = session.blocks[i]
        Step(b, if (b.k == "shapes") s.content.shapeRows(b) else emptyList()).also { st -> val a = answers[i]; if (a != null) st.restore(a) else drafts[i]?.let { d -> runCatching { st.resume(d) } } } }
    fun answered(i: Int) = i in answers || session.blocks[i].k !in Step.ASKS
    /** The step the button at the bottom belongs to: the first open question, or else the last visible step. */
    val now get() = (0..minOf(step, total - 1)).firstOrNull { !answered(it) } ?: minOf(step, total - 1)

    private fun save() {
        val o = JSONObject(answers.mapKeys { it.key.toString() })
        val open = steps.filter { it.key !in answers && it.value.touched }
        if (open.isNotEmpty()) o.put("drafts", JSONObject().apply { open.forEach { (i, st) -> put(i.toString(), st.draft()) } })
        s.mind.saveProgress(Store.Progress(session.id, step, done, s.mind.clock(), o.toString()))
    }
    /** Keeps what is typed but not yet checked. */
    fun keep() { if (steps.any { it.key !in answers && it.value.touched }) save() }

    fun finish(i: Int, r: Step.Result?) {
        if (r == null || i in answers) return
        answers[i] = r.answer
        s.mind.record(session.blocks[i].node.ifEmpty { session.teaches.first() }, r.facet, r.score, r.weight, r.tag, "session:${session.id}")
        sum += r.score; n++
        save()
    }

    /** The last visible step. A text and the program it talks about arrive together: "run this" must have something to run. */
    val last get() = if (step + 1 < total && session.blocks[step].k == "text" && session.blocks[step + 1].k == "code") step + 1 else step

    fun next() { if (step < total) { step = last + 1; if (step == total) end() else save() } }

    private fun end() {
        if (!s.mind.finished(session.id)) {
            // Topics taught together share the result, unless a step already spoke for one of them.
            val score = if (n == 0) .7 else sum / n
            session.teaches.forEach { if ((s.mind.facet(it, Learner.Facet.Explain)?.n ?: 0.0) < .6) s.mind.record(it, Learner.Facet.Explain, score, .6, source = "session:${session.id}") }
            session.teaches.forEach(s.mind::introduce)
        }
        done = s.mind.clock(); save()
    }
    fun again() { step = 0; answers.clear(); steps.clear(); drafts.clear(); sum = 0.0; n = 0; save() }
    fun gained() = session.teaches.map { Triple(it, before[it] ?: 0.0, s.mind.strength(it)) }
}

@Composable
fun SessionScreen(id: String) {
    val s = LocalServices.current; val k = ink
    val session = remember(id) { s.content.session(id) }
    val run = remember(id) { Run(s, session) }
    val total = run.total
    // Item 0 is the title, so step i is item i + 1.
    val list = rememberLazyListState(initialFirstVisibleItemIndex = if (run.step in 1 until total) run.step + 1 else 0)
    val focus = LocalFocusManager.current; val keys = LocalSoftwareKeyboardController.current
    fun closeKeyboard() { keys?.hide(); focus.clearFocus() }
    // Answered fields are disabled: Android 8 gives a lost focus to the first field it finds, and that would open the keyboard again.
    LaunchedEffect(Unit) { if (session.blocks.any { it.k == "code" && !it.slow }) s.lab.warm() }
    DisposableEffect(run) { onDispose { run.keep() } }
    val i = run.now; val st = run.at(i)
    LaunchedEffect(st.text.toList(), st.picks.toList()) { delay(500); run.keep() }
    // These run after the new step is laid out. Scrolling before that would stop short of it.
    val first = remember(run) { intArrayOf(run.step) }
    LaunchedEffect(run.step) { if (first[0] != run.step) { first[0] = run.step; withFrameNanos {}; list.animateScrollToItem(run.step + 1) } }
    LaunchedEffect(i, st.tries, st.picks.size, st.open, st.over) {
        if (st.over || st.open) closeKeyboard()
        if (st.tries == 0 && !st.over && !st.open) return@LaunchedEffect
        withFrameNanos {}; withFrameNanos {}
        // Feedback appears at the end of a step. Bring it into view.
        val item = list.layoutInfo.visibleItemsInfo.firstOrNull { it.index == i + 1 } ?: return@LaunchedEffect
        val hidden = item.offset + item.size - list.layoutInfo.viewportEndOffset
        if (hidden > 0) list.animateScrollBy(if (st.b.k == "predict") minOf(hidden, maxOf(0, item.offset)).toFloat() else hidden.toFloat())
    }
    Column(Modifier.fillMaxSize()) {
        PageTop(if (session.kind == "paper") "${session.authors}, ${session.year}" else session.title) { Say("${minOf(run.last + 1, total)}/$total", Type.codeSmall, k.muted) }
        Canvas(Modifier.fillMaxWidth().height(3.dp)) {
            val w = size.width / total
            for (n in 0 until total) drawRect(if (n < run.step) k.heat(.35f + .6f * n / total) else k.raised, Offset(n * w, 0f), Size(w - 2f, size.height))
        }
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), list, contentPadding = PaddingValues(top = 26.dp, bottom = 20.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            item(key = "head") {
                Copyable { Column(Modifier.page().padding(bottom = 26.dp)) {
                    Say(session.title, Type.title.copy(fontSize = Type.poster.fontSize * .84, lineHeight = Type.poster.lineHeight * .86))
                    RichLine(session.hook, Type.voice, k.muted, Modifier.padding(top = 12.dp))
                    if (session.url.isNotEmpty()) Say(session.url.removePrefix("https://"), Type.codeSmall, k.muted, Modifier.padding(top = 10.dp))
                } }
            }
            itemsIndexed(session.blocks.take(run.last + 1), key = { n, _ -> n }) { n, b ->
                Copyable { Column(Modifier.page().padding(bottom = 30.dp)) { BlockView(b, n, run) } }
            }
            if (run.step >= total) item(key = "end") { Copyable { Column(Modifier.page()) { Summary(s, run) } } }
        }
        SessionBar(s, run, i, st)
    }
}

/** What to do next. Every question can be answered or given up here, and nothing on the page can push this away. */
@Composable
private fun SessionBar(s: Services, run: Run, i: Int, st: Step) = ActionBar {
    val k = ink
    @Composable fun line(main: @Composable RowScope.() -> Unit) = Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(10.dp), Alignment.CenterVertically) { main() }
    @Composable fun giveUp() = Quiet("Show me", color = k.muted) { run.finish(i, st.reveal()) }
    when {
        run.step >= run.total -> { val next = s.queue.getOrNull(1); Act(if (next != null) "Next: ${next.kind.label.lowercase()}, ${next.minutes} min" else "Done", Modifier.fillMaxWidth()) { s.advance() } }
        run.answered(i) -> Act(if (run.last == run.total - 1) "Finish" else "Continue", Modifier.fillMaxWidth()) { run.next() }
        st.b.k == "predict" || st.b.k == "bug" -> line { Say(if (st.picks.isNotEmpty()) "Not that one. Try again." else if (st.b.k == "bug") "Tap the wrong line." else "Tap your answer.", Type.body, k.muted, Modifier.weight(1f)); giveUp() }
        st.b.k == "reflect" && st.open -> {
            Say("Did you name the reason, not only the fact?", Type.small, k.muted, Modifier.padding(bottom = 8.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("Yes" to 1.0, "Partly" to .55, "I missed it" to .1).forEach { (word, v) -> Quiet(word) { run.finish(i, st.judge(word, v)) } }
            }
        }
        st.b.k == "reflect" -> Act("Compare", Modifier.fillMaxWidth()) { run.finish(i, st.check()) }
        else -> line { Act("Check", Modifier.weight(1f)) { run.finish(i, st.check()) }; giveUp() }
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
            Spacer(Modifier.width(14.dp)); Plain { Say(c.nodes[id]!!.title, Type.body, modifier = Modifier.weight(1f)); Say("${(b * 100).toInt()}%", Type.codeBold, k.muted) }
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
    Link("Start this lesson over", Modifier.padding(top = 18.dp, bottom = 10.dp), k.muted) { run.again() }
}

// ------------------------------------------------------------------ blocks

@Composable
fun BlockView(b: Block, i: Int, r: Run) {
    val s = r.s
    // Labs and programs keep running and keep their results while the learner scrolls away to read.
    if (b.k == "lab" || b.k == "code") { val pin = LocalPinnableContainer.current; DisposableEffect(pin) { val h = pin?.pin(); onDispose { h?.release() } } }
    val st = r.at(i); val check = { r.finish(i, st.check()) }
    when (b.k) {
        "text" -> Prose(b.md)
        "predict" -> Predict(st) { r.finish(i, st.tap(it)) }
        "number" -> Number(st, check)
        "code" -> RunCode(b, s)
        "fill" -> Fill(st, check)
        "parsons" -> Parsons(st)
        "shapes" -> Shapes(st, check)
        "bug" -> Bug(st) { r.finish(i, st.tap(it)) }
        "lab" -> { val lab = LABS[b.id]; Prose(b.mission); Spacer(Modifier.height(16.dp)); if (lab != null) lab.view() else Say("This lab is missing.", Type.small, ink.bad) }
        "reflect" -> Reflect(st)
        "compare" -> CompareTable(b.head, s.content.tableRows(b))
        "problem" -> s.content.problems[b.id]?.let { p -> s.mind.version
            Say(if (s.mind.solved(p.id)) "Built" else "Now build it", Type.head); Spacer(Modifier.height(4.dp)); ProblemLine(p, s.mind.solved(p.id)) { s.nav.go(Route.Problem(p.id)) }
            if (!s.mind.solved(p.id)) Say("Open it now, or continue and build it later. It stays in your plan.", Type.small, ink.muted, Modifier.padding(top = 6.dp)) }
    }
}

@Composable private fun Ask(q: String) = Prose(q, style = Type.body.copy(fontWeight = FontWeight(600)))

@Composable private fun Note(st: Step) { if (st.note.isNotEmpty()) Say(st.note, Type.voice) }

@Composable
private fun Predict(st: Step, tap: (Int) -> Unit) {
    // Options keep a stable random order, so the position never gives the answer away.
    val b = st.b; val order = remember(b) { b.opts.indices.shuffled(Random(b.q.hashCode())) }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Ask(b.q)
        order.forEach { i -> val o = b.opts[i]; val on = i in st.picks
            Choice(o.t, when { on && o.ok -> Mark.Right; on -> Mark.Wrong; st.over -> Mark.Dim; else -> Mark.Open }, if (on) o.why else "") { tap(i) } }
    }
}

@Composable
private fun Number(st: Step, check: () -> Unit) {
    val k = ink; val b = st.b
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Entry(st.text[0], { st.type(0, it) }, Modifier.widthIn(max = 240.dp).weight(1f, fill = false), "Type a number", Type.codeBold, enabled = !st.over, onDone = check)
            if (b.unit.isNotEmpty()) Say(b.unit, Type.body, k.muted)
        }
        Note(st)
        if (st.over) { val ok = Step.values(st.text[0]).any { abs(it - b.answer) <= maxOf(b.tol, abs(b.answer) * 1e-6) } && !st.shown
            Say(if (ok) "Right." else "The answer is ${Step.plain(b.answer)}.", Type.head, if (ok) k.good else k.text); RichLine(b.why, Type.voice) }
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
        FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (!b.slow) Quiet(if (going != null) "Stop" else if (out.empty) "Run" else "Run again", color = k.act) {
                if (going != null) { going?.cancel(); going = null } else { out.clear(); going = scope.launch { try { s.lab.submit(Job.Run(mapOf("main.py" to b.src), "main.py")).collect(out::add) } finally { going = null } } }
            }
            Quiet("Edit in Bench") { s.bench.open(b.title.ifEmpty { "From a session" }, b.src); s.nav.go(Route.Tab.Bench) }
        }
        if (going != null) LabStatus(s.lab.state)
        OutcomeView(out, variables = false)
        if (b.out.isNotBlank() && out.empty) { if (recorded) { Say("Recorded when this lesson was written", Type.small, k.muted); CodeView(b.out.trimEnd(), label = "Copy output") } else Link("Show the recorded output instead", color = k.muted) { recorded = true } }
    }
}

@Composable
private fun Fill(st: Step, check: () -> Unit) {
    val k = ink; val b = st.b
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        val shown = remember(st.text.toList(), k) {
            buildAnnotatedString {
                val parts = b.src.split('\u0001')
                val full = StringBuilder(); val spots = ArrayList<IntRange>()
                parts.forEachIndexed { i, p -> full.append(p); if (i < b.blanks.size) { val a = full.length; full.append(st.text[i].ifEmpty { " ${i + 1} " }); spots.add(a until full.length) } }
                append(codeInk(full.toString(), k))
                spots.forEach { addStyle(SpanStyle(background = k.line, color = k.act, fontWeight = FontWeight.Bold), it.first, it.last + 1) }
            }
        }
        Box(Modifier.fillMaxWidth().background(k.raised).horizontalScroll(rememberScrollState()).padding(14.dp)) { BasicText(shown, style = Type.code.copy(color = k.text), softWrap = false) }
        b.blanks.indices.forEach { i ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Plain { Say("${i + 1}", Type.codeBold, k.act, Modifier.width(26.dp)) }
                Entry(st.text[i], { st.type(i, it) }, Modifier.weight(1f), if (b.blanks[i].any { it.isEmpty() }) "what belongs here? (may be empty)" else "what belongs here?", Type.code, label = "Blank ${i + 1}", next = i < b.blanks.size - 1, enabled = !st.over, onDone = check)
                if (st.marks[i] != 0) { val ok = st.marks[i] != 2; Plain { Say(if (ok) "\u2713" else "\u2717", Type.codeBold, if (st.marks[i] == 3) k.muted else if (ok) k.good else k.bad, Modifier.padding(start = 12.dp)) } }
            }
        }
        Note(st)
        if (st.over) { b.blanks.indices.filter { !st.fits(it) }.forEach { Say("${it + 1}:  ${b.blanks[it].first().ifEmpty { "(nothing)" }}", Type.code, k.good) }; if (b.why.isNotEmpty()) RichLine(b.why, Type.voice) }
    }
}

@Composable
private fun Parsons(st: Step) {
    val k = ink; val b = st.b; val order = remember(b) { st.lines.indices.shuffled(Random(b.lines.hashCode())) }
    @Composable fun line(i: Int, mark: Boolean) = Box(Modifier.fillMaxWidth().heightIn(min = 48.dp).background(if (mark) k.bad.copy(alpha = .25f) else k.raised).tap(enabled = !st.over) { st.tap(i) }.semantics { contentDescription = st.lines[i] }.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 12.dp)) {
        Plain(!st.over) { BasicText(remember(i, k) { codeInk(st.lines[i], k) }, style = Type.code.copy(color = k.text), softWrap = false) }
    }
    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Ask(b.q); Spacer(Modifier.height(8.dp))
        if (!st.over || st.shown) Say(if (st.shown) "This is the order." else if (st.picks.isEmpty()) "Tap the lines in the order they should run." else "Your program. Tap a line to take it back.", Type.small, k.muted, Modifier.padding(bottom = 6.dp))
        st.picks.toList().forEachIndexed { n, i -> line(i, n == st.wrongAt) }
        if (!st.over) {
            Note(st)
            val rest = order.filter { it !in st.picks }
            if (st.picks.isNotEmpty() && rest.isNotEmpty()) Say("Lines you have not used. Some may not belong.", Type.small, k.muted, Modifier.padding(top = 14.dp, bottom = 6.dp))
            rest.forEach { i -> Box(Modifier.border(1.dp, k.line)) { line(i, false) } }
        } else if (b.why.isNotEmpty()) RichLine(b.why, Type.voice, modifier = Modifier.padding(top = 10.dp))
    }
}

@Composable
private fun Shapes(st: Step, check: () -> Unit) {
    val k = ink; val b = st.b
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Ask(b.q)
        if (b.setup.isNotEmpty()) CodeView(b.setup)
        st.rows.forEachIndexed { i, r ->
            val m = st.marks[i]; val closed = m == 1 || m >= 3
            Column(Modifier.fillMaxWidth().background(k.raised).padding(12.dp)) {
                Box(Modifier.horizontalScroll(rememberScrollState())) { BasicText(remember(r, k) { codeInk(r.src, k) }, style = Type.code.copy(color = k.text), softWrap = false) }
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                    if (closed) { ShapeText(r.dims); Say(if (m == 3) "  this is the shape" else "  \u2713", Type.small, if (m == 3) k.muted else k.good) }
                    else { Entry(st.text[i], { st.type(i, it) }, Modifier.weight(1f), "its shape, like 2, 3", Type.codeBold, label = "Shape ${i + 1}", next = i < st.rows.size - 1, onDone = check); if (m == 2) Say("\u2717", Type.codeBold, k.bad, Modifier.padding(start = 12.dp)) }
                }
            }
        }
        Note(st)
        if (st.over && b.why.isNotEmpty()) RichLine(b.why, Type.voice)
    }
}

@Composable
private fun Bug(st: Step, tap: (Int) -> Unit) {
    val k = ink; val b = st.b
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(b.q)
        Column(Modifier.fillMaxWidth().background(k.raised).padding(vertical = 6.dp)) {
            b.src.lines().forEachIndexed { i, l ->
                val hit = i in st.picks
                Row(Modifier.fillMaxWidth().heightIn(min = if (l.isBlank()) 12.dp else 44.dp).background(if (hit) (if (i == b.line) k.good else k.bad).copy(alpha = .2f) else androidx.compose.ui.graphics.Color.Transparent)
                    .then(if (l.isBlank()) Modifier else Modifier.tap(enabled = !st.over && !hit) { tap(i) }.semantics { contentDescription = "Line ${i + 1}: ${l.trim()}" }), verticalAlignment = Alignment.CenterVertically) {
                    Plain { Say("${i + 1}", Type.codeSmall, k.muted, Modifier.width(34.dp).padding(start = 12.dp)) }
                    Box(Modifier.weight(1f).horizontalScroll(rememberScrollState())) { Plain(!st.over) { BasicText(remember(l, k) { codeInk(l, k) }, style = Type.code.copy(color = k.text), softWrap = false) } }
                    if (hit) Plain { Say(if (i == b.line) "\u2713" else "\u2717", Type.codeBold, if (i == b.line) k.good else k.bad, Modifier.padding(horizontal = 10.dp)) }
                }
            }
        }
        if (st.over) { Say("It should be", Type.small, k.muted); CodeView(b.fix); RichLine(b.why, Type.voice) }
    }
}

@Composable
private fun Reflect(st: Step) {
    val k = ink
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Ask(st.b.q)
        Entry(st.text[0], { st.type(0, it) }, Modifier.fillMaxWidth().heightIn(min = 96.dp), "Say it in your own words. One sentence is enough.", Type.body, single = false, label = "Your answer", enabled = !st.over && !st.open)
        if (st.open) Column(Modifier.fillMaxWidth().border(1.dp, k.line, Corner).padding(14.dp)) { Say("One good answer", Type.small, k.muted); Prose(st.b.model, Modifier.padding(top = 6.dp), Type.voice) }
        if (st.grade.isNotEmpty()) Say("You said: ${st.grade}", Type.small, k.muted)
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
