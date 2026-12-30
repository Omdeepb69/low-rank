package com.lowrank.app.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.data.Problem
import com.lowrank.app.data.Store
import com.lowrank.app.lab.Job
import com.lowrank.app.lab.LabEvent
import com.lowrank.app.lab.TraceStep
import com.lowrank.app.mind.Learner
import com.lowrank.app.mind.Learner.Facet
import com.lowrank.app.ui.LocalWide
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.page
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** One attempt at one problem: the code, what running it said, and what that teaches the learner model. */
@Stable
class Attempt(private val s: Services, val p: Problem, private val scope: CoroutineScope) {
    private val old get() = s.mind.work[p.id]
    val code = CodeState(old?.code?.takeIf { it.isNotBlank() } ?: p.starter)
    val out = Outcome()
    val trace = TraceState()
    var job by mutableStateOf<kotlinx.coroutines.Job?>(null)
    var hints by mutableIntStateOf(old?.hints ?: 0); private set
    var revealed by mutableStateOf(old?.revealed ?: false); private set
    var solved by mutableStateOf(s.mind.solved(p.id)); private set
    var attempts by mutableIntStateOf(old?.attempts ?: 0); private set
    private var lastTag = ""

    private fun save(solvedAt: Long = old?.solved ?: 0) = s.mind.saveWork(Store.Work(p.id, code.text, solvedAt, attempts, hints, revealed, s.mind.clock()))
    private val facet = when (p.stage) { "predict" -> Facet.Explain; "debug" -> Facet.Fix; else -> Facet.Build }

    fun run(onEnd: () -> Unit) {
        job?.cancel(); out.clear(); trace.clear()
        job = scope.launch {
            try { s.lab.submit(Job.Test(code.text, p.tests, p.solution), 60).collect { out.add(it) } } finally { job = null }
            judge(); onEnd()
        }
    }

    private fun judge() {
        val t = out.tests ?: return
        attempts++
        if (t.ok) {
            if (!solved) {
                val score = if (revealed) .3 else (1.0 - .12 * hints - .06 * minOf(attempts - 1, 5)).coerceAtLeast(.45)
                s.mind.record(p.node, facet, score, if (p.concept + p.code >= 6) 1.4 else 1.0, source = "problem:${p.id}")
                p.also.forEach { s.mind.record(it, facet, score, .4, source = "problem:${p.id}") }
                (listOf(p.node) + p.also).filter { s.mind.touched(it) }.forEach(s.mind::introduce)
            }
            solved = true; save(s.mind.clock())
        } else {
            val tag = out.failure?.tag ?: t.results.firstOrNull { !it.ok }?.tag ?: ""
            // Count a kind of mistake once per streak, not once per click.
            if (tag.isNotEmpty() && tag != lastTag && tag != "todo" && tag != "syntax" && !solved) s.mind.record(p.node, facet, .25, .2, tag, "problem:${p.id}")
            lastTag = tag; save()
        }
    }

    /** Runs the first visible test under the tracer, and keeps only the steps inside the learner's file. */
    fun trace(onEnd: () -> Unit) {
        job?.cancel(); out.clear(); trace.clear()
        val name = Regex("^def (test_\\w+)", RegexOption.MULTILINE).findAll(p.tests).map { it.groupValues[1] }.firstOrNull() ?: return
        val n = code.text.count { it == '\n' } + 1
        val src = code.text + "\nfrom lowrank.checks import close, shape, eq, true, raises, ops\n" + p.tests + "\n$name()\n"
        job = scope.launch {
            try { s.lab.submit(Job.Trace(src), 60).collect { e ->
                when (e) {
                    is LabEvent.Trace -> trace.set(e.steps.filter { it.line <= n && it.fn != "<module>" }.ifEmpty { e.steps.filter { it.line <= n } }, e.cut)
                    is LabEvent.Failure -> if (e.line in 1..n) out.add(e)
                    is LabEvent.Out -> out.add(e)
                    else -> {}
                }
            } } finally { job = null }
            onEnd()
        }
    }

    fun hint() { hints = minOf(p.hints.size, hints + 1); save() }
    fun reveal() { revealed = true; save() }
    fun stop() { job?.cancel(); job = null }
    fun reset() { code.set(p.starter); out.clear(); trace.clear(); s.mind.saveCode(p.id, p.starter) }
    fun keep() = s.mind.saveCode(p.id, code.text)
}

/** Steps through a recorded execution. Each line keeps showing the last shape it produced. */
@Stable
class TraceState {
    var steps by mutableStateOf<List<TraceStep>>(emptyList()); private set
    var at by mutableIntStateOf(0)
    var cut by mutableStateOf(false); private set
    val on get() = steps.isNotEmpty()
    fun set(s: List<TraceStep>, c: Boolean) { steps = s; cut = c; at = (s.size - 1).coerceAtLeast(0) }
    fun clear() { steps = emptyList(); at = 0 }
    val line get() = steps.getOrNull(at)?.let { it.line - 1 } ?: -1
    fun notes(): Map<Int, String> { val m = HashMap<Int, String>(); steps.take(at + 1).forEach { if (it.changes.isNotEmpty()) m[it.line - 1] = it.changes.joinToString("  ") { (n, v) -> if (n == "return") "returns $v" else "$n $v" } }; return m }
}

@Composable
fun TraceBar(t: TraceState, modifier: Modifier = Modifier) {
    val k = ink
    Column(modifier.fillMaxWidth().background(k.ground).padding(horizontal = 14.dp)) {
        val st = t.steps.getOrNull(t.at)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(46.dp).tap("Step back") { t.at = (t.at - 1).coerceAtLeast(0) }, contentAlignment = Alignment.Center) { Say("\u2190", Type.head) }
            Slide(st?.let { (if (it.fn == "<module>") "" else "in ${it.fn}, ") + "line ${it.line}" } ?: "", t.at.toFloat(), 0f..maxOf(1f, t.steps.size - 1f), Modifier.weight(1f), k.t, steps = maxOf(1, t.steps.size - 1), show = { "${it.toInt() + 1} of ${t.steps.size}" + if (t.cut) "+" else "" }) { t.at = it.toInt().coerceIn(0, t.steps.size - 1) }
            Box(Modifier.size(46.dp).tap("Step forward") { t.at = (t.at + 1).coerceAtMost(t.steps.size - 1) }, contentAlignment = Alignment.Center) { Say("\u2192", Type.head) }
            Box(Modifier.size(46.dp).tap("Close trace") { t.clear() }, contentAlignment = Alignment.Center) { Say("\u2715", Type.body, k.muted) }
        }
    }
}

fun marksOf(o: Outcome, file: String? = null): Map<Int, String> {
    val m = HashMap<Int, String>()
    o.failure?.let { if (it.line > 0 && (file == null || it.file == file)) m[it.line - 1] = it.msg }
    o.tests?.results?.firstOrNull { !it.ok && it.line > 0 }?.let { m[it.line - 1] = it.msg }
    return m
}

private enum class Pane { Task, Code, Result }

@Composable
fun ProblemScreen(id: String) {
    val s = LocalServices.current; val scope = rememberCoroutineScope(); val k = ink
    val p = remember(id) { s.content.problem(id) }
    val a = remember(id) { Attempt(s, p, scope) }
    var pane by remember { mutableStateOf(Pane.Task) }
    val wide = LocalWide.current
    LaunchedEffect(Unit) { s.lab.warm() }
    LaunchedEffect(a.code.text) { delay(600); a.keep() }
    DisposableEffect(Unit) { onDispose { a.keep() } }

    val run = { a.run { pane = Pane.Result }; if (!wide) pane = Pane.Result }
    Column(Modifier.fillMaxSize().imePadding()) {
        PageTop(s.content.nodes[p.node]?.title ?: "") { Load(p.concept, p.code, a.solved) }
        if (!wide) Row(Modifier.padding(horizontal = 16.dp, vertical = 4.dp)) { Pick(Pane.entries, pane, { it.name }) { pane = it } }
        @Composable fun code(m: Modifier) = Column(m) {
            CodeEditor(a.code, Modifier.weight(1f).fillMaxWidth(), marksOf(a.out), if (a.trace.on) a.trace.notes() else emptyMap(), if (a.trace.on) a.trace.line else -1, onRun = { run() })
            if (a.trace.on) TraceBar(a.trace)
            SymbolBar(a.code)
        }
        @Composable fun task(m: Modifier) = Column(m.verticalScroll(rememberScrollState())) { Task(s, p, a) }
        @Composable fun result(m: Modifier) = Column(m.verticalScroll(rememberScrollState())) { Result(s, p, a) }
        if (wide) Row(Modifier.weight(1f)) {
            Column(Modifier.weight(1f)) { Column(Modifier.verticalScroll(rememberScrollState())) { if (!a.out.empty || a.job != null) { Result(s, p, a); Rule(space = 12.dp) }; Task(s, p, a) } }
            code(Modifier.weight(1.25f).fillMaxHeight())
        } else when (pane) { Pane.Task -> task(Modifier.weight(1f)); Pane.Code -> code(Modifier.weight(1f)); Pane.Result -> result(Modifier.weight(1f)) }
        Row(Modifier.fillMaxWidth().background(k.ground).navigationBarsPadding().padding(horizontal = 16.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            if (pane == Pane.Task && !wide) Act("Write the code", Modifier.weight(1f)) { pane = Pane.Code }
            else {
                Act(if (a.job != null) "Stop" else "Run tests", Modifier.weight(1f)) { if (a.job != null) a.stop() else run() }
                Quiet("Trace", enabled = a.job == null) { pane = Pane.Code; a.trace { } }
                if (pane != Pane.Task || wide) Quiet("Reset", color = k.muted) { a.reset() }
            }
        }
    }
}

@Composable
private fun Task(s: Services, p: Problem, a: Attempt) {
    val k = ink
    Copyable { Column(Modifier.page().padding(top = 10.dp, bottom = 30.dp)) {
        Say(p.title, Type.title)
        Say("${STAGE_NAMES[p.stage]}, about ${p.minutes} min. Holds ${p.concept} ${if (p.concept == 1) "idea" else "ideas"} at once, code size ${p.code} of 5.", Type.small, k.muted, Modifier.padding(top = 6.dp, bottom = 16.dp))
        Prose(p.brief)
        Section("What this trains") { Prose(p.goals.joinToString("\n") { "- $it" }) }
        val lacking = s.mind.missing(p.node).ifEmpty { if (s.mind.touched(p.node)) emptyList() else listOf(p.node) }
        if (lacking.isNotEmpty()) Section("It assumes") { lacking.forEach { NodeLine(s, it) } }
        Section("Hints") {
            repeat(a.hints) { i -> Row(Modifier.padding(vertical = 6.dp)) { Plain { Say("${i + 1}", Type.codeBold, k.act, Modifier.width(24.dp)) }; RichLine(p.hints[i], Type.voice) } }
            if (a.hints < p.hints.size) Quiet(if (a.hints == 0) "Give me a hint" else "One more hint", Modifier.padding(top = 6.dp)) { a.hint() }
            if (a.hints == 0) Say("Struggling for a few minutes first makes the hint worth more.", Type.small, k.muted, Modifier.padding(top = 8.dp))
        }
        if (!a.solved && !a.revealed && (a.hints == p.hints.size || a.attempts >= 3)) { Spacer(Modifier.height(14.dp)); Link("Show the solution", color = k.muted) { a.reveal() } }
        if (a.revealed && !a.solved) { Section("Solution") { CodeView(p.solution); Say("Read it, close it, and write it again from memory. Reading alone fades within days.", Type.voice, modifier = Modifier.padding(top = 10.dp)) } }
        if (a.solved) After(s, p)
    } }
}

@Composable
private fun After(s: Services, p: Problem) {
    var ref by remember { mutableStateOf(false) }
    Section("Why it works") { Prose(p.why) }
    Section("Walkthrough") { Prose(p.walkthrough); if (ref) CodeView(p.solution, Modifier.padding(top = 12.dp)) else Link("Show the reference solution") { ref = true } }
    Section("Common mistakes") { p.mistakes.forEach { m -> val tag = Regex("^\\[(\\w+)]\\s*").find(m); Row(Modifier.padding(vertical = 5.dp)) { Column { tag?.let { Say(Learner.TAGS[it.groupValues[1]] ?: it.groupValues[1], Type.codeSmall, ink.bad) }; RichLine(m.removePrefix(tag?.value ?: ""), Type.body) } } } }
    if (p.faster.isNotEmpty()) Section("Faster") { Prose(p.faster) }
    if (p.further.isNotEmpty()) Section("Go further") { Prose(p.further.joinToString("\n") { "- $it" }); Quiet("Open in the Bench", Modifier.padding(top = 10.dp)) { s.bench.open(p.title, s.mind.work[p.id]?.code ?: p.solution); s.nav.go(Route.Tab.Bench) } }
}

@Composable
private fun Result(s: Services, p: Problem, a: Attempt) {
    val k = ink
    Copyable { Column(Modifier.page().padding(top = 14.dp, bottom = 30.dp)) {
        when {
            a.job != null && a.out.empty -> { Say(if (s.lab.state is com.lowrank.app.lab.Lab.State.Busy) "Running your code" else "Starting PyTorch", Type.title); Say("The first run after opening the app loads the whole library.", Type.small, k.muted, Modifier.padding(top = 6.dp)) }
            a.out.empty -> Say("Run the tests to see what your code does.", Type.body, k.muted)
        }
        OutcomeView(a.out, variables = false)
        if (a.solved && a.out.tests?.ok == true) {
            Spacer(Modifier.height(18.dp))
            val next = s.queue.getOrNull(1)
            if (s.queue.firstOrNull()?.id == p.id) Act(if (next != null) "Next: ${next.kind.label.lowercase()}, ${next.minutes} min" else "Finish the block", Modifier.fillMaxWidth()) { s.advance() }
            else Act("Back", Modifier.fillMaxWidth()) { s.nav.back() }
            After(s, p)
        }
    } }
}
