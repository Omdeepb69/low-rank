package com.lowrank.app.ui.kit

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.*
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import com.lowrank.app.lab.*
import com.lowrank.app.mind.Learner

/** Everything one execution produced, folded into drawable state. */
@Stable
class Outcome {
    var text by mutableStateOf(""); private set
    var failure by mutableStateOf<LabEvent.Failure?>(null)
    var tests by mutableStateOf<LabEvent.Tests?>(null)
    var trace by mutableStateOf<LabEvent.Trace?>(null)
    var ms by mutableStateOf<Double?>(null)
    var vars by mutableStateOf<List<Var>>(emptyList())
    val shows = mutableStateListOf<Var>()
    var profile by mutableStateOf<List<OpCost>>(emptyList())
    private val xs = LinkedHashMap<String, Pair<ArrayList<Float>, ArrayList<Float>>>()
    var plotTick by mutableIntStateOf(0); private set
    val empty get() = text.isEmpty() && failure == null && tests == null && shows.isEmpty() && plotTick == 0 && profile.isEmpty() && ms == null

    fun clear() { text = ""; failure = null; tests = null; trace = null; ms = null; vars = emptyList(); shows.clear(); profile = emptyList(); xs.clear(); plotTick = 0 }
    fun add(e: LabEvent) { when (e) {
        is LabEvent.Out -> text = (text + e.s).takeLast(30000)
        is LabEvent.Failure -> failure = e
        is LabEvent.Tests -> tests = e
        is LabEvent.Trace -> trace = e
        is LabEvent.Done -> ms = e.ms
        is LabEvent.Vars -> vars = e.v
        is LabEvent.Show -> shows.add(e.v)
        is LabEvent.Profile -> profile = e.rows
        is LabEvent.Plot -> { e.y.forEach { (n, v) -> val s = xs.getOrPut(n) { ArrayList<Float>() to ArrayList() }; s.first.add(e.x); s.second.add(v) }; plotTick++ }
        is LabEvent.Ready -> {}
    } }
    fun series(colors: List<androidx.compose.ui.graphics.Color>) = xs.entries.mapIndexed { i, (n, s) -> Series(n, colors[i % colors.size], s.first.toFloatArray(), s.second.toFloatArray()) }
}

@Composable
fun FailureView(f: LabEvent.Failure, modifier: Modifier = Modifier) {
    val k = ink
    Column(modifier.fillMaxWidth().border(1.dp, k.bad, Corner).padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Say(if (f.line > 0) "${f.type}, line ${f.line}" else f.type, Type.head, k.bad)
        Say(f.msg.ifEmpty { "No message." }, Type.code)
        if (f.advice.isNotEmpty()) Say(f.advice, Type.voice)
        if (f.locals.isNotEmpty()) {
            Say("What your variables held at that line", Type.small, k.muted)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) { f.locals.forEach { (n, v) -> Say("$n $v", Type.codeSmall) } }
        }
    }
}

@Composable
fun TestsView(t: LabEvent.Tests, modifier: Modifier = Modifier) {
    val k = ink; val ok = t.results.count { it.ok }
    Column(modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        if (t.results.isNotEmpty()) Say(if (t.ok) "All ${t.results.size} tests pass" else "$ok of ${t.results.size} tests pass", Type.title, if (t.ok) k.good else k.text)
        t.results.sortedBy { it.ok }.forEach { r ->
            Row {
                Plain { Say(if (r.ok) "\u2713" else "\u2717", Type.codeBold, if (r.ok) k.good else k.bad, Modifier.width(24.dp)) }
                Column(Modifier.weight(1f)) {
                    Say(r.name + if (r.hidden) "  (hidden)" else "", if (r.ok) Type.small else Type.smallBold, if (r.ok) k.muted else k.text)
                    if (!r.ok) {
                        Say(r.msg, Type.voice, modifier = Modifier.padding(top = 3.dp))
                        if (r.advice.isNotEmpty()) Say(r.advice, Type.small, k.muted, Modifier.padding(top = 3.dp))
                        Say(listOfNotNull(Learner.TAGS[r.tag], if (r.line > 0) "line ${r.line}" else null).joinToString(", "), Type.codeSmall, k.bad, Modifier.padding(top = 3.dp))
                    }
                }
            }
        }
    }
}

@Composable
fun VarView(v: Var, modifier: Modifier = Modifier, open: Boolean = false) {
    val k = ink; var more by remember(v) { mutableStateOf(open) }
    Column(modifier.fillMaxWidth().padding(bottom = if (more) 8.dp else 0.dp)) {
        Plain { Row(Modifier.fillMaxWidth().heightIn(min = 44.dp).tap { more = !more }, verticalAlignment = Alignment.CenterVertically) {
            Say(v.name, Type.codeBold, k.text, Modifier.weight(1f), 1)
            when (v.kind) {
                "tensor", "array" -> { ShapeText(v.shape); Spacer(Modifier.width(10.dp)); Say(v.dtype + if (v.grad) " grad" else "", Type.codeSmall, k.muted) }
                "module" -> Say("${v.type}  ${big(v.params.toDouble())} params", Type.codeSmall, k.muted)
                else -> Say(v.text, Type.codeSmall, k.muted, Modifier.weight(1.4f, false), 1)
            }
        } }
        if (more && v.kind !in setOf("tensor", "array", "module")) Say(v.text, Type.codeSmall, k.text)
        if (v.bad > 0) Say("${v.bad} values are nan or inf", Type.small, k.bad)
        if (more && (v.kind == "tensor" || v.kind == "array")) {
            Say(listOfNotNull(v.stats.joinToString("  ") { "${it.first} ${it.second}" }.ifEmpty { null }, if (v.stride.isEmpty()) null else "stride ${v.stride.joinToString(",", "(", ")")}" + if (v.contiguous) "" else ", not contiguous", v.fn.ifEmpty { null }?.let { "made by $it" }).joinToString("\n"), Type.codeSmall, k.muted, Modifier.padding(vertical = 6.dp))
            v.grid?.let { g ->
                Heat(g.rows, g.cols, cell = 34.dp, describe = "Values of ${v.name}") { i, j -> g.v[i * g.cols + j] }
                if (g.rows < g.ofRows || g.cols < g.ofCols || v.shape.size > 2) Say("first ${g.rows} x ${g.cols} of the last two axes", Type.codeSmall, k.muted, Modifier.padding(top = 4.dp))
            }
        }
        if (v.kind == "module" && more) Column(Modifier.padding(top = 6.dp).horizontalScroll(rememberScrollState())) {
            v.modules.forEach { m ->
                BasicText(buildAnnotatedString {   // one line of text, so that it is copied as one line
                    withStyle(SpanStyle(color = k.text)) { append("  ".repeat(m.depth) + m.name.substringAfterLast('.') + " ") }
                    append(m.type + " ")
                    m.out?.let { append(shapeInk(it, when (it.size) { 3 -> listOf("B", "T", "C"); 4 -> listOf("B", "C", "h", "w"); 2 -> listOf("B", "C"); else -> emptyList() }, k)) }
                    if (m.own > 0) withStyle(SpanStyle(color = k.act)) { append("  " + big(m.own.toDouble())) }
                }, Modifier.padding(vertical = 1.dp), Type.code.copy(color = k.muted), softWrap = false)
            }
        }
    }
}

@Composable
fun OutcomeView(o: Outcome, modifier: Modifier = Modifier, variables: Boolean = true) {
    val k = ink
    Column(modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        o.failure?.let { FailureView(it) }
        o.tests?.let { TestsView(it) }
        if (o.plotTick > 0) { var log by remember { mutableStateOf(false) }
            val s = remember(o.plotTick, k) { o.series(k.series) }
            Column { Lines(s, log = log, xName = "step"); Toggle("Logarithmic", log) { log = it } } }
        o.shows.forEach { VarView(it, open = true) }
        if (o.profile.isNotEmpty()) Parts(o.profile.map { Triple(it.op, it.share.toFloat(), k.t) }, 1f) { v -> "%.0f%%".format(v * 100) }
        if (o.text.isNotEmpty()) Row(Modifier.fillMaxWidth().background(k.raised)) {
            Box(Modifier.weight(1f).horizontalScroll(rememberScrollState()).padding(12.dp)) { Say(o.text.trimEnd(), Type.code) }
            CopyMark(o.text.trimEnd(), "Copy output")
        }
        o.ms?.let { if (o.tests == null && it > 0) Say(if (o.failure == null) "Finished in ${if (it < 1000) "%.0f ms".format(it) else "%.1f s".format(it / 1000)}" else "Stopped", Type.codeSmall, k.muted) }
        if (variables && o.vars.isNotEmpty()) Column { Say("Variables", Type.head, modifier = Modifier.padding(bottom = 4.dp)); o.vars.forEach { Rule(); VarView(it) } }
    }
}

fun <T> SnapshotStateList<T>.swap(l: List<T>) { clear(); addAll(l) }
