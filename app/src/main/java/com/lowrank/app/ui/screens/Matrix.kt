package com.lowrank.app.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.mind.Learner
import com.lowrank.app.ui.LocalWide
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*

/**
 * The curriculum as the matrix it is. Rows are ideas, columns are the places they work.
 * Slide a finger over it to read any cell; its prerequisites and descendants light up as curves.
 */
@Composable
fun MatrixScreen() {
    val s = LocalServices.current
    var picked by rememberSaveable { mutableStateOf(s.planner.nextSession()?.teaches?.firstOrNull() ?: s.content.core.nodes.first().id) }
    if (LocalWide.current) Row(Modifier.fillMaxSize().padding(16.dp)) {
        MatrixGrid(s, picked, Modifier.weight(1.5f).fillMaxHeight()) { picked = it }
        Spacer(Modifier.width(24.dp))
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) { Readout(s, picked, true) { picked = it } }
    } else Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f)) { com.lowrank.app.ui.CapText(1f) { MatrixGrid(s, picked, Modifier.fillMaxSize().padding(horizontal = 8.dp)) { picked = it } } }
        Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) { Readout(s, picked, false) { picked = it } }
    }
}

@Composable
fun MatrixGrid(s: Services, picked: String, modifier: Modifier, onPick: (String) -> Unit) {
    val k = ink; val tm = rememberTextMeasurer(); val haptic = LocalHapticFeedback.current
    val ideas = s.content.core.ideas; val lands = s.content.core.lands
    val nodes = s.content.nodes
    val v = s.mind.version
    val strength = remember(v) { nodes.keys.associateWith { s.mind.strength(it).toFloat() } }
    val route = remember(v) { s.planner.route() }
    val row = remember { ideas.withIndex().associate { it.value.id to it.index } }
    val col = remember { lands.withIndex().associate { it.value.id to it.index } }
    val known = strength.count { it.value >= Learner.KNOWN }
    val density = androidx.compose.ui.platform.LocalDensity.current
    val tex = remember(k, density) { ideas.map { Tex.get(it.tex, with(density) { 11.dp.toPx() }, k.muted, k) } }
    val texOn = remember(k, density) { ideas.map { Tex.get(it.tex, with(density) { 11.dp.toPx() }, k.text, k) } }
    val pick by rememberUpdatedState(onPick); val now by rememberUpdatedState(picked)
    Canvas(modifier.fillMaxWidth().semantics { contentDescription = "Knowledge matrix, ${ideas.size} ideas by ${lands.size} territories. $known of ${nodes.size} nodes known. Selected: ${nodes[picked]?.title}" }
        .pointerInput(Unit) {
            awaitEachGesture {
                fun at(p: Offset) {
                    val l = 62.dp.toPx(); val t = 90.dp.toPx(); val cw = (size.width - l - 16.dp.toPx()) / lands.size; val ch = (size.height - t) / ideas.size
                    val r = ((p.y - t) / ch).toInt().coerceIn(0, ideas.size - 1); val c = ((p.x - l) / cw).toInt().coerceIn(0, lands.size - 1)
                    // The nearest filled cell in this row wins, so a thumb never lands on nothing.
                    val id = lands.indices.sortedBy { kotlin.math.abs(it - c) }.firstNotNullOfOrNull { j -> "${ideas[r].id}.${lands[j].id}".takeIf { it in nodes } }
                    if (id != null && id != now) { pick(id); haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove) }
                }
                val d = awaitFirstDown(); at(d.position); d.consume()
                while (true) { val e = awaitPointerEvent(); val c = e.changes.first(); if (!c.pressed) break; at(c.position); c.consume() }
            }
        }) {
        val l = 62.dp.toPx(); val t = 90.dp.toPx(); val cw = (size.width - l - 16.dp.toPx()) / lands.size; val ch = (size.height - t) / ideas.size
        val pr = row[picked.substringBefore('.')] ?: 0; val pc = col[picked.substringAfter('.')] ?: 0
        fun centre(id: String) = Offset(l + ((col[id.substringAfter('.')] ?: 0) + .5f) * cw, t + ((row[id.substringBefore('.')] ?: 0) + .5f) * ch)
        lands.forEachIndexed { j, a ->
            rotate(-62f, Offset(l + (j + .5f) * cw, t - 7.dp.toPx())) { label(tm, a.name, Offset(l + (j + .5f) * cw, t - 7.dp.toPx()), if (j == pc) k.text else k.muted, if (j == pc) Type.codeSmall.copy(fontWeight = androidx.compose.ui.text.font.FontWeight.Bold) else Type.codeSmall, 0f, .5f) }
        }
        val pad = 1.dp.toPx()
        ideas.forEachIndexed { i, a ->
            (if (i == pr) texOn[i] else tex[i])?.let { b -> val f = minOf(1f, (l - 12.dp.toPx()) / b.width, (ch * .86f) / b.height)
                translate(l - 7.dp.toPx() - b.width * f, t + (i + .5f) * ch - b.height * f / 2) { drawIntoCanvas { c -> c.nativeCanvas.save(); c.nativeCanvas.scale(f, f); b.drawable.setBounds(0, 0, b.width, b.height); b.drawable.draw(c.nativeCanvas); c.nativeCanvas.restore() } } }
            lands.forEachIndexed { j, b ->
                val id = "${a.id}.${b.id}"; val o = Offset(l + j * cw + pad, t + i * ch + pad); val z = Size(cw - 2 * pad, ch - 2 * pad)
                if (id !in nodes) { drawCircle(k.line.copy(alpha = .55f), .9.dp.toPx(), Offset(l + (j + .5f) * cw, t + (i + .5f) * ch)) }
                else {
                    val x = strength[id] ?: 0f
                    drawRect(k.heat(if (x <= 0f) 0f else .16f + .84f * x), o, z, alpha = if (id in route) 1f else .45f)
                    if (id in s.mind.claims && !s.mind.touched(id)) drawRect(k.ground, Offset(o.x + z.width * .3f, o.y + z.height * .3f), Size(z.width * .4f, z.height * .4f))
                }
            }
        }
        fun link(a: String, b: String, c: androidx.compose.ui.graphics.Color) {
            val p = centre(a); val q = centre(b)
            val path = Path().apply { moveTo(p.x, p.y); quadraticTo((p.x + q.x) / 2 - (q.y - p.y) * .18f, (p.y + q.y) / 2 + (q.x - p.x) * .18f, q.x, q.y) }
            drawPath(path, k.ground, style = Stroke(4.dp.toPx())); drawPath(path, c, style = Stroke(1.6.dp.toPx())); drawCircle(c, 3.dp.toPx(), p)
        }
        s.content.leadsTo[picked].orEmpty().forEach { link(it, picked, k.t) }
        nodes[picked]?.needs?.forEach { link(it, picked, k.b) }
        drawRect(k.text, Offset(l + pc * cw - .5f, t + pr * ch - .5f), Size(cw + 1, ch + 1), style = Stroke(2.dp.toPx()))
    }
}

@Composable
private fun ColumnScope.Readout(s: Services, id: String, long: Boolean, onPick: (String) -> Unit) {
    val k = ink; val n = s.content.nodes[id] ?: return; val idea = s.content.ideas[n.idea]!!; val land = s.content.lands[n.land]!!
    s.mind.version
    val missing = s.mind.missing(id)
    // Room for a title of two lines, so the matrix does not move while a finger slides over it.
    Copyable { Column(Modifier.heightIn(min = if (long) 0.dp else (110 * androidx.compose.ui.platform.LocalDensity.current.fontScale).dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Say("${idea.name} in ${land.name}", Type.small, k.muted, Modifier.weight(1f), 1)
            Say(strengthWord(s, id), Type.small, k.muted)
        }
        Say(n.title, Type.title, modifier = Modifier.padding(top = 2.dp), maxLines = 2)
        Say(n.gloss, Type.body, k.text, Modifier.padding(top = 4.dp), if (long) 5 else 2)
    } }
    if (long) {
        Spacer(Modifier.height(14.dp)); Copyable { Say(idea.claim, Type.voice, k.muted) }; Spacer(Modifier.height(10.dp))
        if (n.needs.isNotEmpty()) { Legend("Builds on", k.b); n.needs.forEach { NodeLine(s, it) { onPick(it) } } }
        s.content.leadsTo[id]?.let { l -> Spacer(Modifier.height(10.dp)); Legend("Opens the way to", k.t); l.forEach { x -> NodeLine(s, x) { onPick(x) } } }
        Spacer(Modifier.height(16.dp))
    } else {
        Spacer(Modifier.height(10.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) { Legend("builds on ${n.needs.size}", k.b); Legend("leads to ${s.content.leadsTo[id].orEmpty().size}", k.t); if (missing.isNotEmpty()) Say("${missing.size} not known yet", Type.small, k.muted, maxLines = 1) }
        Spacer(Modifier.height(8.dp))
    }
    Act("Open", Modifier.fillMaxWidth()) { s.nav.go(Route.Node(id)) }
}

fun strengthWord(s: Services, id: String): String {
    val x = s.mind.strength(id); val sk = s.mind.skill(id)
    return when {
        id in s.mind.claims && !s.mind.touched(id) -> "claimed, not yet tested"
        !s.mind.touched(id) -> "new"
        sk - x > .2 -> "fading, ${(x * 100).toInt()}%"
        else -> "${(x * 100).toInt()}% strong"
    }
}

@Composable private fun Legend(text: String, c: androidx.compose.ui.graphics.Color) = Row(verticalAlignment = Alignment.CenterVertically) {
    Canvas(Modifier.size(14.dp, 3.dp)) { drawRect(c) }; Spacer(Modifier.width(6.dp)); Say(text, Type.small, ink.muted, maxLines = 1)
}

@Composable
fun NodeLine(s: Services, id: String, onClick: () -> Unit = { s.nav.go(Route.Node(id)) }) {
    val k = ink; val n = s.content.nodes[id] ?: return; s.mind.version
    Plain { Row(Modifier.fillMaxWidth().heightIn(min = 46.dp).tap(onClick = onClick), verticalAlignment = Alignment.CenterVertically) {
        val x = s.mind.strength(id).toFloat()
        Canvas(Modifier.size(16.dp)) { drawRect(k.heat(if (x <= 0) 0f else .16f + .84f * x)) }
        Spacer(Modifier.width(12.dp)); Say(n.title, Type.body, modifier = Modifier.weight(1f), maxLines = 1)
        Say(s.content.lands[n.land]!!.name, Type.small, k.muted)
    } }
}
