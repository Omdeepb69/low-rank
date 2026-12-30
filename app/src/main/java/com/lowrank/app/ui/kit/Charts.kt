package com.lowrank.app.ui.kit

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.pow

fun num(v: Float): String = when {
    v.isNaN() -> "nan"; v.isInfinite() -> if (v > 0) "inf" else "-inf"; v == 0f -> "0"
    abs(v) >= 10000 || abs(v) < .001 -> "%.1e".format(v)
    abs(v) >= 100 -> "%.0f".format(v); abs(v) >= 10 -> "%.1f".format(v).removeSuffix(".0"); else -> "%.3f".format(v).trimEnd('0').trimEnd('.')
}

/** An axis number short enough for the margin. Values that are zero next to the span of the axis print as 0. */
private fun tick(v: Float, span: Float): String = when {
    abs(v) < span * 1e-3f -> "0"; abs(v) >= 10000 -> (if (v < 0) "-" else "") + big(abs(v).toDouble()).replace(".0", "")
    abs(v) < .001f || abs(v) >= 1 -> num(v).let { if (it.length > 6) "%.0e".format(v) else if (abs(v) >= 1 && abs(v) < 10) "%.1f".format(v).removeSuffix(".0") else it }
    else -> "%.3f".format(v).trimEnd('0')
}

fun big(v: Double): String = when {
    v >= 1e15 -> "%.1fP".format(v / 1e15); v >= 1e12 -> "%.1fT".format(v / 1e12); v >= 1e9 -> "%.1fG".format(v / 1e9)
    v >= 1e6 -> "%.1fM".format(v / 1e6); v >= 1e3 -> "%.1fk".format(v / 1e3); else -> "%.0f".format(v)
}

fun DrawScope.label(tm: TextMeasurer, s: String, at: Offset, color: Color, style: TextStyle = Type.codeSmall, ax: Float = 0f, ay: Float = 0f) {
    val l = tm.measure(s, style.copy(color = color), maxLines = 1, softWrap = false)
    drawText(l, topLeft = Offset(at.x - l.size.width * ax, at.y - l.size.height * ay))
}

/** A matrix as heat. Values are printed when the cells are large enough to hold them. */
@Composable
fun Heat(rows: Int, cols: Int, modifier: Modifier = Modifier, cell: Dp = 26.dp, maxCell: Dp = cell, signed: Boolean = true, scale: Float? = null,
         rowNames: List<String> = emptyList(), colNames: List<String> = emptyList(), mark: (Int, Int) -> Color? = { _, _ -> null }, values: Boolean = true,
         describe: String = "", onTap: ((Int, Int) -> Unit)? = null, at: (Int, Int) -> Float) {
    val k = ink; val tm = rememberTextMeasurer()
    val tap by rememberUpdatedState(onTap)
    BoxWithConstraints(modifier) {
        val left = if (rowNames.isEmpty()) 0.dp else 52.dp; val top = if (colNames.isEmpty()) 0.dp else 20.dp
        val c = minOf(maxCell, (maxWidth - left) / cols)
        Canvas(Modifier.size(left + c * cols, top + c * rows).semantics { contentDescription = describe.ifEmpty { "$rows by $cols matrix" } }
            .then(if (onTap == null) Modifier else Modifier.pointerInput(rows, cols) {
                awaitEachGesture { val d = awaitFirstDown(); val s = c.toPx(); val i = floor((d.position.y - top.toPx()) / s).toInt(); val j = floor((d.position.x - left.toPx()) / s).toInt(); if (i in 0 until rows && j in 0 until cols) tap?.invoke(i, j) }
            })) {
            val s = c.toPx(); val l = left.toPx(); val t = top.toPx()
            var m = scale ?: 0f
            if (scale == null) for (i in 0 until rows) for (j in 0 until cols) { val v = at(i, j); if (v.isFinite()) m = maxOf(m, abs(v)) }
            if (m == 0f) m = 1f
            val gap = if (s > 12) 1.dp.toPx() else 0f
            for (i in 0 until rows) for (j in 0 until cols) {
                val v = at(i, j)
                val bg = if (signed) k.signed(v / m) else if (v.isNaN()) k.bad else k.heat(v / m)
                drawRect(bg, Offset(l + j * s, t + i * s), Size(s - gap, s - gap))
                mark(i, j)?.let { drawRect(it, Offset(l + j * s + 1, t + i * s + 1), Size(s - gap - 2, s - gap - 2), style = Stroke(2.dp.toPx())) }
                if (values && s >= 24.dp.toPx()) label(tm, if (abs(v) >= 10 || v == v.toInt().toFloat()) "%.0f".format(v) else "%.1f".format(v).replace("0.", "."), Offset(l + j * s + (s - gap) / 2, t + i * s + (s - gap) / 2), k.on(bg), Type.codeSmall, .5f, .5f)
            }
            rowNames.take(rows).forEachIndexed { i, n -> label(tm, n.take(6), Offset(l - 6.dp.toPx(), t + i * s + s / 2), k.muted, ax = 1f, ay = .5f) }
            colNames.take(cols).forEachIndexed { j, n -> label(tm, n.take((s / 7.sp.toPx()).toInt().coerceAtLeast(1)), Offset(l + j * s + s / 2, t - 4.dp.toPx()), k.muted, ax = .5f, ay = 1f) }
        }
    }
}

class Series(val name: String, val color: Color, val x: FloatArray, val y: FloatArray)

/** Lines with direct labels. Touch and drag to read exact values. */
@Composable
fun Lines(series: List<Series>, modifier: Modifier = Modifier, height: Dp = 190.dp, log: Boolean = false, yRange: ClosedFloatingPointRange<Float>? = null, xRange: ClosedFloatingPointRange<Float>? = null,
          marker: Float? = null, xName: String = "", yName: String = "", legend: Boolean = true) {
    val k = ink; val tm = rememberTextMeasurer()
    var probe by remember { mutableStateOf<Float?>(null) }
    val live = series.filter { it.x.isNotEmpty() }
    fun f(v: Float) = if (log) log10(maxOf(v, 1e-12f)) else v
    val xs = live.flatMap { listOf(it.x.min(), it.x.max()) }
    val x0 = xRange?.start ?: xs.minOrNull() ?: 0f; val x1 = (xRange?.endInclusive ?: xs.maxOrNull() ?: 1f).let { if (it <= x0) x0 + 1 else it }
    val ys = live.flatMap { s -> s.y.filter { it.isFinite() }.map(::f) }
    var y0 = yRange?.start?.let(::f) ?: ys.minOrNull() ?: 0f; var y1 = yRange?.endInclusive?.let(::f) ?: ys.maxOrNull() ?: 1f
    if (y1 - y0 < 1e-6f) { y0 -= .5f; y1 += .5f }
    Column(modifier) {
        if (legend && (live.size > 1 || probe != null)) FlowRow(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            probe?.let { Say("${xName.ifEmpty { "x" }} ${num(it)}", Type.codeSmall, k.muted) }
            live.forEach { s ->
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Canvas(Modifier.size(10.dp, 3.dp)) { drawRect(s.color) }
                    Spacer(Modifier.width(5.dp))
                    val v = probe?.let { p -> s.y[s.x.indices.minBy { abs(s.x[it] - p) }] }
                    Say(s.name + (v?.let { "  " + num(it) } ?: ""), Type.codeSmall, k.text)
                }
            }
        }
        Canvas(Modifier.fillMaxWidth().height(height).semantics { contentDescription = live.joinToString { "${it.name} ends at ${num(it.y.last())}" } }
            .pointerInput(x0, x1) {
                awaitEachGesture {
                    var p = awaitFirstDown(requireUnconsumed = false)
                    val left = 38.dp.toPx()
                    while (true) {
                        probe = x0 + ((p.position.x - left) / (size.width - left)).coerceIn(0f, 1f) * (x1 - x0)
                        val e = awaitPointerEvent(); p = e.changes.first(); if (!p.pressed) break
                    }
                    probe = null
                }
            }) {
            val l = 38.dp.toPx(); val b = size.height - 16.dp.toPx(); val t = 6.dp.toPx(); val r = size.width
            fun px(x: Float) = l + (x - x0) / (x1 - x0) * (r - l)
            fun py(y: Float) = b - (f(y) - y0) / (y1 - y0) * (b - t)
            for (i in 0..3) {
                val y = b - (b - t) * i / 3; val v = y0 + (y1 - y0) * i / 3
                drawLine(k.line, Offset(l, y), Offset(r, y), 1f)
                label(tm, tick(if (log) 10f.pow(v) else v, if (log) 0f else y1 - y0), Offset(l - 5.dp.toPx(), y), k.muted, ax = 1f, ay = .5f)
            }
            label(tm, num(x0), Offset(l, b + 2.dp.toPx()), k.muted); label(tm, num(x1), Offset(r, b + 2.dp.toPx()), k.muted, ax = 1f)
            if (xName.isNotEmpty()) label(tm, xName, Offset((l + r) / 2, b + 2.dp.toPx()), k.muted, ax = .5f)
            if (yName.isNotEmpty()) label(tm, yName, Offset(l + 4.dp.toPx(), t), k.muted)
            live.forEach { s ->
                val path = Path(); var pen = false
                for (i in s.x.indices) { if (!s.y[i].isFinite()) { pen = false; continue }; val x = px(s.x[i]).coerceIn(l - 1, r + 1); val y = py(s.y[i]).coerceIn(-size.height, 2 * size.height); if (pen) path.lineTo(x, y) else path.moveTo(x, y); pen = true }
                clipRect(l - 2, t - 2.dp.toPx(), r + 2, b + 2.dp.toPx()) { drawPath(path, s.color, style = Stroke(2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)) }
                if (s.x.size == 1) drawCircle(s.color, 3.dp.toPx(), Offset(px(s.x[0]), py(s.y[0])))
            }
            (probe ?: marker)?.let { m -> if (m in x0..x1) { drawLine(k.text, Offset(px(m), t), Offset(px(m), b), 1.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f)))
                live.forEach { s -> val i = s.x.indices.minBy { abs(s.x[it] - m) }; if (s.y[i].isFinite()) drawCircle(s.color, 4.dp.toPx(), Offset(px(s.x[i]), py(s.y[i]).coerceIn(t, b))) } } }
        }
    }
}

/** Horizontal parts of a whole, labelled in place. */
@Composable
fun Parts(parts: List<Triple<String, Float, Color>>, total: Float, modifier: Modifier = Modifier, unit: (Float) -> String) {
    val k = ink
    Column(modifier, verticalArrangement = Arrangement.spacedBy(7.dp)) {
        parts.forEach { (n, v, c) ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Say(n, Type.small, k.text, Modifier.width(118.dp), 1)
                Canvas(Modifier.weight(1f).height(14.dp)) { drawRect(k.raised); drawRect(c, size = Size(size.width * (v / total).coerceIn(0f, 1f), size.height)) }
                Box(Modifier.width(74.dp), contentAlignment = Alignment.CenterEnd) { Say(unit(v), Type.codeSmall, k.muted, maxLines = 1) }
            }
        }
    }
}

fun gaussian(r: java.util.Random) = r.nextGaussian().toFloat()
fun softmax(z: FloatArray, temp: Float = 1f): FloatArray {
    val m = z.filter { it.isFinite() }.maxOrNull() ?: 0f
    val e = FloatArray(z.size) { if (z[it].isFinite()) kotlin.math.exp((z[it] - m) / temp) else 0f }
    val s = e.sum(); return FloatArray(z.size) { e[it] / s }
}
fun log2(x: Float) = ln(x) / ln(2f)
