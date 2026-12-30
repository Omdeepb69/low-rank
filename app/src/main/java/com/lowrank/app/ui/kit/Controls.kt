package com.lowrank.app.ui.kit

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

val Corner = RoundedCornerShape(3.dp)

/** Pressing darkens towards the ground: no ripple, no bounce. */
@Composable
fun Modifier.tap(label: String? = null, role: Role = Role.Button, enabled: Boolean = true, onClick: () -> Unit): Modifier {
    val src = remember { MutableInteractionSource() }
    val down by src.collectIsPressedAsState()
    val a by animateFloatAsState(if (down) .55f else 1f, label = "press")
    return this.alpha(a).clickable(src, null, enabled, label, role, onClick)
}

@Composable
fun Act(text: String, modifier: Modifier = Modifier, enabled: Boolean = true, onClick: () -> Unit) = Box(
    modifier.heightIn(min = 52.dp).clip(Corner).background(if (enabled) ink.act else ink.line).tap(enabled = enabled, onClick = onClick).padding(horizontal = 22.dp, vertical = 14.dp),
    contentAlignment = Alignment.Center,
) { Say(text, Type.head, if (enabled) ink.onAct else ink.muted, maxLines = 1) }

@Composable
fun Quiet(text: String, modifier: Modifier = Modifier, color: Color = ink.text, enabled: Boolean = true, onClick: () -> Unit) = Box(
    modifier.heightIn(min = 48.dp).clip(Corner).border(1.dp, ink.line, Corner).tap(enabled = enabled, onClick = onClick).padding(horizontal = 16.dp, vertical = 10.dp),
    contentAlignment = Alignment.Center,
) { Say(text, Type.smallBold.copy(fontSize = Type.body.fontSize * .94), if (enabled) color else ink.muted, maxLines = 1) }

@Composable
fun Link(text: String, modifier: Modifier = Modifier, color: Color = ink.act, onClick: () -> Unit) =
    Box(modifier.heightIn(min = 48.dp).tap(onClick = onClick), contentAlignment = Alignment.CenterStart) { Say(text, Type.smallBold.copy(fontSize = Type.body.fontSize * .94), color) }

/** A row of words, one of which is on. */
@Composable
fun <T> Pick(options: List<T>, selected: T, name: (T) -> String, modifier: Modifier = Modifier, onPick: (T) -> Unit) {
    Row(modifier.horizontalScroll(rememberScrollState()).clip(Corner).background(ink.raised)) {
        options.forEach { o ->
            val on = o == selected
            Box(
                Modifier.heightIn(min = 44.dp).clip(Corner).background(if (on) ink.act else Color.Transparent)
                    .tap(role = Role.Tab) { onPick(o) }.semantics { this.selected = on }.padding(horizontal = 13.dp),
                contentAlignment = Alignment.Center,
            ) { Say(name(o), Type.smallBold, if (on) ink.onAct else ink.muted, maxLines = 1) }
        }
    }
}

@Composable
fun Toggle(name: String, on: Boolean, modifier: Modifier = Modifier, onChange: (Boolean) -> Unit) = Row(
    modifier.heightIn(min = 44.dp).toggleable(on, name, onChange), verticalAlignment = Alignment.CenterVertically,
) {
    val k = ink
    Canvas(Modifier.size(18.dp)) {
        drawRoundRect(if (on) k.act else k.muted, style = if (on) androidx.compose.ui.graphics.drawscope.Fill else androidx.compose.ui.graphics.drawscope.Stroke(1.6.dp.toPx()), cornerRadius = CornerRadius(3.dp.toPx()))
        if (on) { drawLine(k.onAct, Offset(size.width * .24f, size.height * .52f), Offset(size.width * .43f, size.height * .72f), 2.dp.toPx()); drawLine(k.onAct, Offset(size.width * .43f, size.height * .72f), Offset(size.width * .78f, size.height * .3f), 2.dp.toPx()) }
    }
    Spacer(Modifier.width(9.dp)); Say(name, Type.small, k.text)
}

@Composable
private fun Modifier.toggleable(on: Boolean, name: String, f: (Boolean) -> Unit) = this.tap(name, Role.Checkbox) { f(!on) }.semantics { toggleableState = if (on) androidx.compose.ui.state.ToggleableState.On else androidx.compose.ui.state.ToggleableState.Off }

/** Label, value and track in one line of thumb-sized height. */
@Composable
fun Slide(name: String, value: Float, range: ClosedFloatingPointRange<Float>, modifier: Modifier = Modifier, color: Color = ink.act, steps: Int = 0, show: (Float) -> String = { "%.2f".format(it) }, onChange: (Float) -> Unit) {
    val k = ink
    val change by rememberUpdatedState(onChange)
    fun snap(f: Float): Float { val x = f.coerceIn(0f, 1f); val q = if (steps > 0) (x * steps).roundToInt() / steps.toFloat() else x; return range.start + q * (range.endInclusive - range.start) }
    Column(modifier.semantics(mergeDescendants = true) {
        progressBarRangeInfo = ProgressBarRangeInfo(value, range, if (steps > 0) steps - 1 else 0)
        setProgress { change(it.coerceIn(range)); true }
    }) {
        Row(Modifier.fillMaxWidth().padding(top = 8.dp)) { Say(name, Type.small, k.muted, Modifier.weight(1f), 1); Say(show(value), Type.codeBold, color) }
        Canvas(Modifier.fillMaxWidth().height(36.dp)
            .pointerInput(range, steps) { detectTapGestures { change(snap(it.x / size.width)) } }
            .pointerInput(range, steps) { detectHorizontalDragGestures { p, _ -> p.consume(); change(snap(p.position.x / size.width)) } }) {
            val f = ((value - range.start) / (range.endInclusive - range.start)).coerceIn(0f, 1f)
            val y = size.height / 2; val h = 4.dp.toPx(); val r = 9.dp.toPx()
            drawRoundRect(k.line, Offset(0f, y - h / 2), Size(size.width, h), CornerRadius(h))
            drawRoundRect(color, Offset(0f, y - h / 2), Size(size.width * f, h), CornerRadius(h))
            if (steps in 1..16) for (i in 0..steps) drawCircle(k.ground, 1.2.dp.toPx(), Offset(size.width * i / steps, y))
            drawRoundRect(color, Offset((size.width * f - r / 2).coerceIn(0f, size.width - r), y - r), Size(r, 2 * r), CornerRadius(3.dp.toPx()))
        }
    }
}

@Composable
fun Entry(value: String, onChange: (String) -> Unit, modifier: Modifier = Modifier, hint: String = "", style: TextStyle = Type.body, number: Boolean = false, single: Boolean = true, onDone: () -> Unit = {}) {
    val k = ink
    BasicTextField(value, onChange, modifier.heightIn(min = 48.dp).clip(Corner).background(k.raised).padding(horizontal = 14.dp, vertical = 12.dp),
        textStyle = style.copy(color = k.text), cursorBrush = SolidColor(k.act), singleLine = single,
        keyboardOptions = KeyboardOptions(keyboardType = if (number) KeyboardType.Number else KeyboardType.Text, imeAction = if (single) ImeAction.Done else ImeAction.Default),
        keyboardActions = KeyboardActions(onDone = { onDone() }),
        decorationBox = { inner -> Box { if (value.isEmpty()) Say(hint, style, k.muted); inner() } })
}

@Composable
fun Rule(modifier: Modifier = Modifier, space: Dp = 0.dp) = Box(modifier.padding(vertical = space).fillMaxWidth().height(1.dp).background(ink.line))

/** (B, T, C) with each axis in its own ink. */
@Composable
fun ShapeText(dims: List<Any>, names: List<String> = emptyList(), style: TextStyle = Type.codeBold) {
    val k = ink
    androidx.compose.foundation.text.BasicText(androidx.compose.ui.text.buildAnnotatedString {
        append("(")
        dims.forEachIndexed { i, d ->
            if (i > 0) append(", ")
            val c = k.axis(names.getOrNull(i) ?: d.toString()) ?: k.text
            pushStyle(androidx.compose.ui.text.SpanStyle(color = c)); append(d.toString()); pop()
        }
        if (dims.size == 1) append(",")
        append(")")
    }, style = style.copy(color = k.muted))
}
