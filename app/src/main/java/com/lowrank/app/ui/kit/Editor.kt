package com.lowrank.app.ui.kit

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.input.key.*
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp

/** Holds one file being edited, with its own undo history. */
@Stable
class CodeState(initial: String) {
    var value by mutableStateOf(TextFieldValue(initial)); private set
    private val undo = ArrayDeque<TextFieldValue>(); private val redo = ArrayDeque<TextFieldValue>()
    private var stamp = 0L
    val text get() = value.text

    fun edit(v: TextFieldValue, force: Boolean = false) {
        if (v.text != value.text) {
            val now = System.currentTimeMillis()
            if (force || now - stamp > 700 || undo.isEmpty()) { undo.addLast(value); if (undo.size > 200) undo.removeFirst() }
            stamp = now; redo.clear()
        }
        value = v
    }
    fun type(v: TextFieldValue) = edit(Editing.onEdit(value, v), v.text.length - value.text.length !in -1..1)
    fun set(s: String) = edit(TextFieldValue(s, TextRange(minOf(value.selection.start, s.length))), true)
    fun undo() { undo.removeLastOrNull()?.let { redo.addLast(value); value = it; stamp = 0 } }
    fun redo() { redo.removeLastOrNull()?.let { undo.addLast(value); value = it; stamp = 0 } }
    fun move(d: Int) { value = value.copy(selection = TextRange((value.selection.start + d).coerceIn(0, text.length))) }
}

@Composable
fun rememberApi(): Api { val c = LocalContext.current; return remember { ApiCache.get { c.assets.open("api.txt").bufferedReader().readText() } } }
private object ApiCache { private var a: Api? = null; fun get(f: () -> String) = a ?: Api(runCatching(f).getOrDefault("")).also { a = it } }

/**
 * @param marks line (0-based) to a message, drawn as an error line
 * @param notes line to a short note after the code: this is how a trace shows shapes
 * @param active the line a trace is standing on
 */
@Composable
fun CodeEditor(state: CodeState, modifier: Modifier = Modifier, marks: Map<Int, String> = emptyMap(), notes: Map<Int, String> = emptyMap(), active: Int = -1, onRun: () -> Unit = {}, onChange: (String) -> Unit = {}) {
    val k = ink
    var layout by remember { mutableStateOf<TextLayoutResult?>(null) }
    val tm = rememberTextMeasurer()
    val style = Type.code.copy(color = k.text, fontSize = Type.code.fontSize * 1.04)
    val count = state.text.count { it == '\n' } + 1
    val vertical = rememberScrollState()
    LaunchedEffect(active) {
        val l = layout ?: return@LaunchedEffect
        if (active in 0 until l.lineCount) { val y = l.getLineTop(active).toInt(); if (y < vertical.value + 60 || y > vertical.value + vertical.viewportSize - 120) vertical.animateScrollTo((y - vertical.viewportSize / 3).coerceAtLeast(0)) }
    }
    val cache = remember(k) { object { var s = ""; var a = codeInk("", k) } }
    Row(modifier.background(k.raised).verticalScroll(vertical).padding(vertical = 10.dp)) {
        Canvas(Modifier.width(36.dp).height(with(androidx.compose.ui.platform.LocalDensity.current) { (layout?.size?.height ?: 0).toDp() })) {
            val l = layout ?: return@Canvas
            for (i in 0 until minOf(count, l.lineCount)) {
                val on = i == active || i in marks
                label(tm, "${i + 1}", Offset(size.width - 9.dp.toPx(), (l.getLineTop(i) + l.getLineBottom(i)) / 2), if (i in marks) k.bad else if (on) k.text else k.muted.copy(alpha = .75f), Type.codeSmall, 1f, .5f)
            }
        }
        Box(Modifier.weight(1f).horizontalScroll(rememberScrollState())) {
            BasicTextField(
                state.value, { state.type(it); onChange(state.text) },
                Modifier.widthIn(min = 280.dp).padding(end = if (notes.isEmpty()) 60.dp else 220.dp).semantics { contentDescription = "Code editor" }
                    .onPreviewKeyEvent { e ->
                        if (e.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                        fun did(f: () -> Unit): Boolean { f(); onChange(state.text); return true }
                        when {
                            e.key == Key.Tab && e.isShiftPressed -> did { state.edit(Editing.dedent(state.value), true) }
                            e.key == Key.Tab -> did { state.edit(Editing.indent(state.value), true) }
                            e.isCtrlPressed && e.key == Key.Enter -> { onRun(); true }
                            e.isCtrlPressed && e.key == Key.Z && e.isShiftPressed || e.isCtrlPressed && e.key == Key.Y -> did { state.redo() }
                            e.isCtrlPressed && e.key == Key.Z -> did { state.undo() }
                            e.isCtrlPressed && e.key == Key.Slash -> did { state.edit(Editing.comment(state.value), true) }
                            else -> false
                        }
                    }
                    .drawBehind {
                        val l = layout ?: return@drawBehind
                        fun band(i: Int, c: androidx.compose.ui.graphics.Color) { if (i in 0 until l.lineCount) drawRect(c, Offset(-4.dp.toPx(), l.getLineTop(i)), Size(size.width + 2000f, l.getLineBottom(i) - l.getLineTop(i))) }
                        if (active >= 0) band(active, k.line)
                        marks.keys.forEach { band(it, k.bad.copy(alpha = .22f)) }
                        notes.forEach { (i, n) -> if (i < l.lineCount) label(tm, n, Offset(l.getLineRight(i) + 18.dp.toPx(), (l.getLineTop(i) + l.getLineBottom(i)) / 2), k.t, Type.codeSmall, 0f, .5f) }
                    },
                textStyle = style, cursorBrush = SolidColor(k.act),
                keyboardOptions = KeyboardOptions(KeyboardCapitalization.None, autoCorrectEnabled = false, keyboardType = KeyboardType.Ascii),
                visualTransformation = { t -> if (cache.s != t.text) { cache.s = t.text; cache.a = codeInk(t.text, k) }; TransformedText(cache.a, OffsetMapping.Identity) },
                onTextLayout = { layout = it },
            )
        }
    }
}

/** Keys a phone keyboard hides, or completions while a word is being typed. */
@Composable
fun SymbolBar(state: CodeState, modifier: Modifier = Modifier, onChange: (String) -> Unit = {}) {
    val k = ink; val api = rememberApi()
    val pre = Editing.prefix(state.value)
    val hits = remember(pre, state.text.length) { pre?.let { api.suggest(it.first, it.second, state.text) }.orEmpty() }
    fun act(f: () -> Unit) { f(); onChange(state.text) }
    Row(modifier.fillMaxWidth().background(k.ground).horizontalScroll(rememberScrollState()).padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        @Composable fun key(s: String, label: String = s, f: () -> Unit) = Box(Modifier.heightIn(min = 46.dp).widthIn(min = 38.dp).tap(label, onClick = { act(f) }).padding(horizontal = 9.dp), contentAlignment = Alignment.Center) { Say(s, Type.codeBold, k.text) }
        if (hits.isNotEmpty()) {
            hits.forEach { h -> key(h) { state.edit(Editing.complete(state.value, pre!!.second, h), true) } }
        } else {
            key("\u21e5", "Indent") { state.edit(Editing.indent(state.value), true) }
            key("\u21e4", "Remove indent") { state.edit(Editing.dedent(state.value), true) }
            key("()") { state.edit(Editing.pair(state.value, "(", ")"), true) }
            key("[]") { state.edit(Editing.pair(state.value, "[", "]"), true) }
            for (s in listOf(":", "=", ",", ".", "_", "-", "+", "*", "@", "/")) key(s) { state.edit(Editing.insert(state.value, s)) }
            key("''") { state.edit(Editing.pair(state.value, "'", "'"), true) }
            key("{}") { state.edit(Editing.pair(state.value, "{", "}"), true) }
            key("#", "Comment line") { state.edit(Editing.comment(state.value), true) }
            key("\u2190", "Cursor left") { state.move(-1) }
            key("\u2192", "Cursor right") { state.move(1) }
        }
        key("\u21b6", "Undo") { state.undo() }
        key("\u21b7", "Redo") { state.redo() }
    }
}
