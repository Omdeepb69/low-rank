package com.lowrank.app.ui.kit

import android.util.LruCache
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import ru.noties.jlatexmath.JLatexMathDrawable

/** TeX set natively by JLaTeXMath and cached. No web view, no network. */
class TexBox(val drawable: JLatexMathDrawable, val width: Int, val height: Int, val depth: Int)

object Tex {
    private val cache = LruCache<String, TexBox>(400)

    private fun hex(c: Color) = "#%06X".format(c.toArgb() and 0xFFFFFF)

    /** `\ax{T}` sets an axis letter in the ink that axis has everywhere else. */
    fun prepare(tex: String, ink: Ink): String =
        Regex("\\\\ax\\{([^}]*)\\}").replace(tex) { m ->
            val n = m.groupValues[1]
            val c = ink.axis(n) ?: ink.text
            "\\textcolor{${hex(c)}}{$n}"
        }.replace("\\operatorname", "\\mathrm")

    fun get(tex: String, px: Float, color: Color, ink: Ink): TexBox? {
        val key = "$tex|$px|${color.toArgb()}|${ink.dark}"
        cache.get(key)?.let { return it }
        return runCatching {
            val d = JLatexMathDrawable.builder(prepare(tex, ink)).textSize(px).color(color.toArgb()).padding(0).align(JLatexMathDrawable.ALIGN_LEFT).build()
            val icon = d.icon()
            TexBox(d, d.intrinsicWidth, d.intrinsicHeight, icon.iconDepth)
        }.getOrNull()?.also { cache.put(key, it) }
    }
}

@Composable
fun TexImage(box: TexBox, modifier: Modifier = Modifier, scale: Float = 1f, label: String = "") {
    val d = LocalDensity.current
    Canvas(modifier.size(with(d) { (box.width * scale).toDp() }, with(d) { (box.height * scale).toDp() }).semantics { contentDescription = label }) {
        drawIntoCanvas {
            val n = it.nativeCanvas
            n.save(); n.scale(scale, scale)
            box.drawable.setBounds(0, 0, box.width, box.height); box.drawable.draw(n)
            n.restore()
        }
    }
}

@Composable
fun Tex(tex: String, modifier: Modifier = Modifier, size: TextUnit = 17.sp, color: Color = ink.text, copy: Boolean = false) {
    val k = ink
    val px = with(LocalDensity.current) { size.toPx() }
    val box = remember(tex, px, color, k) { Tex.get(tex, px, color, k) }
    if (box == null) Say(tex, Type.code, color, modifier) else if (copy) TexText(box, tex, 1f, modifier) else TexImage(box, modifier, label = tex)
}

/** A formula as a line of text of its own, so that a selection can include it. */
@Composable
private fun TexText(box: TexBox, tex: String, scale: Float, modifier: Modifier = Modifier) {
    val style = TextStyle(fontSize = 2.sp); val em = with(LocalDensity.current) { style.fontSize.toPx() }   // so small that the line is as high as the formula
    val slot = InlineTextContent(Placeholder((box.width * scale / em).em, (box.height * scale / em).em, PlaceholderVerticalAlign.AboveBaseline)) { TexImage(box, scale = scale, label = tex) }
    BasicText(remember(tex) { buildAnnotatedString { appendInlineContent("tex", Formulas.sign(tex, display = true)) } }, modifier.semantics { contentDescription = tex }, style, softWrap = false, inlineContent = mapOf("tex" to slot))
}

/** A display formula: shrinks a little to fit, then scrolls instead of becoming unreadable. */
@Composable
fun TexBlock(tex: String, modifier: Modifier = Modifier) {
    val k = ink
    val px = with(LocalDensity.current) { 20.sp.toPx() }
    val box = remember(tex, px, k) { Tex.get("\\displaystyle " + tex, px, k.text, k) }
    BoxWithConstraints(modifier.fillMaxWidth().padding(vertical = 10.dp)) {
        if (box == null) { Say(tex, Type.code, k.text); return@BoxWithConstraints }
        val room = with(LocalDensity.current) { maxWidth.toPx() }
        val fit = (room / box.width).coerceIn(.72f, 1f)
        if (box.width * fit <= room + 1) TexText(box, tex, fit, Modifier.align(Alignment.CenterStart))
        else Box(Modifier.horizontalScroll(rememberScrollState())) { TexText(box, tex, fit) }
    }
}
