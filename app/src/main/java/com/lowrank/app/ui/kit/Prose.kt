package com.lowrank.app.ui.kit

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.InlineTextContent
import androidx.compose.foundation.text.appendInlineContent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.Placeholder
import androidx.compose.ui.text.PlaceholderVerticalAlign
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em

@Composable
fun Say(text: String, style: TextStyle = Type.body, color: Color = ink.text, modifier: Modifier = Modifier, maxLines: Int = Int.MAX_VALUE) =
    BasicText(text, modifier, style.copy(color = color), maxLines = maxLines, overflow = TextOverflow.Ellipsis)

private sealed interface Para {
    data class Text(val s: String, val bullet: Boolean) : Para
    data class Math(val tex: String) : Para
    data class Code(val src: String) : Para
}

private fun paragraphs(md: String): List<Para> {
    val out = ArrayList<Para>()
    Regex("```\\w*\\n(.*?)```|\\$\\$(.+?)\\$\\$", RegexOption.DOT_MATCHES_ALL).let { re ->
        var at = 0
        fun text(s: String) {
            for (p in s.split(Regex("\\n\\s*\\n"))) {
                val buf = StringBuilder(); var bullet = false
                fun flush() { if (buf.isNotBlank()) out.add(Para.Text(buf.toString().trim(), bullet)); buf.setLength(0) }
                for (l in p.lines()) {
                    if (l.trimStart().startsWith("- ")) { flush(); bullet = true; buf.append(l.trimStart().substring(2)) }
                    else { if (buf.isNotEmpty()) buf.append(' '); buf.append(l.trim()) }
                }
                flush()
            }
        }
        for (m in re.findAll(md)) {
            text(md.substring(at, m.range.first))
            if (m.groupValues[2].isNotEmpty()) out.add(Para.Math(m.groupValues[2].trim())) else out.add(Para.Code(m.groupValues[1].trimEnd()))
            at = m.range.last + 1
        }
        text(md.substring(at))
    }
    return out
}

private val SPAN = Regex("(?<!\\\\)\\$(.+?)(?<!\\\\)\\$|`([^`]+)`|\\*\\*(.+?)\\*\\*|\\*([^*\\s][^*]*?)\\*")

/** Inline markup to text, with formulas set as real TeX on the baseline. */
fun inline(s: String, style: TextStyle, color: Color, ink: Ink, d: Density, slots: MutableMap<String, InlineTextContent>): AnnotatedString = buildAnnotatedString {
    fun walk(t: String) {
        var at = 0
        for (m in SPAN.findAll(t)) {
            append(t.substring(at, m.range.first).replace("\\$", "$"))
            val (tex, code, bold, em) = m.destructured
            when {
                tex.isNotEmpty() -> {
                    val px = with(d) { style.fontSize.toPx() } * 1.06f
                    val box = Tex.get(tex, px, color, ink)
                    if (box == null) append(tex) else {
                        val id = "m${slots.size}"
                        val em = with(d) { style.fontSize.toPx() }
                        slots[id] = InlineTextContent(Placeholder((box.width / em).em, ((box.height - box.depth) / em).em, PlaceholderVerticalAlign.AboveBaseline)) {
                            TexImage(box, Modifier, label = tex)
                        }
                        appendInlineContent(id, Formulas.sign(tex))
                    }
                }
                code.isNotEmpty() -> withStyle(SpanStyle(fontFamily = Mono, fontSize = .92.em, background = ink.raised)) { append(codeInk(code, ink, inlineCode = true)) }
                bold.isNotEmpty() -> withStyle(SpanStyle(fontWeight = FontWeight.Bold)) { walk(bold) }
                else -> withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { walk(em) }
            }
            at = m.range.last + 1
        }
        append(t.substring(at).replace("\\$", "$"))
    }
    walk(s)
}

@Composable
fun RichLine(s: String, style: TextStyle = Type.body, color: Color = ink.text, modifier: Modifier = Modifier, maxLines: Int = Int.MAX_VALUE) {
    val k = ink; val d = LocalDensity.current
    val (text, slots) = remember(s, style, color, k, d) { val m = LinkedHashMap<String, InlineTextContent>(); inline(s, style, color, k, d, m) to m }
    // A screen reader gets the TeX, not the character that stands for the formula.
    val m = if (slots.isEmpty()) modifier else modifier.semantics { contentDescription = Formulas.restore(text) }
    BasicText(text, m, style.copy(color = color), inlineContent = slots, maxLines = maxLines, overflow = TextOverflow.Ellipsis)
}

@Composable
fun Prose(md: String, modifier: Modifier = Modifier, style: TextStyle = Type.body, color: Color = ink.text) {
    val paras = remember(md) { paragraphs(md) }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
        paras.forEach { p ->
            when (p) {
                is Para.Math -> TexBlock(p.tex)
                is Para.Code -> CodeView(p.src)
                is Para.Text -> if (!p.bullet) RichLine(p.s, style, color) else Row {
                    Plain { Say("\u2022", style, ink.muted, Modifier.width(18.dp).offset(x = 2.dp)) }
                    RichLine(p.s, style, color)
                }
            }
        }
    }
}
