package com.lowrank.app.ui.kit

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp

private val KEYWORDS = setOf("False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del", "elif", "else",
    "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield")
private val AXES = setOf("B", "T", "C", "H", "V")
private val TOKEN = Regex("(#[^\\n]*)|(\"\"\".*?(?:\"\"\"|$)|'''.*?(?:'''|$)|[rfbRFB]{0,2}\"(?:\\\\.|[^\"\\\\\\n])*\"?|[rfbRFB]{0,2}'(?:\\\\.|[^'\\\\\\n])*'?)|(@\\w[\\w.]*(?=\\s*(?:\\n|\\()))|(\\b\\d[\\w.]*)|([A-Za-z_]\\w*)", RegexOption.DOT_MATCHES_ALL)
private val AXIS_IN_NOTE = Regex("(?<![A-Za-z_])(B|N|T|S|C|D|H|V|h|w)(?![A-Za-z_'])")
private val TUPLE = Regex("\\([^()]*\\)")

/** Python highlighting that spends its colour on tensor axes and stays quiet elsewhere. */
fun codeInk(src: String, ink: Ink, inlineCode: Boolean = false): AnnotatedString = buildAnnotatedString {
    append(src)
    fun axes(s: String, from: Int) = TUPLE.findAll(s).forEach { t ->
        if (t.value.contains(',')) AXIS_IN_NOTE.findAll(t.value).forEach { a -> ink.axis(a.value)?.let { addStyle(SpanStyle(color = it, fontWeight = FontWeight.Bold), from + t.range.first + a.range.first, from + t.range.first + a.range.last + 1) } }
    }
    for (m in TOKEN.findAll(src)) {
        val a = m.range.first; val z = m.range.last + 1
        when {
            m.groups[1] != null -> { addStyle(SpanStyle(color = ink.muted, fontFamily = MonoNote), a, z); axes(m.value, a) }
            m.groups[2] != null -> addStyle(SpanStyle(color = ink.good), a, z)
            m.groups[3] != null -> addStyle(SpanStyle(color = ink.muted), a, z)
            m.groups[4] != null -> addStyle(SpanStyle(color = ink.act), a, z)
            m.value in KEYWORDS -> addStyle(SpanStyle(fontWeight = FontWeight.Bold), a, z)
            m.value in AXES -> addStyle(SpanStyle(color = ink.axis(m.value)!!, fontWeight = FontWeight.Bold), a, z)
        }
    }
    if (inlineCode) axes(src, 0)
}

@Composable
fun CodeView(src: String, modifier: Modifier = Modifier, label: String = "Copy code", numbers: Boolean = false, mark: Int = -1, markColor: Color = ink.bad) {
    val k = ink
    val text = remember(src, k) { codeInk(src, k) }
    Row(modifier.fillMaxWidth().background(k.raised)) {
        if (numbers) Plain { BasicText(
            buildAnnotatedString { src.lines().indices.forEach { if (it > 0) append("\n"); if (it == mark) withStyle(SpanStyle(color = markColor, fontWeight = FontWeight.Bold)) { append("${it + 1}") } else append("${it + 1}") } },
            Modifier.padding(vertical = 12.dp).width(34.dp).padding(end = 8.dp), Type.code.copy(color = k.muted, textAlign = androidx.compose.ui.text.style.TextAlign.End)) }
        Box(Modifier.weight(1f).horizontalScroll(rememberScrollState()).padding(start = if (numbers) 4.dp else 14.dp, top = 12.dp, end = 8.dp, bottom = 12.dp)) {
            BasicText(text, style = Type.code.copy(color = k.text), softWrap = false)
        }
        CopyMark(src, label)
    }
}
