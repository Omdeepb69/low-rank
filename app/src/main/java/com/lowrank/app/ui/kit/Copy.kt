package com.lowrank.app.ui.kit

import android.content.ClipData
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.text.selection.DisableSelection
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.ClipEntry
import androidx.compose.ui.platform.Clipboard
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Text inside can be selected with a long press and copied. */
@Composable
fun Copyable(modifier: Modifier = Modifier, content: @Composable () -> Unit) = SelectionContainer(modifier, content)

/**
 * For everything that is tapped: buttons, links, open answers. A finger that rests a moment too long must still press
 * them and not select a word. Also for marks that are not part of a text, such as bullets and line numbers.
 */
@Composable
fun Plain(on: Boolean = true, content: @Composable () -> Unit) = if (on) DisableSelection(content) else content()

/**
 * A formula is a picture that stands for one character of the text around it, so a selection takes all of it or nothing.
 * The clipboard gets its TeX in place of that character.
 */
object Formulas {
    private const val FIRST = 0xE000; private const val LAST = 0xF8FF   // private use: never part of a real text
    private val index = HashMap<String, Char>(); private val texts = ArrayList<String>()

    /** What a person wants to paste: `3 - 1` as it is, anything with TeX commands between dollar signs. */
    fun paste(tex: String, display: Boolean = false): String {
        val t = Regex("\\\\ax\\{([^}]*)\\}").replace(tex, "$1").trim()
        return if (t.none { it in "\\^_{}" }) t else if (display) "$$$t$$" else "$$t$"
    }

    @Synchronized fun sign(tex: String, display: Boolean = false): String {
        val t = paste(tex, display)
        index[t]?.let { return it.toString() }
        if (FIRST + texts.size > LAST) return t
        return (FIRST + texts.size).toChar().also { index[t] = it; texts.add(t) }.toString()
    }

    @Synchronized fun restore(s: CharSequence): String =
        if (s.none { it.code in FIRST..LAST }) s.toString()
        else buildString { s.forEach { c -> append(texts.getOrNull(c.code - FIRST) ?: c) } }
}

/** Everything copied in the app arrives as plain text, with formulas written out. */
class PlainClipboard(private val base: Clipboard) : Clipboard by base {
    override suspend fun setClipEntry(clipEntry: ClipEntry?) {
        val text = clipEntry?.clipData?.takeIf { it.itemCount == 1 }?.getItemAt(0)?.text
        base.setClipEntry(if (text == null) clipEntry else ClipEntry(ClipData.newPlainText("text", Formulas.restore(text))))
    }
}

/** Copies a whole program or its output with one tap. The tick confirms it, because older Android versions say nothing. */
@Composable
fun CopyMark(text: String, label: String, modifier: Modifier = Modifier) {
    val k = ink; val clipboard = LocalClipboard.current; val scope = rememberCoroutineScope(); var done by remember { mutableIntStateOf(0) }
    LaunchedEffect(done) { if (done > 0) { delay(1600); done = 0 } }
    Box(modifier.size(44.dp).tap(label) { scope.launch { clipboard.setClipEntry(ClipEntry(ClipData.newPlainText("text", text))); done++ } }.semantics { contentDescription = label; if (done > 0) stateDescription = "copied" }, contentAlignment = Alignment.Center) {
        Canvas(Modifier.size(18.dp)) {
            val u = size.width / 18; val line = Stroke(1.6.dp.toPx())
            if (done > 0) { drawLine(k.good, Offset(3 * u, 10 * u), Offset(7 * u, 14 * u), 2.dp.toPx()); drawLine(k.good, Offset(7 * u, 14 * u), Offset(15.5f * u, 4 * u), 2.dp.toPx()) }
            else {
                drawRoundRect(k.muted, Offset(6 * u, 6 * u), Size(10.5f * u, 10.5f * u), CornerRadius(1.5f * u), line)
                drawLine(k.muted, Offset(1.5f * u, 12 * u), Offset(1.5f * u, 1.5f * u), line.width); drawLine(k.muted, Offset(1.5f * u, 1.5f * u), Offset(12 * u, 1.5f * u), line.width)
            }
        }
    }
}
