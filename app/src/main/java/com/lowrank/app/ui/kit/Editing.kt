package com.lowrank.app.ui.kit

import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue

/** Pure text operations of the code editor, so they can be tested without a screen. */
object Editing {
    const val TAB = "    "

    private fun lineStart(s: String, i: Int) = s.lastIndexOf('\n', i - 1) + 1
    private fun lineEnd(s: String, i: Int) = s.indexOf('\n', i).let { if (it < 0) s.length else it }

    /** Called for every keyboard edit: continues indentation after Enter and removes whole indents. */
    fun onEdit(old: TextFieldValue, new: TextFieldValue): TextFieldValue {
        val o = old.text; val n = new.text; val at = new.selection.start
        if (new.selection.collapsed && old.selection.collapsed && n.length == o.length + 1 && at > 0 && n[at - 1] == '\n' && n.removeRange(at - 1, at) == o) {
            val start = lineStart(n, at - 1)
            val line = n.substring(start, at - 1)
            var pad = line.takeWhile { it == ' ' }
            val code = line.substringBefore('#').trimEnd()
            if (code.endsWith(":")) pad += TAB
            else if (Regex("^\\s*(return|raise|break|continue|pass)\\b").containsMatchIn(code)) pad = pad.dropLast(TAB.length)
            if (pad.isEmpty()) return new
            return TextFieldValue(n.substring(0, at) + pad + n.substring(at), TextRange(at + pad.length))
        }
        if (new.selection.collapsed && old.selection.collapsed && n.length == o.length - 1 && old.selection.start == at + 1 && o[at] == ' ') {
            val start = lineStart(n, at)
            val before = n.substring(start, at)
            if (before.isNotEmpty() && before.isBlank()) {
                val drop = before.length % TAB.length
                if (drop > 0) return TextFieldValue(n.removeRange(at - drop, at), TextRange(at - drop))
            }
        }
        return new
    }

    fun insert(v: TextFieldValue, s: String, back: Int = 0): TextFieldValue {
        val a = v.selection.min; val z = v.selection.max
        return TextFieldValue(v.text.substring(0, a) + s + v.text.substring(z), TextRange(a + s.length - back))
    }

    /** Wraps a selection, or inserts the pair and puts the cursor inside. */
    fun pair(v: TextFieldValue, open: String, close: String): TextFieldValue {
        val a = v.selection.min; val z = v.selection.max
        val t = v.text.substring(0, a) + open + v.text.substring(a, z) + close + v.text.substring(z)
        return TextFieldValue(t, if (a == z) TextRange(a + open.length) else TextRange(a + open.length, z + open.length))
    }

    private fun lines(v: TextFieldValue, f: (String) -> String): TextFieldValue {
        val a = lineStart(v.text, v.selection.min); val z = lineEnd(v.text, v.selection.max)
        val old = v.text.substring(a, z); val new = old.lines().joinToString("\n", transform = f)
        val first = f(old.lines().first()).length - old.lines().first().length
        val sel = if (v.selection.collapsed) TextRange((v.selection.start + first).coerceAtLeast(a)) else TextRange(a, a + new.length)
        return TextFieldValue(v.text.replaceRange(a, z, new), sel)
    }

    fun indent(v: TextFieldValue) = if (v.selection.collapsed) {
        val col = v.selection.start - lineStart(v.text, v.selection.start); insert(v, " ".repeat(TAB.length - col % TAB.length))
    } else lines(v) { if (it.isBlank()) it else TAB + it }
    fun dedent(v: TextFieldValue) = lines(v) { it.drop(minOf(TAB.length, it.takeWhile { c -> c == ' ' }.length)) }

    fun comment(v: TextFieldValue): TextFieldValue {
        val a = lineStart(v.text, v.selection.min); val z = lineEnd(v.text, v.selection.max)
        val on = v.text.substring(a, z).lines().filter { it.isNotBlank() }.all { it.trimStart().startsWith("#") }
        return lines(v) { l ->
            val pad = l.takeWhile { it == ' ' }; val rest = l.drop(pad.length)
            when { l.isBlank() -> l; on -> pad + rest.removePrefix("#").removePrefix(" "); else -> "$pad# $rest" }
        }
    }

    /** The word (and the owner before a dot) that the cursor is completing. */
    fun prefix(v: TextFieldValue): Pair<String, String>? {
        if (!v.selection.collapsed) return null
        val i = v.selection.start
        if (i < v.text.length && (v.text[i].isLetterOrDigit() || v.text[i] == '_')) return null
        val m = Regex("([A-Za-z_][\\w.]*\\.)?([A-Za-z_]\\w*)?$").find(v.text.substring(lineStart(v.text, i), i)) ?: return null
        val owner = m.groupValues[1].removeSuffix("."); val word = m.groupValues[2]
        return if (owner.isEmpty() && word.length < 2) null else owner to word
    }

    fun complete(v: TextFieldValue, word: String, full: String): TextFieldValue {
        val i = v.selection.start
        return TextFieldValue(v.text.substring(0, i - word.length) + full + v.text.substring(i), TextRange(i - word.length + full.length))
    }
}

/** Names that exist in the libraries on this device, plus the ones in the file being edited. */
class Api(text: String) {
    private val table = text.lines().filter { ':' in it }.associate { it.substringBefore(':') to it.substringAfter(": ").split(' ') }
    private val py = ("abs all any append assert bool break class continue def dict elif else enumerate extend float for from if import in int isinstance items join keys lambda " +
        "len list map max min None not open pass pow print range return reversed round self set sorted split str sum super super().__init__() True False tuple values while with yield zip").split(' ')

    fun suggest(owner: String, word: String, source: String): List<String> {
        val own = Regex("[A-Za-z_]\\w{2,}").findAll(source).map { it.value }.filter { it != word }.toSet()
        val pool: Collection<String> = when {
            owner.isEmpty() -> own + py + table.keys.filter { it != "x" }
            owner == "self" -> Regex("self\\.([A-Za-z_]\\w*)").findAll(source).map { it.groupValues[1] }.filter { it != word }.toSet()
            owner == "torch.nn.functional" || owner == "nn.functional" -> table["F"].orEmpty()
            owner.substringAfterLast('.') in table && owner.substringAfterLast('.') != "x" -> table[owner.substringAfterLast('.')]!!
            else -> table["x"].orEmpty()
        }
        val hits = pool.filter { it.startsWith(word, ignoreCase = true) && it != word }
        return hits.sortedWith(compareBy({ !it.startsWith(word) }, { it !in own }, { it.endsWith("_") }, { it.length }, { it })).take(12)
    }
}
