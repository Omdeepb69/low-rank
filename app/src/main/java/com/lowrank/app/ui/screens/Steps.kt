package com.lowrank.app.ui.screens

import androidx.compose.runtime.*
import com.lowrank.app.data.Block
import com.lowrank.app.data.ShapeRow
import com.lowrank.app.mind.Learner.Facet
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs

/**
 * Everything the learner typed, tapped and tried in one step of a session.
 *
 * It lives outside the list on the screen, so neither scrolling nor leaving the app loses half an answer. Every kind of
 * question can also be given up with [reveal]: nobody gets stuck.
 */
@Stable
class Step(val b: Block, val rows: List<ShapeRow> = emptyList()) {
    /** A finished step. A null score means it says nothing about the learner. */
    class Result(val answer: String, val score: Double, val facet: Facet, val tag: String = "", val weight: Double = .35)

    val text = mutableStateListOf<String>().apply { repeat(when (b.k) { "number", "reflect" -> 1; "fill" -> b.blanks.size; "shapes" -> rows.size; else -> 0 }) { add("") } }
    /** Options tried, lines placed or lines suspected, in order. */
    val picks = mutableStateListOf<Int>()
    /** For each field: 0 not checked, 1 right, 2 wrong, 3 shown, 4 right at the second try. */
    val marks = mutableStateListOf<Int>().apply { repeat(text.size) { add(0) } }
    var tries by mutableIntStateOf(0); private set
    var over by mutableStateOf(false); private set
    var shown by mutableStateOf(false); private set
    /** The model answer of a reflection is visible. */
    var open by mutableStateOf(false); private set
    var grade by mutableStateOf(""); private set
    var note by mutableStateOf(""); private set
    var wrongAt by mutableIntStateOf(-1); private set

    val lines = b.lines + b.extra
    private val tapped get() = b.k == "predict" || b.k == "bug"

    // ---- answering

    fun type(i: Int, t: String) { if (!over && !open && marks[i] !in CLOSED) { text[i] = t; if (marks[i] == 1) marks[i] = 0; note = "" } }

    /** An option, a suspicious line, or a line of a program to place or to take back. */
    fun tap(i: Int): Result? {
        if (over) return null
        wrongAt = -1; note = ""
        when (b.k) {
            "parsons" -> if (!picks.remove(i)) picks.add(i)
            "predict" -> if (i !in picks) { picks.add(i); if (b.opts[i].ok) return end(picks.joinToString(","), when (picks.size) { 1 -> 1.0; 2 -> .35; else -> 0.0 }, if (picks.size > 1) b.opts[picks.first()].tag else "") }
            "bug" -> if (i !in picks) { picks.add(i); if (i == b.line) return end("ok", when (picks.size) { 1 -> 1.0; 2 -> .5; else -> .1 }) }
        }
        return null
    }

    fun check(): Result? {
        if (over) return null
        when (b.k) {
            "number" -> {
                val v = values(text[0]).ifEmpty { note = if (text[0].isBlank()) "Type a number first." else "That is not a number. Write it like 0.25, 1/4 or 3e-4."; return null }
                tries++
                val ok = v.any { abs(it - b.answer) <= maxOf(b.tol, abs(b.answer) * 1e-6) }
                if (ok) return end(text[0], if (tries == 1) 1.0 else .5)
                if (tries >= 3) return give(text[0], 0.0)
                note = if (v[0] > b.answer) "Too large. Try again." else "Too small. Try again."
            }
            "fill" -> {
                if (text.all { it.isBlank() } && b.blanks.none { a -> a.any { it.isEmpty() } }) { note = "Type into the blanks first."; return null }
                tries++
                text.indices.forEach { marks[it] = if (fits(it)) 1 else 2 }
                val right = marks.count { it == 1 }
                val score = right.toDouble() / text.size * if (tries == 1) 1.0 else .6
                if (right == text.size) return end(text.joinToString(SEP), score)
                if (tries >= 3) return give(text.joinToString(SEP), score)
                note = "$right of ${text.size} right. Try again."
            }
            "shapes" -> {
                val now = text.indices.filter { marks[it] !in CLOSED && text[it].isNotBlank() }
                if (now.isEmpty()) { note = "Type a shape first, for example 2, 3."; return null }
                tries++
                now.forEach { i ->
                    val got = Regex("\\d+").findAll(text[i]).map { it.value.toIntOrNull() ?: -1 }.toList()
                    marks[i] = if (got == rows[i].dims) (if (marks[i] == 2) 4 else 1) else if (marks[i] == 2) 3 else 2
                    if (marks[i] == 3) text[i] = rows[i].dims.joinToString(", ")
                }
                if (marks.all { it in CLOSED }) return end("ok", shapeScore())
                note = if (marks.any { it == 2 }) "Not yet. Which axis was summed, moved or merged?" else "Right so far. ${marks.count { it !in CLOSED }} to go."
            }
            "parsons" -> {
                if (picks.isEmpty()) { note = "Tap the lines first, in the order they should run."; return null }
                tries++
                val t = picks.map { lines[it] }
                val at = t.indices.firstOrNull { it >= b.lines.size || t[it] != b.lines[it] } ?: if (t.size < b.lines.size) t.size else -1
                if (at < 0) return end("ok", when (tries) { 1 -> 1.0; 2 -> .6; else -> .3 })
                if (tries >= 4) return reveal()
                wrongAt = at; note = if (at < t.size) "Correct up to the marked line. Tap it to take it back." else "Correct so far. Something is still missing."
            }
            "reflect" -> open = true
        }
        return null
    }

    /** "I do not know": shows the answer and moves on. */
    fun reveal(): Result? {
        if (over) return null
        return when (b.k) {
            "predict" -> { val first = picks.firstOrNull(); picks.add(b.opts.indexOfFirst { it.ok }); shown = true; end(picks.joinToString(","), 0.0, first?.let { b.opts[it].tag } ?: "concept") }
            "bug" -> { picks.add(b.line); shown = true; end("ok", 0.0) }
            "number" -> { text[0] = plain(b.answer); give(text[0], 0.0) }
            "fill" -> { val n = text.indices.count { text[it].isNotBlank() && fits(it) }; text.indices.forEach { if (!fits(it)) { text[it] = b.blanks[it].first(); marks[it] = 3 } else marks[it] = 1 }; give(text.joinToString(SEP), .6 * n / text.size) }
            "shapes" -> { text.indices.forEach { if (marks[it] !in CLOSED) { marks[it] = 3; text[it] = rows[it].dims.joinToString(", ") } }; give("ok", shapeScore()) }
            "parsons" -> { picks.clear(); picks.addAll(b.lines.indices); give("shown", 0.0) }
            else -> { open = true; null }
        }
    }

    /** The learner compares a reflection with the model answer. */
    fun judge(word: String, score: Double): Result { grade = word; return end("$word|${text[0]}", score) }

    fun fits(i: Int) = b.blanks[i].any { norm(it) == norm(text[i]) }

    private fun shapeScore() = marks.sumOf { (when (it) { 1 -> 1.0; 4 -> .5; else -> 0.0 }) } / rows.size
    private fun give(answer: String, score: Double): Result { shown = true; return end(answer, score) }
    private fun end(answer: String, score: Double, tag: String = ""): Result {
        over = true; note = ""
        return when (b.k) {
            "predict" -> Result(answer, score, Facet.Explain, tag)
            "number" -> Result(answer, score, Facet.Derive, if (score < .5) "math" else "")
            "shapes" -> Result(answer, score, Facet.Derive, if (score < .7) "shape" else "")
            "bug" -> Result(answer, score, Facet.Fix, if (score < .5) b.tag else "")
            "reflect" -> Result(answer, score, Facet.Explain, if (score < .5) "concept" else "", .3)
            else -> Result(answer, score, Facet.Build, if (score < .5) "logic" else "", .3)
        }
    }

    // ---- keeping

    /** Brings back a finished step from its stored answer. */
    fun restore(a: String) {
        over = true
        when (b.k) {
            "predict" -> picks.addAll(a.split(',').mapNotNull { it.toIntOrNull() }.filter { it in b.opts.indices }.distinct())
            "number" -> text[0] = a
            "fill" -> { a.split(SEP).forEachIndexed { i, x -> if (i < text.size) text[i] = x }; text.indices.forEach { marks[it] = if (fits(it)) 1 else 2 } }
            "shapes" -> rows.forEachIndexed { i, r -> text[i] = r.dims.joinToString(", "); marks[i] = 1 }
            "parsons" -> picks.addAll(b.lines.indices)
            "bug" -> picks.add(b.line)
            "reflect" -> { grade = a.substringBefore('|'); text[0] = a.substringAfter('|'); open = true }
        }
    }

    val touched get() = !over && (picks.isNotEmpty() || tries > 0 || open || text.any { it.isNotEmpty() })
    fun draft(): JSONObject = JSONObject().put("t", JSONArray(text.toList())).put("p", JSONArray(picks.toList())).put("m", JSONArray(marks.toList())).put("n", tries).put("o", open)
    fun resume(d: JSONObject) {
        d.optJSONArray("t")?.let { a -> text.indices.forEach { if (it < a.length()) text[it] = a.optString(it) } }
        d.optJSONArray("m")?.let { a -> marks.indices.forEach { if (it < a.length()) marks[it] = a.optInt(it) } }
        val most = when (b.k) { "predict" -> b.opts.size; "bug" -> b.src.lines().size; else -> lines.size }
        d.optJSONArray("p")?.let { a -> for (i in 0 until a.length()) a.optInt(i, -1).let { if (it in 0 until most && it !in picks) picks.add(it) } }
        tries = d.optInt("n"); open = d.optBoolean("o")
    }

    companion object {
        /** Steps that ask something. All others only need "Continue". */
        val ASKS = setOf("predict", "number", "fill", "parsons", "shapes", "bug", "reflect")
        private val CLOSED = setOf(1, 3, 4)
        private const val SEP = "\u0001"
        private fun norm(x: String) = x.replace(Regex("\\s+"), "").replace('"', '\'').replace('\u201c', '\'').replace('\u201d', '\'').replace('\u2018', '\'').replace('\u2019', '\'')
        fun plain(d: Double): String = if (d == Math.rint(d) && abs(d) < 1e15) "%.0f".format(d) else "%.6g".format(d).let { if ('e' in it) it else it.trimEnd('0').trimEnd('.') }

        /** What a typed number may mean: "1,5" is 1.5 in half of the world, and "15,050" is fifteen thousand in the other. */
        fun values(s: String): List<Double> {
            val t = s.trim().replace(Regex("[\\s_]"), "").replace('\u2212', '-').replace('\u2013', '-').removeSuffix("%")
            fun one(x: String): Double? = if ('/' in x) { val p = x.split('/'); if (p.size == 2) p[0].toDoubleOrNull()?.let { a -> p[1].toDoubleOrNull()?.let { a / it } } else null } else x.toDoubleOrNull()
            return listOfNotNull(one(t.replace(',', '.')), one(t.replace(",", ""))).filter { it.isFinite() }.distinct()
        }
    }
}
