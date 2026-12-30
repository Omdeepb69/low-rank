package com.lowrank.app

import com.lowrank.app.ui.kit.*
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import kotlinx.serialization.json.*
import ru.noties.jlatexmath.JLatexMathDrawable
import java.io.File

/** Every formula in the curriculum must typeset. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class TexTest {
    private fun strings(e: JsonElement, key: String = ""): List<Pair<String, String>> = when (e) { is JsonObject -> e.flatMap { strings(it.value, it.key) }; is JsonArray -> e.flatMap { strings(it, key) }; is JsonPrimitive -> if (e.isString) listOf(key to e.content) else emptyList() }
    @Test fun allFormulasTypeset() {
        val code = setOf("src", "tests", "solution", "starter", "code", "wrong", "example", "use", "out"); val all = LinkedHashMap<String, String>()
        File(ROOT, "app/src/main/assets/content").walk().filter { it.extension == "json" }.forEach { f -> strings(Json.parseToJsonElement(f.readText())).forEach { (k, s) -> if (k == "tex") all.putIfAbsent(s, f.name) else if (k !in code) {
            val plain = s.replace(Regex("(?s)```.*?```"), "").replace(Regex("`[^`]*`"), ""); Regex("(?s)\\$\\$(.+?)\\$\\$|\\$([^$\\n]+)\\$").findAll(plain).forEach { all.putIfAbsent(it.groupValues[1].ifEmpty { it.groupValues[2] }, f.name) } } } }
        val bad = all.mapNotNull { (t, f) -> runCatching { JLatexMathDrawable.builder(Tex.prepare(t, DarkInk)).textSize(40f).color(-1).build().intrinsicWidth }.fold({ if (it > 0) null else "$f: $t: empty" }, { "$f: $t: $it ${it.cause ?: ""}" }) }
        println("formulas: ${all.size}, failing: ${bad.size}"); assertTrue(bad.take(25).joinToString("\n"), bad.isEmpty())
    }
}
