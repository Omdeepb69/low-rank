@file:OptIn(ExperimentalTextApi::class)
package com.lowrank.app.ui.kit

import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.text.ExperimentalTextApi
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontVariation
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.LineHeightStyle
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.lowrank.app.R

/**
 * Colour carries data here, never decoration.
 *  - The heat ramp is Fabio Crameri's "batlow", a perceptually even map that survives colour blindness.
 *    Dark ground is its low end, so an unlearned cell is simply cold.
 *  - Each tensor axis owns one ink everywhere: formulas, code, diagrams and shapes.
 */
@Immutable
class Ink(
    val dark: Boolean, val ground: Color, val raised: Color, val line: Color, val text: Color, val muted: Color,
    val act: Color, val onAct: Color, val good: Color, val bad: Color,
    val b: Color, val t: Color, val c: Color, val h: Color, val v: Color, val s: Color, private val ramp: List<Color>,
) {
    fun heat(x: Float): Color {
        val p = (if (x.isNaN()) 0f else x.coerceIn(0f, 1f)) * (ramp.size - 1)
        val i = p.toInt().coerceAtMost(ramp.size - 2)
        return lerp(ramp[i], ramp[i + 1], p - i)
    }
    /** Negative values lean to the batch blue, positive ones to the time amber, zero is the ground. */
    fun signed(x: Float): Color = when {
        x.isNaN() -> bad
        x >= 0 -> lerp(raised, t, x.coerceAtMost(1f))
        else -> lerp(raised, b, (-x).coerceAtMost(1f))
    }
    fun axis(name: String): Color? = when (name) {
        "B", "N" -> b; "T", "S" -> t; "C", "D" -> c; "H" -> h; "V" -> v; "h", "w", "hw" -> s; else -> null
    }
    val series get() = listOf(t, b, c, h, v, s, text)
    /** Dark or light text, whichever has the higher WCAG contrast on this cell. */
    fun on(bg: Color): Color { val l = bg.luminance() + .05f; return if (l * l > .0539f) Color(0xFF0B1630) else Color(0xFFF7EDF5) }
}

private val batlow = listOf(0xFF011959, 0xFF103F60, 0xFF1C5A62, 0xFF3C6D56, 0xFF687B3E, 0xFF9D892B, 0xFFD29343, 0xFFF8A17B, 0xFFFDB7BC, 0xFFFACCFA).map { Color(it) }

val DarkInk = Ink(
    true, Color(0xFF0B1630), Color(0xFF14213F), Color(0xFF2B3A5C), Color(0xFFEDE7EE), Color(0xFF9AA6BF),
    Color(0xFFFDB7BC), Color(0xFF0B1630), Color(0xFF86D6A0), Color(0xFFFF9277),
    Color(0xFF8DB4FF), Color(0xFFFFB35C), Color(0xFF6FD3A8), Color(0xFFFF8FB3), Color(0xFFD9D56B), Color(0xFFB99FFF),
    listOf(Color(0xFF14213F)) + batlow.drop(1),
)
val LightInk = Ink(
    false, Color(0xFFF7EDF5), Color(0xFFEADDEA), Color(0xFFCDBDD0), Color(0xFF0E1B3A), Color(0xFF56607A),
    Color(0xFF103F60), Color(0xFFF7EDF5), Color(0xFF0A6B47), Color(0xFFB23A1E),
    Color(0xFF1F56C2), Color(0xFF9A4F00), Color(0xFF0A6B47), Color(0xFFB8245A), Color(0xFF655F00), Color(0xFF6438C0),
    listOf(Color(0xFFEADDEA)) + batlow.dropLast(1).reversed(),
)

val LocalInk = staticCompositionLocalOf { DarkInk }
val ink: Ink @Composable @ReadOnlyComposable get() = LocalInk.current

/** One typeface with axes of its own: MONO turns prose into code, CASL turns the page into the mentor's voice. */
private fun recursive(weight: Int, mono: Float = 0f, casual: Float = 0f, slant: Float = 0f) = Font(
    R.font.recursive, FontWeight(weight),
    variationSettings = FontVariation.Settings(
        FontVariation.Setting("wght", weight.toFloat()), FontVariation.Setting("MONO", mono),
        FontVariation.Setting("CASL", casual), FontVariation.Setting("slnt", slant), FontVariation.Setting("CRSV", if (slant < 0) 1f else 0.5f),
    ),
)
val Sans = FontFamily(recursive(400), recursive(600), recursive(800))
val Mono = FontFamily(recursive(400, 1f), recursive(700, 1f))
val Voice = FontFamily(recursive(400, 0f, 1f), recursive(700, 0f, 1f))
val MonoNote = FontFamily(recursive(400, 1f, 1f, -12f))

object Type {
    private val trim = LineHeightStyle(LineHeightStyle.Alignment.Center, LineHeightStyle.Trim.None)
    private fun s(size: Int, line: Double, w: Int = 400, f: FontFamily = Sans, track: TextUnit = 0.em) =
        TextStyle(fontFamily = f, fontSize = size.sp, lineHeight = (size * line).sp, fontWeight = FontWeight(w), letterSpacing = track, lineHeightStyle = trim)
    val poster = s(38, 1.04, 800, track = (-.025).em)
    val title = s(26, 1.12, 800, track = (-.018).em)
    val head = s(18, 1.25, 600, track = (-.005).em)
    val body = s(16, 1.55)
    val small = s(13, 1.4)
    val smallBold = s(13, 1.4, 600)
    val voice = s(16, 1.5, 400, Voice)
    val code = s(13, 1.55, 400, Mono)
    val codeSmall = s(11, 1.4, 400, Mono)
    val codeBold = s(14, 1.4, 700, Mono)
}
