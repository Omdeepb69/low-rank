package com.lowrank.app.mind

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToLong

/**
 * FSRS-5 memory model (open-spaced-repetition, default weights).
 * Stability S is the number of days after which recall probability falls to 90%.
 */
object Fsrs {
    private val w = doubleArrayOf(
        0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575, 0.1192,
        1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
    )
    private const val DECAY = -0.5
    private const val FACTOR = 19.0 / 81.0
    const val DAY = 86_400_000L

    enum class Grade(val v: Int) { Forgot(1), Hard(2), Good(3), Easy(4) }
    data class Memory(val stability: Double, val difficulty: Double)

    fun recall(days: Double, stability: Double): Double = (1 + FACTOR * max(0.0, days) / stability).pow(DECAY)

    /** Days until recall probability reaches [target]. */
    fun interval(stability: Double, target: Double): Double = stability / FACTOR * (target.pow(1 / DECAY) - 1)

    private fun d0(g: Int) = (w[4] - exp(w[5] * (g - 1)) + 1).coerceIn(1.0, 10.0)

    fun first(g: Grade) = Memory(max(0.1, w[g.v - 1]), d0(g.v))

    fun next(m: Memory, days: Double, g: Grade): Memory {
        val r = recall(days, m.stability)
        val delta = -w[6] * (g.v - 3)
        val d = (w[7] * d0(4) + (1 - w[7]) * (m.difficulty + delta * (10 - m.difficulty) / 9)).coerceIn(1.0, 10.0)
        val s = when {
            days < 1.0 -> m.stability * exp(w[17] * (g.v - 3 + w[18]))          // same day
            g == Grade.Forgot -> min(m.stability, w[11] * d.pow(-w[12]) * ((m.stability + 1).pow(w[13]) - 1) * exp(w[14] * (1 - r)))
            else -> {
                val hard = if (g == Grade.Hard) w[15] else 1.0
                val easy = if (g == Grade.Easy) w[16] else 1.0
                m.stability * (1 + exp(w[8]) * (11 - d) * m.stability.pow(-w[9]) * (exp(w[10] * (1 - r)) - 1) * hard * easy)
            }
        }
        return Memory(s.coerceIn(0.1, 36500.0), d)
    }

    fun due(now: Long, m: Memory, g: Grade, target: Double = 0.9): Long =
        if (g == Grade.Forgot) now + 10 * 60_000L else now + max(1.0, interval(m.stability, target)).times(DAY).roundToLong()
}
