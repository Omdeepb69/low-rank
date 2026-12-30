package com.lowrank.app.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.data.Card
import com.lowrank.app.mind.Fsrs
import com.lowrank.app.mind.Planner
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.page
import kotlin.random.Random

/** One sitting of questions. An answer counts even if the learner leaves right after giving it. */
@Stable
class Quiz(private val s: Services) {
    val cards = mutableStateListOf<Card>()
    val total: Int
    /** 0 is the right choice, 1 and 2 are wrong ones, UNKNOWN means "I do not know". */
    var pick by mutableStateOf<Int?>(null); private set
    var feel by mutableStateOf(Fsrs.Grade.Good)
    var order by mutableStateOf(emptyList<Int>()); private set
    var right by mutableIntStateOf(0); private set
    private val again = HashSet<String>()

    init {
        val item = s.queue.firstOrNull()?.takeIf { it.kind == Planner.Kind.Recall || it.kind == Planner.Kind.Check }
        val (checks, recall) = s.mind.due().partition(s.mind::unchecked)
        cards.addAll((if (item?.kind == Planner.Kind.Check) checks else recall.ifEmpty { checks }).take(item?.id?.toIntOrNull() ?: 20))
        total = cards.size; deal()
    }

    private fun deal() { val c = cards.firstOrNull() ?: return; order = (0..c.wrong.size).shuffled(Random(c.id.hashCode() * 31 + (s.mind.cards[c.id]?.reps ?: 0))) }
    fun choose(i: Int) { if (pick == null) { pick = i; feel = Fsrs.Grade.Good } }
    val grade get() = if (pick == 0) feel else Fsrs.Grade.Forgot

    fun next() {
        val c = cards.firstOrNull() ?: return
        if (pick == null) return
        s.mind.grade(c, grade); cards.removeAt(0)
        // A missed question returns once in the same sitting, after a few others.
        if (pick == 0) { if (c.id !in again) right++ } else if (again.add(c.id)) cards.add(minOf(4, cards.size), c)
        pick = null; deal()
    }
    companion object { const val UNKNOWN = -1 }
}

/** Questions with choices. The full answer follows every choice, right or wrong. */
@Composable
fun RecallScreen() {
    val s = LocalServices.current; val k = ink
    val q = remember { Quiz(s) }
    DisposableEffect(Unit) { onDispose { q.next() } }
    val c = q.cards.firstOrNull()
    Column(Modifier.fillMaxSize()) {
        PageTop("Recall") { if (c != null) Say("${q.cards.size} left", Type.codeSmall, k.muted) }
        if (c == null) {
            Copyable(Modifier.weight(1f)) { Column(Modifier.verticalScroll(rememberScrollState()).page().padding(top = 40.dp)) {
                Say(if (q.total == 0) "Nothing is due." else "Done. ${q.right} of ${q.total} right.", Type.title)
                Say(if (q.total == 0) "Questions appear shortly before you would forget the answer. Asking earlier would waste your time."
                    else "What you knew rests for longer now. What you missed comes back soon.", Type.body, k.muted, Modifier.padding(top = 10.dp, bottom = 26.dp))
            } }
            val next = s.queue.getOrNull(1)
            ActionBar { Act(if (next != null) "Next: ${next.kind.label.lowercase()}, ${next.minutes} min" else "Done", Modifier.fillMaxWidth()) { s.advance() } }
        } else key(c.id, q.cards.size) {
            val done = q.pick != null; val scroll = rememberScrollState()
            LaunchedEffect(done) { if (done) { withFrameNanos {}; scroll.animateScrollTo(scroll.maxValue) } }
            Column(Modifier.weight(1f).verticalScroll(scroll), horizontalAlignment = Alignment.CenterHorizontally) {
                Copyable { Column(Modifier.page().padding(top = 14.dp, bottom = 24.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Say(s.content.nodes[c.node]!!.title, Type.small, k.muted)
                    Prose(c.q, Modifier.padding(bottom = 8.dp), Type.head.copy(fontSize = Type.head.fontSize * 1.1, lineHeight = Type.head.lineHeight * 1.16))
                    q.order.forEach { i ->
                        val mark = when { !done -> Mark.Open; i == 0 -> Mark.Right; i == q.pick -> Mark.Wrong; else -> Mark.Dim }
                        Choice(if (i == 0) c.right else c.wrong[i - 1], mark) { q.choose(i) }
                    }
                    if (done) {
                        Say(when (q.pick) { 0 -> "Right."; Quiz.UNKNOWN -> "Good to know. Here is the answer."; else -> "Not quite. Here is the answer." }, Type.head, if (q.pick == 0) k.good else k.text, Modifier.padding(top = 10.dp))
                        Prose(c.a, style = Type.voice)
                        if (q.pick == 0) {
                            Say("How sure were you?", Type.small, k.muted, Modifier.padding(top = 8.dp))
                            Pick(listOf(Fsrs.Grade.Hard, Fsrs.Grade.Good, Fsrs.Grade.Easy), q.feel, { when (it) { Fsrs.Grade.Hard -> "I guessed"; Fsrs.Grade.Good -> "I knew it"; else -> "Too easy" } }) { q.feel = it }
                        }
                        Say(if (q.pick == 0) "Comes back in ${span(s.mind.nextInterval(c, q.grade))}." else "This question comes back soon.", Type.small, k.muted)
                    }
                } }
            }
            ActionBar { if (done) Act("Next", Modifier.fillMaxWidth()) { q.next() } else Quiet("I do not know", Modifier.fillMaxWidth()) { q.choose(Quiz.UNKNOWN) } }
        }
    }
}

private fun span(ms: Long): String {
    val d = ms / Fsrs.DAY.toDouble()
    fun n(x: Double, unit: String): String { val i = maxOf(1, Math.round(x).toInt()); return "$i $unit${if (i == 1) "" else "s"}" }
    return when { d < 1.0 / 24 -> n(d * 1440, "minute"); d < 1 -> n(d * 24, "hour"); d < 45 -> n(d, "day"); d < 400 -> n(d / 30, "month"); else -> n(d / 365, "year") }
}
