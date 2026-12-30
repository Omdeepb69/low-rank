package com.lowrank.app.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.data.Card
import com.lowrank.app.mind.Fsrs
import com.lowrank.app.ui.LocalWide
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.page

/** Questions first, answers only on request. Neighbouring cards come from different ideas on purpose. */
@Composable
fun RecallScreen() {
    val s = LocalServices.current; val k = ink
    val cards = remember { mutableStateListOf<Card>().apply { val n = s.queue.firstOrNull { it.id.toIntOrNull() != null }?.id?.toInt() ?: 20; addAll(s.mind.due().take(n)) } }
    val total = remember { cards.size }
    var open by remember { mutableStateOf(false) }; var missed by remember { mutableIntStateOf(0) }
    val c = cards.firstOrNull()
    Column(Modifier.fillMaxSize()) {
        PageTop("Recall") { if (c != null) Say("${cards.size} left", Type.codeSmall, k.muted) }
        if (c == null) Column(Modifier.page().padding(top = 40.dp)) {
            Say(if (total == 0) "Nothing is due." else "Done. $total recalled${if (missed > 0) ", $missed to see again soon" else ""}.", Type.title)
            Say(if (total == 0) "Questions appear shortly before you would forget the answer. Asking earlier would waste your time." else "Each answer moved its next date. The better you knew it, the longer it rests.", Type.body, k.muted, Modifier.padding(top = 10.dp, bottom = 26.dp))
            val next = s.queue.getOrNull(1)
            Act(if (next != null) "Next: ${next.kind.label.lowercase()}, ${next.minutes} min" else "Done") { s.advance() }
        } else {
            val n = s.content.nodes[c.node]!!
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.Center, horizontalAlignment = if (LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
                Column(Modifier.page().padding(vertical = 20.dp)) {
                    Say(n.title, Type.small, k.muted)
                    Spacer(Modifier.height(12.dp)); Prose(c.q, style = Type.head.copy(fontSize = Type.head.fontSize * 1.16, lineHeight = Type.head.lineHeight * 1.22))
                    if (open) { Rule(space = 20.dp); Prose(c.a, style = Type.voice.copy(fontSize = Type.voice.fontSize * 1.06)) }
                }
            }
            Column(Modifier.page().navigationBarsPadding().padding(bottom = 14.dp)) {
                if (!open) { Say("Answer aloud or on paper first.", Type.small, k.muted, Modifier.padding(bottom = 8.dp)); Act("Show the answer", Modifier.fillMaxWidth()) { open = true } }
                else Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Fsrs.Grade.entries.forEach { g ->
                        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
                            Quiet(g.name, Modifier.fillMaxWidth(), if (g == Fsrs.Grade.Forgot) k.bad else k.text) {
                                val soon = g == Fsrs.Grade.Forgot
                                s.mind.grade(c, g); cards.removeAt(0); if (soon) { missed++; if (cards.none { it.id == c.id }) cards.add(minOf(4, cards.size), c) }; open = false
                            }
                            Say(span(s.mind.nextInterval(c, g)), Type.codeSmall, k.muted, Modifier.padding(top = 4.dp))
                        }
                    }
                }
            }
        }
    }
}

private fun span(ms: Long): String { val d = ms / Fsrs.DAY.toDouble(); return when { d < 1 -> "${ms / 60000} min"; d < 45 -> "%.0f d".format(d); d < 400 -> "%.0f mo".format(d / 30); else -> "%.1f y".format(d / 365) } }
