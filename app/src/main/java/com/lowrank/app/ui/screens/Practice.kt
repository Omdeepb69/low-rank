package com.lowrank.app.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.mind.Learner
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.page

/** All problems. They are grouped by idea, because that is what transfers from one to the next. */
@Composable
fun PracticeScreen() {
    val s = LocalServices.current; val c = s.content; val k = ink; val v = s.mind.version
    var land by rememberSaveable { mutableStateOf("") }; var stage by rememberSaveable { mutableStateOf("") }; var open by rememberSaveable { mutableStateOf(true) }
    val list = remember(land, stage, open, v) { c.core.problems.filter { (land.isEmpty() || it.node.endsWith(".$land")) && (stage.isEmpty() || it.stage == stage) && (!open || !s.mind.solved(it.id)) } }
    val groups = remember(list) { list.groupBy { it.node.substringBefore('.') }.toList().sortedBy { (i, _) -> c.core.ideas.indexOfFirst { it.id == i } } }
    val lands = remember { c.core.lands.filter { l -> c.core.problems.any { it.node.endsWith(".${l.id}") } } }
    LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(bottom = 40.dp), horizontalAlignment = if (com.lowrank.app.ui.LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
        item {
            Column(Modifier.page().padding(top = 28.dp)) {
                val done = c.core.problems.count { s.mind.solved(it.id) }
                Say(if (done == 0) "${c.core.problems.size} things to build" else "$done of ${c.core.problems.size} built", Type.poster)
                s.planner.nextProblem()?.let { p ->
                    Say("Best next, judged by what you can already do", Type.small, k.muted, Modifier.padding(top = 18.dp, bottom = 2.dp))
                    ProblemLine(p, false) { s.queue.clear(); s.nav.go(Route.Problem(p.id)) }
                }
                Spacer(Modifier.height(14.dp))
                Pick(listOf("") + lands.map { it.id }, land, { if (it.isEmpty()) "All" else c.lands[it]!!.name }) { land = it }
                Spacer(Modifier.height(8.dp))
                Pick(listOf("") + STAGE_NAMES.keys, stage, { if (it.isEmpty()) "Any kind" else STAGE_NAMES[it]!! }) { stage = it }
                Toggle("Hide solved", open) { open = it }
            }
        }
        if (groups.isEmpty()) item { Column(Modifier.page()) { Say("No problem matches these filters.", Type.body, k.muted, Modifier.padding(top = 24.dp)) } }
        groups.forEach { (i, ps) ->
            val idea = c.ideas[i]!!
            item(key = "h$i") { Row(Modifier.page().padding(top = 30.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) { Say(idea.name, Type.title, modifier = Modifier.weight(1f)); Tex(idea.tex, color = k.muted) } }
            items(ps, key = { it.id }) { p -> Column(Modifier.page()) { ProblemLine(p, s.mind.solved(p.id)) { s.queue.clear(); s.nav.go(Route.Problem(p.id)) } } }
        }
        item { Column(Modifier.page().padding(top = 28.dp)) { Say("The square beside a problem shows its load: ideas to hold at once from left to right, code to organise from bottom to top.", Type.small, k.muted) } }
    }
}
