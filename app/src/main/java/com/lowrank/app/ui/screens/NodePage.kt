package com.lowrank.app.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.lowrank.app.LocalServices
import com.lowrank.app.data.ProblemMeta
import com.lowrank.app.data.SessionMeta
import com.lowrank.app.mind.Learner
import com.lowrank.app.mind.Planner
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.labs.LABS
import com.lowrank.app.ui.page

/** One idea at work in one place, with everything the app knows about it. */
@Composable
fun NodeScreen(id: String) {
    val s = LocalServices.current; val c = s.content; val k = ink
    val n = c.nodes[id] ?: return; val idea = c.ideas[n.idea]!!; val v = s.mind.version
    val sessions = c.sessionsOf[id].orEmpty(); val problems = remember(id) { c.core.problems.filter { it.node == id || id in it.also }.sortedBy { (if (it.node == id) 0 else 100) + it.load } }
    val labs = sessions.flatMap { it.labs }.distinct()
    Column(Modifier.fillMaxSize()) {
        PageTop("${idea.name} in ${c.lands[n.land]!!.name}") { Say(strengthWord(s, id), Type.small, k.muted) }
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            Copyable { Column(Modifier.page().padding(top = 8.dp, bottom = 40.dp)) {
                Tex(idea.tex, size = 30.sp, color = k.act, copy = true)
                Say(n.title, Type.poster, modifier = Modifier.padding(top = 14.dp))
                Say(n.gloss, Type.body, modifier = Modifier.padding(top = 10.dp))
                Say(idea.claim, Type.voice, k.muted, Modifier.padding(top = 10.dp))
                val missing = remember(v) { s.mind.missing(id) }
                if (missing.isNotEmpty() && !s.mind.touched(id)) { Spacer(Modifier.height(22.dp)); Say("Easier after", Type.head); missing.forEach { NodeLine(s, it) } }

                if (sessions.isNotEmpty()) Section("Learn") { sessions.forEach { SessionLine(it, s.mind.finished(it.id), s.mind.progress[it.id]?.step ?: 0) { s.queue.clear(); s.nav.go(Route.Session(it.id)) } } }
                if (labs.isNotEmpty()) Section("Explore") { labs.forEach { l -> val lab = LABS[l]; if (lab != null) Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).tap { s.nav.go(Route.LabPage(l)) }, verticalAlignment = Alignment.CenterVertically) { Plain { Say(lab.title, Type.body, modifier = Modifier.weight(1f)); Say("lab", Type.small, k.muted) } } } }
                if (problems.isNotEmpty()) Section("Build") { problems.forEach { ProblemLine(it, s.mind.solved(it.id)) { s.queue.clear(); s.nav.go(Route.Problem(it.id)) } } }
                c.templatesOf[id]?.let { l -> Section("Look up") { l.forEach { t -> Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).tap { s.nav.go(Route.Template(t.id)) }, verticalAlignment = Alignment.CenterVertically) { Plain { Say(t.title, Type.body, modifier = Modifier.weight(1f)); Say(t.group, Type.small, k.muted) } } } } }

                Section("What you can do with it") {
                    Learner.Facet.entries.forEach { f ->
                        val e = s.mind.facet(id, f)
                        Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                            Say(f.id.replaceFirstChar { it.uppercase() }, Type.small, modifier = Modifier.width(84.dp))
                            Canvas(Modifier.weight(1f).height(12.dp)) { drawRect(k.raised); if (e != null) drawRect(k.heat(.16f + .84f * e.m.toFloat()), size = Size(size.width * e.m.toFloat().coerceAtLeast(.02f), size.height)) }
                            Say(if (e == null) "untested" else "${(e.m * 100).toInt()}%", Type.codeSmall, k.muted, Modifier.width(72.dp).padding(start = 10.dp))
                        }
                    }
                }
                val family = c.core.nodes.filter { it.idea == n.idea && it.id != id }
                if (family.isNotEmpty()) Section("The same idea elsewhere") { family.forEach { NodeLine(s, it.id) } }
                c.leadsTo[id]?.let { l -> Section("Opens the way to") { l.forEach { NodeLine(s, it) } } }
                if (!s.mind.touched(id) && id !in s.mind.claims) {
                    Spacer(Modifier.height(26.dp))
                    val proof = problems.filter { it.node == id }.maxByOrNull { it.load }
                    Say("Know this already?", Type.head)
                    Say(if (proof != null) "Solve the hardest problem here and skip the rest. That is quicker than reading what you know." else "Mark it as known. A recall question will check it soon.", Type.small, k.muted, Modifier.padding(top = 4.dp, bottom = 10.dp))
                    if (proof != null) Quiet("Prove it: ${proof.title}") { s.nav.go(Route.Problem(proof.id)) } else Quiet("I know this") { s.mind.claim(listOf(id)) }
                }
            } }
        }
    }
}

@Composable
fun Section(title: String, content: @Composable ColumnScope.() -> Unit) { Spacer(Modifier.height(28.dp)); Say(title, Type.head); Spacer(Modifier.height(6.dp)); Column(content = content) }

@Composable
fun SessionLine(m: SessionMeta, done: Boolean, step: Int, onClick: () -> Unit) = Plain { Row(Modifier.fillMaxWidth().heightIn(min = 52.dp).tap(onClick = onClick).padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
    Column(Modifier.weight(1f)) {
        Say(m.title, Type.body)
        Say(if (m.isPaper) "${m.authors}, ${m.year}" else if (step > 0 && !done) "step $step of ${m.blocks}" else "${m.teaches.size} ${if (m.teaches.size == 1) "topic" else "topics"} together", Type.small, ink.muted)
    }
    Say(if (done) "done" else "${m.minutes} min", Type.small, if (done) ink.good else ink.muted)
} }

val STAGE_NAMES = mapOf("predict" to "predict", "complete" to "fill the gaps", "component" to "one part", "scratch" to "from scratch", "torch" to "with PyTorch", "debug" to "find the bug", "optimize" to "make it fast", "combine" to "combine", "blind" to "no help")

@Composable
fun ProblemLine(p: ProblemMeta, solved: Boolean, onClick: () -> Unit) = Plain { Row(Modifier.fillMaxWidth().heightIn(min = 54.dp).tap(onClick = onClick).padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
    Load(p.concept, p.code, solved); Spacer(Modifier.width(14.dp))
    Column(Modifier.weight(1f)) { Say(p.title, Type.body); Say("${STAGE_NAMES[p.stage]}, ${p.minutes} min", Type.small, ink.muted) }
    if (solved) Say("\u2713", Type.codeBold, ink.good)
} }

/** Difficulty as an area: ideas to hold at once across, code to organise upwards. */
@Composable
fun Load(concept: Int, code: Int, solved: Boolean = false) {
    val k = ink
    Canvas(Modifier.size(26.dp)) {
        val u = size.width / 5
        for (i in 0 until 5) for (j in 0 until 5) drawRect(if (i < concept && j < code) (if (solved) k.good else k.heat(.25f + .075f * (concept + code))) else k.raised, androidx.compose.ui.geometry.Offset(i * u, size.height - (j + 1) * u), Size(u - 1f, u - 1f))
    }
}
