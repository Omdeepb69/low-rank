package com.lowrank.app.ui.screens

import android.content.Intent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.data.Content
import com.lowrank.app.mind.Learner
import com.lowrank.app.mind.Planner
import com.lowrank.app.ui.PageTop
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.labs.LABS
import com.lowrank.app.ui.page

@Composable
fun ShelfScreen() {
    val s = LocalServices.current; val c = s.content; val k = ink; s.mind.version
    var q by rememberSaveable { mutableStateOf("") }; var part by rememberSaveable { mutableStateOf("Handbook") }
    val hits = remember(q) { c.search(q) }
    LazyColumn(Modifier.fillMaxSize().imePadding(), contentPadding = PaddingValues(bottom = 40.dp), horizontalAlignment = if (com.lowrank.app.ui.LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
        item { Column(Modifier.page().padding(top = 20.dp)) {
            Entry(q, { q = it }, Modifier.fillMaxWidth(), "Search ideas, code, papers, problems", Type.head)
            if (q.isBlank()) { Spacer(Modifier.height(16.dp)); Pick(listOf("Handbook", "Papers", "Labs", "Ideas", "You"), part, { it }) { part = it } }
        } }
        if (q.isNotBlank()) {
            if (hits.isEmpty()) item { Column(Modifier.page()) { Say("Nothing matches \"$q\".", Type.body, k.muted, Modifier.padding(top = 24.dp)) } }
            items(hits) { h -> HitLine(h) { s.nav.go(when (h.kind) { "node", "card" -> Route.Node(h.id); "session", "paper" -> Route.Session(h.id); "template" -> Route.Template(h.id); else -> Route.Problem(h.id) }) } }
        } else when (part) {
            "Handbook" -> c.core.templates.groupBy { it.group }.forEach { (g, ts) ->
                item(key = g) { Column(Modifier.page().padding(top = 26.dp, bottom = 4.dp)) { Say(g, Type.title) } }
                items(ts, key = { "t" + it.id }) { t -> Column(Modifier.page().tap { s.nav.go(Route.Template(t.id)) }.padding(vertical = 9.dp)) { Row { Say(t.title, Type.body, modifier = Modifier.weight(1f)); if (!t.runs) Say("GPU", Type.codeSmall, k.muted) }; RichLine(t.what, Type.small, k.muted, maxLines = 2) } }
            }
            "Papers" -> {
                item { Column(Modifier.page().padding(top = 18.dp)) { Say("Each paper becomes working code: read it, derive the shapes, build the parts, reproduce the claim in miniature, then break it on purpose.", Type.body, k.muted) } }
                items(c.core.sessions.filter { it.isPaper }, key = { "p" + it.id }) { p -> Column(Modifier.page().tap { s.queue.clear(); s.nav.go(Route.Session(p.id)) }.padding(vertical = 12.dp)) {
                    Row { Say("${p.year}", Type.codeBold, k.act, Modifier.width(56.dp)); Column(Modifier.weight(1f)) { Say(p.title, Type.head); Say("${p.authors}. ${p.problems.size} ${if (p.problems.size == 1) "part" else "parts"} to build, ${p.minutes} min${if (s.mind.finished(p.id)) ", done" else ""}", Type.small, k.muted, Modifier.padding(top = 2.dp)) } } } }
            }
            "Labs" -> LABS.values.groupBy { it.group }.forEach { (g, ls) ->
                item(key = "l$g") { Column(Modifier.page().padding(top = 26.dp, bottom = 4.dp)) { Say(g, Type.title) } }
                items(ls, key = { "l" + it.id }) { l -> Column(Modifier.page().tap { s.nav.go(Route.LabPage(l.id)) }.padding(vertical = 9.dp)) { Say(l.title, Type.body); Say(l.about, Type.small, k.muted) } }
            }
            "Ideas" -> {
                item { Column(Modifier.page().padding(top = 18.dp)) { Say("${c.core.nodes.size} topics, ${c.core.ideas.size} ideas. Learn a row once and every topic in it gets cheaper.", Type.body, k.muted) } }
                items(c.core.ideas, key = { "i" + it.id }) { i -> var open by remember { mutableStateOf(false) }
                    Column(Modifier.page().tap { open = !open }.padding(vertical = 12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) { Say(i.name, Type.head, modifier = Modifier.weight(1f)); Tex(i.tex, color = k.act) }
                        Say(i.claim, Type.small, k.muted, Modifier.padding(top = 3.dp))
                        if (open) c.core.nodes.filter { it.idea == i.id }.forEach { NodeLine(s, it.id) }
                    } }
            }
            else -> item { Column(Modifier.page().padding(top = 18.dp)) {
                BigLink("What you know", "Strengths, blind spots and what fades") { s.nav.go(Route.Report) }
                BigLink("Settings", "Goal, appearance, your own computer, backup") { s.nav.go(Route.Settings) }
            } }
        }
    }
}

@Composable private fun BigLink(t: String, d: String, f: () -> Unit) = Column(Modifier.fillMaxWidth().tap(onClick = f).padding(vertical = 14.dp)) { Say(t, Type.title); Say(d, Type.small, ink.muted, Modifier.padding(top = 2.dp)) }

@Composable
private fun HitLine(h: Content.Hit, f: () -> Unit) = Column(Modifier.page().tap(onClick = f).padding(vertical = 10.dp)) {
    Row { RichLine(h.title, Type.body, modifier = Modifier.weight(1f), maxLines = 2); Say(when (h.kind) { "node" -> "topic"; "card" -> "question"; "template" -> "handbook"; else -> h.kind }, Type.small, ink.act, Modifier.padding(start = 10.dp)) }
    RichLine(h.line, Type.small, ink.muted, maxLines = 2)
}

@Composable
fun TemplateScreen(id: String) {
    val s = LocalServices.current; val k = ink; val t = remember(id) { s.content.template(id) }; val ctx = LocalContext.current
    Column(Modifier.fillMaxSize()) {
        PageTop(t.group)
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), horizontalAlignment = if (com.lowrank.app.ui.LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
            Column(Modifier.page(820.dp).padding(top = 6.dp, bottom = 40.dp)) {
                Say(t.title, Type.poster.copy(fontSize = Type.poster.fontSize * .84, lineHeight = Type.poster.lineHeight * .86))
                Prose(t.what, Modifier.padding(top = 12.dp))
                if (!t.runs) Say("Needs ${t.needs}. It does not run on this phone.", Type.small, k.act, Modifier.padding(top = 8.dp))
                Spacer(Modifier.height(18.dp)); CodeView(t.code)
                Row(Modifier.padding(top = 10.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Quiet("Copy") { (ctx.getSystemService(android.content.ClipboardManager::class.java)).setPrimaryClip(android.content.ClipData.newPlainText(t.title, t.code)) }
                    if (t.runs) Quiet("Open in Bench", color = k.act) { s.bench.open(t.title, t.code + "\n\n" + t.use + "\n"); s.nav.go(Route.Tab.Bench) }
                }
                if (t.use.isNotBlank()) Section("In use") { CodeView(t.use); if (t.out.isNotBlank()) { Say("prints", Type.small, k.muted, Modifier.padding(vertical = 6.dp)); CodeView(t.out.trimEnd()) } }
                listOf("Why it exists" to t.why, "How it works" to t.how, "When to use it" to t.`when`).forEach { (h, x) -> Section(h) { Prose(x) } }
                if (t.params.isNotEmpty()) Section("Parameters that matter") { Prose(t.params.joinToString("\n") { "- $it" }) }
                Section("Mistakes") { t.mistakes.forEach { m -> val tag = Regex("^\\[(\\w+)]\\s*").find(m); Column(Modifier.padding(vertical = 5.dp)) { tag?.let { Say(Learner.TAGS[it.groupValues[1]] ?: it.groupValues[1], Type.codeSmall, k.bad) }; RichLine(m.removePrefix(tag?.value ?: "")) } } }
                Section("Performance") { Prose(t.performance) }
                Section("Alternatives") { Prose(t.alternatives) }
                Section("Where it belongs") { NodeLine(s, t.node) }
            }
        }
    }
}

@Composable
fun LabScreen(id: String) {
    val lab = LABS[id] ?: return
    Column(Modifier.fillMaxSize()) {
        PageTop(lab.group)
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), horizontalAlignment = if (com.lowrank.app.ui.LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
            Column(Modifier.page(820.dp).navigationBarsPadding().padding(bottom = 40.dp)) { Say(lab.title, Type.title); Say(lab.about, Type.body, ink.muted, Modifier.padding(top = 6.dp, bottom = 18.dp)); lab.view() }
        }
    }
}

/** An honest account: what is strong, what lags, what fades, and what the numbers rest on. */
@Composable
fun ReportScreen() {
    val s = LocalServices.current; val k = ink; val c = s.content; val v = s.mind.version
    Column(Modifier.fillMaxSize()) {
        PageTop("You")
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            Column(Modifier.page().padding(bottom = 40.dp)) {
                val known = c.nodes.keys.filter { s.mind.skill(it) >= Learner.KNOWN }
                Say("${known.size} of ${c.nodes.size} nodes known", Type.poster)
                val solved = c.core.problems.count { s.mind.solved(it.id) }; val h = s.store.totalSeconds() / 3600.0
                Say("$solved problems solved, ${c.core.sessions.count { s.mind.finished(it.id) }} sessions and papers finished, ${"%.1f".format(h)} hours in the app.", Type.body, k.muted, Modifier.padding(top = 8.dp))
                Section("By ability") {
                    Learner.Facet.entries.forEach { f ->
                        val l = c.nodes.keys.mapNotNull { s.mind.facet(it, f)?.m }
                        Row(Modifier.fillMaxWidth().padding(vertical = 7.dp), verticalAlignment = Alignment.CenterVertically) {
                            Say(f.id.replaceFirstChar { it.uppercase() }, Type.body, modifier = Modifier.width(92.dp))
                            Canvas(Modifier.weight(1f).height(14.dp)) { drawRect(k.raised); val m = (l.average().takeIf { !it.isNaN() } ?: 0.0).toFloat(); if (l.isNotEmpty()) drawRect(k.heat(.16f + .84f * m), size = Size(size.width * m, size.height)) }
                            Say(if (l.isEmpty()) "no data" else "${l.size} nodes", Type.codeSmall, k.muted, Modifier.width(76.dp).padding(start = 10.dp))
                        }
                    }
                }
                val gaps = remember(v) { s.mind.gaps().take(6) }
                if (gaps.isNotEmpty()) Section("Uneven") { gaps.forEach { g -> Column(Modifier.fillMaxWidth().tap { s.nav.go(Route.Node(g.node)) }.padding(vertical = 8.dp)) { Say(c.nodes[g.node]!!.title, Type.body); Say("You can ${g.strong.says}, but not yet ${g.weak.says}.", Type.small, k.muted) } } }
                val res = remember(v) { s.mind.residuals() }
                if (res.isNotEmpty()) Section("Mistakes by kind") { val top = res.maxOf { it.count }.toFloat(); Parts(res.map { Triple((Learner.TAGS[it.tag] ?: it.tag), it.count.toFloat(), k.bad) }, top) { "%.0f".format(it) } }
                val fading = remember(v) { known.filter { s.mind.touched(it) && s.mind.skill(it) - s.mind.strength(it) > .12 }.sortedBy { s.mind.strength(it) }.take(6) }
                if (fading.isNotEmpty()) Section("Fading") { fading.forEach { NodeLine(s, it) } }
                val sched = remember(v) { val now = s.mind.clock(); IntArray(14).also { a -> s.mind.cards.values.forEach { x -> val d = ((x.due - now) / 86_400_000.0).toInt().coerceAtLeast(0); if (d < 14) a[d]++ } } }
                if (s.mind.cards.isNotEmpty()) Section("Questions coming up") {
                    Canvas(Modifier.fillMaxWidth().height(84.dp)) { val w = size.width / 14; val m = maxOf(1, sched.max()); sched.forEachIndexed { i, n -> val hh = size.height * n / m; drawRect(if (n > 0) k.t else k.raised, Offset(i * w, size.height - maxOf(hh, 2f)), Size(w - 3f, maxOf(hh, 2f))) } }
                    Row { Say("today", Type.codeSmall, k.muted, Modifier.weight(1f)); Say("in two weeks", Type.codeSmall, k.muted) }
                }
                Section("How to read this") { Say("Every number comes from answers you gave and code you ran. Strength is skill multiplied by the chance that you still remember it today. Reading a page never raises it.", Type.small, k.muted) }
            }
        }
    }
}

@Composable
fun SettingsScreen() {
    val s = LocalServices.current; val k = ink; val ctx = LocalContext.current
    var goal by remember { mutableStateOf(s.store.get("goal", "all")) }; var note by remember { mutableStateOf("") }; var sure by remember { mutableStateOf(false) }
    var addr by remember { mutableStateOf(s.store.get("remote.address")) }; var token by remember { mutableStateOf(s.store.get("remote.token")) }
    val save = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/json")) { uri -> if (uri != null) note = runCatching { ctx.contentResolver.openOutputStream(uri)!!.use { it.write(s.store.export().toByteArray()) }; "Backup saved." }.getOrElse { "Could not save: ${it.message}" } }
    val load = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> if (uri != null) note = runCatching { val n = s.store.import(ctx.contentResolver.openInputStream(uri)!!.bufferedReader().readText()); s.mind.reload(); "$n records restored." }.getOrElse { "This file is not a Low Rank backup." } }
    Column(Modifier.fillMaxSize().imePadding()) {
        PageTop("Settings")
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            Column(Modifier.page().padding(bottom = 40.dp)) {
                Section("Goal") { GoalList(goal) { goal = it; s.store.set("goal", it); s.mind.reload() }; Say("The goal picks the shortest complete route: its nodes and everything they depend on. Nothing you learned is lost when you change it.", Type.small, k.muted, Modifier.padding(top = 8.dp)) }
                Section("Appearance") { Pick(listOf("dark", "light", "system"), s.theme, { it.replaceFirstChar { c -> c.uppercase() } }) { s.theme = it; s.store.set("theme", it) } }
                Section("Your own computer") {
                    Say("Optional. Everything in the curriculum runs on this phone. To run Bench code on a stronger machine, start tools/lowrank_server.py there and type what it prints. Your code is sent to that address and nowhere else, and it is not encrypted, so use a network you trust.", Type.small, k.muted)
                    Spacer(Modifier.height(12.dp)); Entry(addr, { addr = it; s.store.set("remote.address", it.trim()) }, Modifier.fillMaxWidth(), "192.168.1.20:8765", Type.code)
                    Spacer(Modifier.height(8.dp)); Entry(token, { token = it; s.store.set("remote.token", it.trim()) }, Modifier.fillMaxWidth(), "token", Type.code)
                    Toggle("Run Bench code there", s.useRemote) { s.useRemote = it && addr.isNotBlank() && token.isNotBlank(); if (it && !s.useRemote) note = "Enter an address and a token first." }
                }
                Section("Your data") {
                    Say("Stored only on this phone.", Type.small, k.muted); Spacer(Modifier.height(10.dp))
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) { Quiet("Save a backup") { save.launch("lowrank-backup.json") }; Quiet("Restore") { load.launch(arrayOf("*/*")) } }
                    Link(if (sure) "Yes, erase my progress for good" else "Erase progress", color = if (sure) k.bad else k.muted) { if (sure) { s.store.wipe(); s.mind.reload(); sure = false; note = "Progress erased. Your Bench files are untouched." } else sure = true }
                }
                if (note.isNotEmpty()) Say(note, Type.voice, k.act, Modifier.padding(top = 14.dp))
                Section("About") { Say("Low Rank ${remember { runCatching { ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName }.getOrNull() ?: "" }}. Python 3.8 and PyTorch 1.8.1 run on this device, with small back-ports so current idioms work. Prose is set in Recursive (SIL Open Font License), mathematics by JLaTeXMath, colour by the batlow map of Fabio Crameri. The digits data set comes from the UCI repository, the text corpus from Shakespeare.", Type.small, k.muted) }
            }
        }
    }
}

@Composable
fun GoalList(goal: String, onPick: (String) -> Unit) = Column { Planner.GOALS.forEach { g ->
    Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).tap(g.name) { onPick(g.id) }, verticalAlignment = Alignment.CenterVertically) {
        val k = ink; val on = g.id == goal
        Canvas(Modifier.size(16.dp)) { drawRect(if (on) k.act else k.raised) }; Spacer(Modifier.width(14.dp))
        Column { Say(g.name, if (on) Type.head else Type.body); Say(g.about, Type.small, k.muted) }
    } } }

/** Two questions, then work. What the learner claims to know is tested later, not taught again. */
@Composable
fun WelcomeScreen() {
    val s = LocalServices.current; val k = ink; val c = s.content
    var step by rememberSaveable { mutableIntStateOf(0) }; var start by rememberSaveable { mutableIntStateOf(0) }; var goal by rememberSaveable { mutableStateOf("all") }
    val levels = listOf(
        Triple("I have never programmed", "Start at the first line of Python.", emptyList<String>()),
        Triple("I write Python", "Skip the language, start with arrays and mathematics.", listOf("compose.py", "view.py", "trade.py")),
        Triple("I know Python and the maths", "Linear algebra, calculus and probability are familiar.", c.core.nodes.filter { it.land == "py" || it.land == "math" }.map { it.id }),
        Triple("I train networks in PyTorch", "Start with modern architectures and systems.", c.core.nodes.filter { it.land in setOf("py", "math", "nets", "torch") && it.idea != "share" && it.id != "lookup.torch" }.map { it.id }),
    )
    androidx.activity.compose.BackHandler(step > 0) { step-- }
    Column(Modifier.fillMaxSize()) {
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), horizontalAlignment = Alignment.CenterHorizontally) {
            Column(Modifier.page().padding(top = 36.dp, bottom = 24.dp)) {
                when (step) {
                    0 -> {
                        Say("Low Rank", Type.head, k.act)
                        Say("Deep learning has fewer ideas than it has names.", Type.poster, modifier = Modifier.padding(top = 10.dp))
                        Say("${c.core.nodes.size} topics, but only ${c.core.ideas.size} ideas underneath. Here is the whole subject as one matrix: every row is an idea, every column a place where it works. You learn a row once. After that, each new cell in it is familiar.", Type.body, modifier = Modifier.padding(top = 18.dp))
                        MatrixGrid(s, "lookup.tfm", Modifier.padding(top = 18.dp).height(470.dp)) {}
                    }
                    1 -> { Say("Where do you start?", Type.poster); Spacer(Modifier.height(18.dp))
                        levels.forEachIndexed { i, (t, d, _) -> Row(Modifier.fillMaxWidth().heightIn(min = 66.dp).tap(t) { start = i }, verticalAlignment = Alignment.CenterVertically) { Canvas(Modifier.size(16.dp)) { drawRect(if (start == i) k.act else k.raised) }; Spacer(Modifier.width(14.dp)); Column { Say(t, if (start == i) Type.head else Type.body); Say(d, Type.small, k.muted) } } }
                        Say("You start with a lesson either way. What you already know is not taught again, only checked with a few quick questions now and then.", Type.small, k.muted, Modifier.padding(top = 16.dp)) }
                    else -> { Say("Where do you want to get?", Type.poster); Spacer(Modifier.height(18.dp)); GoalList(goal) { goal = it }
                        val need = remember(goal) { c.closure(Planner.GOALS.first { it.id == goal }.targets(c)).size }
                        Say("This route needs $need of ${c.core.nodes.size} nodes. You can change it at any time.", Type.small, k.muted, Modifier.padding(top = 16.dp)) }
                }
            }
        }
        Column(Modifier.page().padding(vertical = 14.dp)) {
            Act(listOf("Begin", "Next", "Show me the first step")[step], Modifier.fillMaxWidth()) {
                if (step < 2) step++ else { s.store.set("goal", goal); s.store.set("welcomed", "1"); if (levels[start].third.isNotEmpty()) s.mind.claim(levels[start].third) else s.mind.reload(); s.nav.stack.clear(); s.nav.stack.add(Route.Tab.Now) }
            }
        }
    }
}
