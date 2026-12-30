package com.lowrank.app.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.data.Store
import com.lowrank.app.lab.Job
import com.lowrank.app.lab.LabEvent
import com.lowrank.app.ui.LocalWide
import com.lowrank.app.ui.kit.*
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Projects of several files that survive leaving the screen and closing the app. */
@Stable
class BenchState(private val store: Store) {
    val projects = mutableStateMapOf<String, List<String>>()
    var project by mutableStateOf(""); private set
    var file by mutableStateOf("main.py"); private set
    private val open = HashMap<String, CodeState>()
    val out = Outcome(); val trace = TraceState()
    var job by mutableStateOf<kotlinx.coroutines.Job?>(null)
    var pane by mutableIntStateOf(0)

    init {
        store.files().groupBy { it.project }.forEach { (p, f) -> projects[p] = f.map { it.name }.sortedBy { if (it == "main.py") "" else it }; f.forEach { open["$p/${it.name}"] = CodeState(it.code) } }
        if (projects.isEmpty()) create("Scratch", STARTERS[0].second) else pick(store.get("bench.project").takeIf { it in projects } ?: projects.keys.first())
    }
    val code get() = open.getOrPut("$project/$file") { CodeState("") }
    fun pick(p: String) { project = p; file = projects[p]?.firstOrNull() ?: "main.py"; store.set("bench.project", p); out.clear(); trace.clear() }
    fun show(f: String) { file = f; trace.clear() }
    fun create(name: String, src: String) { put(name, "main.py", src); pick(name) }
    private fun put(p: String, f: String, src: String) { projects[p] = ((projects[p] ?: emptyList()) + f).distinct(); open["$p/$f"] = CodeState(src); store.putFile(Store.FileRow(p, f, src, System.currentTimeMillis())) }
    /** Opens code from a lesson or lab, without overwriting an edited project of the same name. */
    fun open(name: String, src: String) {
        var n = name.take(40); var i = 2
        while (n in projects && open["$n/main.py"]?.text != src) n = "${name.take(40)} ${i++}"
        if (n in projects) pick(n) else create(n, src); pane = 0
    }
    fun addFile(name: String) { val n = name.trim().removeSuffix(".py").replace(Regex("\\W+"), "_").trim('_').ifEmpty { "util" } + ".py"; if (n !in projects[project].orEmpty()) put(project, n, ""); file = n }
    fun removeFile() { if (file == "main.py") return; store.deleteFile(project, file); projects[project] = projects[project]!! - file; open.remove("$project/$file"); file = "main.py" }
    fun removeProject() { store.deleteProject(project); projects.remove(project); if (projects.isEmpty()) create("Scratch", STARTERS[0].second) else pick(projects.keys.first()) }
    fun save() { if (project in projects) store.putFile(Store.FileRow(project, file, code.text, System.currentTimeMillis())) }
    fun sources() = projects[project].orEmpty().associateWith { open["$project/$it"]?.text ?: "" }

    companion object {
        val STARTERS = listOf(
            "Empty" to "import torch\n\nx = torch.arange(6.).view(2, 3)\nprint(x @ x.T)\n",
            "Training loop" to "import torch, torch.nn as nn, torch.nn.functional as F, lab\n\nx, y = lab.digits()\nxt, yt = lab.digits('test')\n\nmodel = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))\nopt = torch.optim.AdamW(model.parameters(), lr=3e-3)\n\nfor step in range(300):\n    i = torch.randint(len(x), (64,))\n    loss = F.cross_entropy(model(x[i]), y[i])\n    opt.zero_grad()\n    loss.backward()\n    opt.step()\n    if step % 10 == 0:\n        lab.log(step, loss=loss.item())\n\nwith torch.no_grad():\n    acc = (model(xt).argmax(1) == yt).float().mean()\nprint(f'test accuracy {acc:.3f}')\nlab.model(model, x[:2])\n",
            "Compare settings" to "import torch, torch.nn as nn, torch.nn.functional as F, lab\n\nx, y = lab.moons(400)\n\ndef train(lr, width):\n    torch.manual_seed(0)\n    m = nn.Sequential(nn.Linear(2, width), nn.Tanh(), nn.Linear(width, 2))\n    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)\n    curve = []\n    for _ in range(80):\n        loss = F.cross_entropy(m(x), y)\n        opt.zero_grad(); loss.backward(); opt.step()\n        curve.append(loss.item())\n    return curve\n\nlab.sweep(train, lr=[0.01, 0.1, 1.0], width=[4, 32])\n",
            "Profile an operation" to "import torch, lab\n\na = torch.randn(256, 256)\n\ndef slow():\n    out = torch.zeros(256)\n    for i in range(256):\n        out[i] = (a[i] * a[i]).sum()\n    return out\n\ndef fast():\n    return (a * a).sum(1)\n\nprint('slow'); lab.profile(slow)\nprint('fast'); lab.profile(fast)\n",
            "Character model" to "import torch, torch.nn as nn, torch.nn.functional as F, lab\n\ntext = lab.text()\nchars = sorted(set(text)); V = len(chars)\nids = torch.tensor([chars.index(c) for c in text[:40000]])\nT, C = 32, 48\n\nclass Tiny(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.emb = nn.Embedding(V, C)\n        self.rnn = nn.GRU(C, C, batch_first=True)\n        self.out = nn.Linear(C, V)\n    def forward(self, i, h=None):\n        y, h = self.rnn(self.emb(i), h)          # (B, T, C)\n        return self.out(y), h                    # (B, T, V)\n\nm = Tiny(); opt = torch.optim.AdamW(m.parameters(), 5e-3)\nfor step in range(150):\n    at = torch.randint(len(ids) - T - 1, (16,))\n    x = torch.stack([ids[a:a + T] for a in at]); y = torch.stack([ids[a + 1:a + T + 1] for a in at])\n    loss = F.cross_entropy(m(x)[0].flatten(0, 1), y.flatten())\n    opt.zero_grad(); loss.backward(); opt.step()\n    if step % 5 == 0: lab.log(step, loss=loss.item())\n\ni, h, s = torch.tensor([[chars.index('T')]]), None, 'T'\nwith torch.no_grad():\n    for _ in range(160):\n        z, h = m(i, h)\n        i = torch.multinomial(z[:, -1].softmax(-1), 1); s += chars[i.item()]\nprint(s)\n",
        )
    }
}

@Composable
fun BenchScreen() {
    val s = LocalServices.current; val b = s.bench; val k = ink; val wide = LocalWide.current
    val scope: CoroutineScope = rememberCoroutineScope()
    LaunchedEffect(Unit) { s.benchLab.warm() }
    LaunchedEffect(b.code.text, b.file, b.project) { delay(500); b.save() }
    DisposableEffect(Unit) { onDispose { b.save() } }
    var menu by remember { mutableStateOf(false) }

    fun run() {
        b.job?.cancel(); b.out.clear(); b.trace.clear(); b.save(); if (!wide) b.pane = 1
        b.job = scope.launch { try { s.benchLab.submit(Job.Run(b.sources(), if (b.file.endsWith(".py")) "main.py" else b.file), if (s.useRemote) 3600 else 600).collect(b.out::add) } finally { b.job = null } }
    }
    fun trace() {
        b.job?.cancel(); b.out.clear(); b.trace.clear(); b.pane = 0
        b.job = scope.launch { try { s.benchLab.submit(Job.Trace(b.code.text), 60).collect { if (it is LabEvent.Trace) b.trace.set(it.steps, it.cut) else b.out.add(it) } } finally { b.job = null } }
    }

    Column(Modifier.fillMaxSize().imePadding()) {
        Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f).heightIn(min = 48.dp).tap("Projects") { menu = !menu }, contentAlignment = Alignment.CenterStart) { Say(b.project + if (menu) "  \u2191" else "  \u2193", Type.head, maxLines = 1) }
            if (!wide) Pick(listOf(0, 1), b.pane, { if (it == 0) "Code" else "Output" }) { b.pane = it }
        }
        if (menu) Projects(b) { menu = false }
        else {
            Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                b.projects[b.project].orEmpty().forEach { f -> Box(Modifier.heightIn(min = 42.dp).tap(f) { b.save(); b.show(f) }.padding(horizontal = 9.dp), contentAlignment = Alignment.Center) { Say(f, if (f == b.file) Type.codeBold else Type.code, if (f == b.file) k.act else k.muted) } }
                var naming by remember(b.project) { mutableStateOf<String?>(null) }
                if (naming == null) Box(Modifier.size(42.dp).tap("New file") { naming = "" }, contentAlignment = Alignment.Center) { Say("+", Type.head, k.muted) }
                else Entry(naming!!, { naming = it }, Modifier.width(150.dp), "name.py", Type.code) { b.save(); b.addFile(naming!!); naming = null }
                if (b.file != "main.py") Link("Delete file", color = k.muted) { b.removeFile() }
            }
            @Composable fun code(m: Modifier) = Column(m) {
                key(b.project, b.file) { CodeEditor(b.code, Modifier.weight(1f).fillMaxWidth(), marksOf(b.out, b.file), if (b.trace.on) b.trace.notes() else emptyMap(), if (b.trace.on) b.trace.line else -1, onRun = ::run) }
                if (b.trace.on) TraceBar(b.trace)
                SymbolBar(b.code)
            }
            @Composable fun output(m: Modifier) = Copyable(m) { Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
                if (b.job != null) LabStatus(s.benchLab.state)
                if (b.out.empty && b.job == null) Say("Output, live curves and every variable with its shape appear here.\n\nlab.log(step, loss=loss.item()) draws a curve.\nlab.show(x) draws a tensor.\nlab.model(net, x) lists every layer.\nlab.profile(fn) times each operation.", Type.body, k.muted)
                OutcomeView(b.out)
            } }
            if (wide) Row(Modifier.weight(1f)) { code(Modifier.weight(1.3f).fillMaxHeight()); output(Modifier.weight(1f).fillMaxHeight()) }
            else if (b.pane == 0) code(Modifier.weight(1f)) else output(Modifier.weight(1f).fillMaxWidth())
            Row(Modifier.fillMaxWidth().background(k.ground).padding(horizontal = 16.dp, vertical = 8.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Act(if (b.job != null) "Stop" else if (s.useRemote) "Run on my computer" else "Run", Modifier.weight(1f)) { if (b.job != null) { b.job?.cancel(); b.job = null } else run() }
                Quiet("Trace", enabled = b.job == null) { trace() }
            }
        }
    }
}

@Composable
private fun ColumnScope.Projects(b: BenchState, close: () -> Unit) {
    val k = ink
    Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp)) {
        b.projects.keys.sorted().forEach { p -> Row(Modifier.fillMaxWidth().heightIn(min = 50.dp).tap { b.save(); b.pick(p); close() }, verticalAlignment = Alignment.CenterVertically) { Say(p, Type.body, if (p == b.project) k.act else k.text, Modifier.weight(1f), 1); Say("${b.projects[p]!!.size} ${if (b.projects[p]!!.size == 1) "file" else "files"}", Type.small, k.muted) }; Rule() }
        Say("Start something new", Type.head, modifier = Modifier.padding(top = 26.dp, bottom = 4.dp))
        BenchState.STARTERS.forEach { (n, src) -> Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).tap { b.open(if (n == "Empty") "Scratch" else n, src); close() }, verticalAlignment = Alignment.CenterVertically) { Say(n, Type.body) } }
        var sure by remember { mutableStateOf(false) }
        Spacer(Modifier.height(20.dp)); Link(if (sure) "Delete \"${b.project}\" and its files for good" else "Delete this project", color = if (sure) k.bad else k.muted) { if (sure) { b.removeProject(); close() } else sure = true }
        Spacer(Modifier.height(30.dp))
    }
}
