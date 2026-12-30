package com.lowrank.app.ui.labs

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import java.util.Random
import kotlin.math.*

// Time, graphs and actions: three places where information has to travel from step to step.

private const val STEPS = 8
/** Gate values per step for write, keep and read. */
private val GATES = listOf(
    "Latch" to listOf(List(STEPS) { if (it == 0) 1f else 0f }, List(STEPS) { 1f }, List(STEPS) { if (it == STEPS - 1) 1f else 0f }),
    "Half open" to List(3) { List(STEPS) { .5f } },
    "Never keep" to listOf(List(STEPS) { 1f }, List(STEPS) { 0f }, List(STEPS) { 1f }),
    "Keep it all" to List(3) { List(STEPS) { 1f } },
)

@Composable
fun GatesLab() {
    val k = ink; val x = remember { mutableStateListOf(1f, -1f, 0f, 1f, -1f, 1f, 0f, -1f) }
    val g = remember { mutableStateListOf(*GATES[1].second.flatten().toTypedArray()) }; var u by remember { mutableFloatStateOf(.9f) }
    fun gate(row: Int, t: Int) = g[row * STEPS + t]
    val c = FloatArray(STEPS); val h = FloatArray(STEPS); var s = 0f; var r = 0f; val slope = FloatArray(STEPS)
    for (t in 0 until STEPS) { s = gate(1, t) * s + gate(0, t) * x[t]; c[t] = s; h[t] = gate(2, t) * tanh(s); r = tanh(u * r + x[t]); slope[t] = 1 - r * r }
    // How much a small change of input t still moves the last state: a product of keep gates, or of tanh slopes and the recurrent weight.
    val cell = FloatArray(STEPS) { t -> var p = gate(0, t); for (q in t + 1 until STEPS) p *= gate(1, q); p }
    val rnn = FloatArray(STEPS) { t -> var p = slope[t]; for (q in t + 1 until STEPS) p *= u * slope[q]; p }
    val now = GATES.firstOrNull { it.second.flatten() == g.toList() }?.first ?: "Yours"
    Pick(GATES.map { it.first } + "Yours", now, { it }) { n -> GATES.firstOrNull { it.first == n }?.second?.flatten()?.forEachIndexed { i, v -> g[i] = v } }; Gap(14)
    Say("Tap an input or a gate to change it. Time runs to the right.", Type.small, k.muted); Gap(4)
    Heat(6, STEPS, Modifier.fillMaxWidth(), cell = 42.dp, scale = 1f, rowNames = listOf("input", "write", "keep", "cell", "read", "output"), describe = "An LSTM over $STEPS steps",
        mark = { i, _ -> if (i == 3) k.c else null },
        onTap = { i, t -> val row = when (i) { 1 -> 0; 2 -> 1; 4 -> 2; else -> -1 }; if (i == 0) x[t] = if (x[t] >= 1f) -1f else x[t] + 1f else if (row >= 0) g[row * STEPS + t] = if (gate(row, t) >= 1f) 0f else gate(row, t) + .5f }
    ) { i, t -> when (i) { 0 -> x[t]; 1 -> gate(0, t); 2 -> gate(1, t); 3 -> c[t]; 4 -> gate(2, t); else -> h[t] } }
    Gap(); Say("cell = keep \u00b7 cell + write \u00b7 input", Type.codeBold, k.c); Gap()
    val xs = FloatArray(STEPS) { it + 1f }
    Say("How strongly each input still moves the last state", Type.small, k.muted); Lines(listOf(Series("LSTM cell", k.c, xs, cell), Series("plain RNN", k.b, xs, rnn)), height = 150.dp, xName = "step")
    Slide("Recurrent weight of the plain RNN", u, .3f..2f, color = k.b) { u = it }
    Say("Input 1 reaches the end at ${num(cell[0] * 100)}% in the cell and ${num(rnn[0] * 100)}% in the RNN", Type.codeBold)
    Note(when {
        cell[0] == 1f && cell.drop(1).all { it == 0f } -> "A latch. The first input is stored at full strength, and nothing that follows can disturb it. A trained LSTM builds this by itself when the task rewards it."
        cell[0] == 1f -> "Nothing fades, but everything is added up. The cell holds a sum, and the first input can no longer be told apart from the rest. Close some write gates."
        gate(0, 0) == 0f -> "The first write gate is closed, so the first input never entered the cell. No later gate can bring it back."
        cell[0] == 0f -> "One keep gate at 0 erases everything before it. That is useful at the end of a sentence, and fatal in the middle of one."
        now == "Half open" -> "This is an untrained LSTM: every gate near 0.5. Half of the memory is lost at each step. That is why the forget gate should start open."
        else -> "The keep gates multiply. Every one of them below 1 costs something, and nothing else can shrink the memory."
    })
    fun list(v: List<Float>) = v.joinToString(prefix = "[", postfix = "]")
    LabCode("import torch\nx = torch.tensor(${list(x)}, requires_grad=True)\nwrite = torch.tensor(${list(g.subList(0, STEPS))})\nkeep = torch.tensor(${list(g.subList(STEPS, 2 * STEPS))})\nread = torch.tensor(${list(g.subList(2 * STEPS, 3 * STEPS))})\nc = r = torch.zeros(())\nfor t in range($STEPS):\n    c = keep[t] * c + write[t] * x[t]\n    r = torch.tanh(${num(u)} * r + x[t])\n    print(t + 1, 'cell %.3f' % c, 'output %.3f' % (read[t] * c.tanh()), 'plain RNN %.3f' % r)\nprint('influence on the last cell ', torch.autograd.grad(c, x)[0].numpy().round(3))\nprint('influence on the last RNN  ', torch.autograd.grad(r, x)[0].numpy().round(3))")
}

private val SPOTS = listOf(.10f to .30f, .30f to .10f, .30f to .52f, .46f to .30f, .60f to .66f, .76f to .46f, .76f to .90f, .92f to .68f)
private val PATHS = listOf(0 to 1, 0 to 2, 1 to 2, 1 to 3, 2 to 3, 3 to 4, 4 to 5, 4 to 6, 5 to 7, 6 to 7, 5 to 6)

@Composable
fun GraphLab() {
    val k = ink; val tm = rememberTextMeasurer(); val n = SPOTS.size
    val e = remember { mutableStateListOf(*Array(n * n) { i -> (i / n to i % n) in PATHS || (i % n to i / n) in PATHS }) }
    var src by remember { mutableIntStateOf(0) }; var depth by remember { mutableIntStateOf(1) }; var rule by remember { mutableStateOf("Mean") }; var keep by remember { mutableStateOf(false) }
    fun on(i: Int, j: Int) = i == j || e[i * n + j]
    val deg = IntArray(n) { i -> (0 until n).count { on(i, it) } }
    fun w(i: Int, j: Int) = if (!on(i, j)) 0f else when (rule) { "Mean" -> 1f / deg[i]; "GCN" -> 1 / sqrt((deg[i] * deg[j]).toFloat()); else -> 1f }
    val max = 30; val h = ArrayList<FloatArray>().apply { add(FloatArray(n) { if (it == src) 1f else 0f }) }
    repeat(max) { val p = h.last(); h.add(FloatArray(n) { i -> var a = 0f; for (j in 0 until n) a += w(i, j) * p[j]; if (keep) .8f * a + .2f * h[0][i] else a }) }
    val v = h[depth]; val top = v.max(); val near = v.count { it > 0f }
    val links = (0 until n).sumOf { i -> (0 until i).count { e[i * n + it] } }
    Say("Tap a node: its feature is 1, all others are 0.", Type.small, k.muted); Gap(4)
    Canvas(Modifier.fillMaxWidth().aspectRatio(1.5f).semantics { contentDescription = "Graph with $n nodes and $links links. Node ${src + 1} starts with 1. After $depth layers the values are ${v.joinToString { num(it) }}" }
        .pointerInput(Unit) { awaitEachGesture { val d = awaitFirstDown(); src = SPOTS.indices.minBy { (Offset(SPOTS[it].first * size.width, SPOTS[it].second * size.height) - d.position).getDistance() } } }) {
        fun at(i: Int) = Offset(SPOTS[i].first * size.width, SPOTS[i].second * size.height)
        val r = 21.dp.toPx()
        for (i in 0 until n) for (j in 0 until i) if (e[i * n + j]) drawLine(k.line, at(i), at(j), 2.dp.toPx())
        for (i in 0 until n) { val bg = k.heat(v[i] / top); drawCircle(k.ground, r + 3.dp.toPx(), at(i)); drawCircle(bg, r, at(i)); if (i == src) drawCircle(k.text, r + 2.dp.toPx(), at(i), style = Stroke(2.dp.toPx()))
            label(tm, "${i + 1}", at(i) - Offset(0f, 7.dp.toPx()), k.on(bg), Type.codeSmall, .5f, .5f); label(tm, if (v[i] >= 10) big(v[i].toDouble()) else "%.2f".format(v[i]), at(i) + Offset(0f, 6.dp.toPx()), k.on(bg), Type.codeSmall, .5f, .5f) }
    }
    Slide("Layers", depth.toFloat(), 0f..max.toFloat(), color = k.t, steps = max, show = { "${it.toInt()}" }) { depth = int(it) }
    Pick(listOf("Mean", "GCN", "Sum"), rule, { it }) { rule = it }; Toggle("Mix 20% of the start back in", keep) { keep = it }
    Say("$near of $n nodes have heard of node ${src + 1}. Largest and smallest value differ by ${num(top - v.min())}", Type.codeBold); Gap()
    val xs = FloatArray(max + 1) { it.toFloat() }
    if (rule != "Sum") { Say("Difference between the nodes", Type.small, k.muted); Lines(listOf(Series("largest minus smallest", k.t, xs, FloatArray(max + 1) { h[it].max() - h[it].min() })), height = 120.dp, marker = depth.toFloat(), xName = "layers", yRange = 0f..1f) }
    Note(when {
        rule == "Sum" -> "A plain sum multiplies the values at every layer, most of all at nodes with many neighbours. Sums can count neighbours, which a mean cannot, but a deep stack of them needs a norm."
        links == n * (n - 1) / 2 -> "Everybody is linked to everybody, so one layer is enough, and it returns the same average for all. That is attention with equal weights. Queries and keys exist to make the weights unequal."
        depth == 0 -> "Nothing has moved yet. One layer lets each node read its direct neighbours and itself."
        keep && depth > 5 -> "The start is mixed in again at every layer, so the nodes stay different however deep you go. A residual stream does this job in a transformer."
        depth > 5 && near == n && rule == "GCN" -> "The start has almost been forgotten. What is left depends only on how many neighbours a node has."
        near == n && top - v.min() >= .05f && depth > 5 -> "Everyone has heard, and with every further layer the nodes grow more alike. The one link between the villages slows it down. Go deeper."
        near == n && depth > 5 -> "**Over-smoothing.** After many averages all nodes say nearly the same, and no classifier can separate them. Now mix some of the start back in."
        near < n -> "$depth ${if (depth == 1) "layer" else "layers"}, $depth ${if (depth == 1) "step" else "steps"} along the links. A node further away cannot know anything yet, however wide the features are."
        else -> "Every node has been reached. More layers now only blur."
    })
    Gap(8); Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) { Column(Modifier.weight(1f)) { Say("One layer is one matrix product", Type.head); Say("Row i shows whom node i reads. Tap to add or cut a link.", Type.small, k.muted) } }; Gap(6)
    Heat(n, n, Modifier.fillMaxWidth(), cell = 40.dp, signed = false, scale = 1f, describe = "Weights of the links", mark = { i, _ -> if (i == src) k.t else null }, onTap = { i, j -> if (i != j) { val to = !e[i * n + j]; e[i * n + j] = to; e[j * n + i] = to } }) { i, j -> w(i, j) }
    Gap(8); Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Quiet("Link everyone") { for (i in e.indices) e[i] = i / n != i % n }; Quiet("Two villages") { for (i in e.indices) e[i] = (i / n to i % n) in PATHS || (i % n to i / n) in PATHS } }
    val pairs = (0 until n).flatMap { i -> (0 until i).filter { e[i * n + it] }.map { "($it, $i)" } }
    LabCode("import torch, lab\nA = torch.eye($n)                               # every node also reads itself\nfor i, j in [${pairs.joinToString()}]:\n    A[i, j] = A[j, i] = 1\ndeg = A.sum(1)\n${when (rule) { "Mean" -> "P = A / deg[:, None]"; "GCN" -> "P = A / (deg[:, None] * deg[None]).sqrt()"; else -> "P = A" }}\nx0 = x = torch.eye($n)[$src]\nfor layer in range($depth):\n    x = ${if (keep) ".8 * (P @ x) + .2 * x0" else "P @ x"}\n    lab.log(layer + 1, difference=(x.max() - x.min()).item())\nprint(x.numpy().round(3))\nlab.show(P, 'P')\n\n# the mean rule is attention: equal scores, with the graph as the mask\nscores = torch.zeros($n, $n).masked_fill(A == 0, float('-inf'))\nprint('same as masked attention:', torch.allclose(scores.softmax(-1), A / deg[:, None]))")
}

private const val GR = 5
private const val GC = 6
private const val START = 24
private const val GOAL = 29
private val ROOMS = listOf("Room" to "......" + "..#..." + "..#X.." + "..#..." + "S.#..G", "Cliff" to "......" + "......" + "......" + "......" + "SXXXXG")
private val DY = intArrayOf(-1, 0, 1, 0)
private val DX = intArrayOf(0, 1, 0, -1)
private const val EPISODES = 600
private const val COST = .02f

/** A tabular agent. `q` holds action values, or logits when `policy` is set. The learning rules are written out. */
class GridAgent(val policy: Boolean, seed: Long) {
    val r = Random(seed); val q = Array(GR * GC) { FloatArray(4) }; val value = FloatArray(GR * GC); val seen = BooleanArray(GR * GC); val returns = ArrayList<Float>(); var path = listOf(START)
    fun chances(s: Int) = softmax(q[s])
    fun worth(s: Int) = if (policy) value[s] else q[s].max()
    fun best(s: Int) = q[s].indices.maxBy { q[s][it] }
    private fun act(s: Int, eps: Float): Int {
        if (policy) { val p = chances(s); var u = r.nextFloat(); for (a in 0 until 3) { u -= p[a]; if (u < 0) return a }; return 3 }
        if (r.nextFloat() < eps) return r.nextInt(4)
        val m = q[s].max(); val ties = q[s].indices.filter { q[s][it] == m }; return ties[r.nextInt(ties.size)]
    }
    fun episode(map: String, eps: Float, gamma: Float, lr: Float, slip: Float) {
        var s = START; val walk = arrayListOf(START); val acts = ArrayList<Int>(); val gains = ArrayList<Float>()
        for (t in 0 until 60) {
            val a = act(s, eps); val d = if (r.nextFloat() < slip) (a + if (r.nextBoolean()) 1 else 3) % 4 else a
            var y = s / GC + DY[d]; var x = s % GC + DX[d]
            if (y !in 0 until GR || x !in 0 until GC || map[y * GC + x] == '#') { y = s / GC; x = s % GC }
            val n = y * GC + x; val end = map[n] == 'G' || map[n] == 'X'; val gain = when (map[n]) { 'G' -> 1f; 'X' -> -1f; else -> -COST }
            seen[s] = true; acts.add(a); gains.add(gain); walk.add(n)
            if (!policy) q[s][a] += lr * (gain + (if (end) 0f else gamma * q[n].max()) - q[s][a])
            s = n; if (end) break
        }
        if (policy) { var g = 0f
            for (t in acts.indices.reversed()) { val c = walk[t]; g = gains[t] + gamma * g; val better = g - value[c]; value[c] += .1f * better; val p = chances(c); for (a in 0 until 4) q[c][a] += lr * better * ((if (a == acts[t]) 1f else 0f) - p[a]) } }
        returns.add(gains.sum()); path = walk
    }
}

@Composable
fun GridLab() {
    val k = ink; val tm = rememberTextMeasurer(); var room by remember { mutableStateOf("Room") }; val map = remember { mutableStateListOf(*ROOMS[0].second.toList().toTypedArray()) }
    var how by remember { mutableStateOf("Q-learning") }; var eps by remember { mutableFloatStateOf(.1f) }; var gamma by remember { mutableFloatStateOf(.95f) }; var lr by remember { mutableFloatStateOf(.5f) }; var slip by remember { mutableFloatStateOf(0f) }
    var round by remember { mutableLongStateOf(0L) }; val agent = remember(how, round) { GridAgent(how == "REINFORCE", round) }; var tick by remember { mutableIntStateOf(0) }; var going by remember { mutableStateOf(false) }
    fun play(times: Int) { val m = map.joinToString(""); repeat(times) { if (agent.returns.size < EPISODES) agent.episode(m, eps, gamma, lr, slip) }; tick++ }
    LaunchedEffect(going, agent) { while (going) { withFrameNanos { }; play(1); if (agent.returns.size >= EPISODES) going = false } }
    Pick(ROOMS.map { it.first }, room, { it }) { r -> room = r; ROOMS.first { it.first == r }.second.forEachIndexed { i, c -> map[i] = c }; round++ }; Gap()
    Pick(listOf("Q-learning", "REINFORCE"), how, { it }) { how = it }; Gap(14)
    Canvas(Modifier.fillMaxWidth().aspectRatio(GC / GR.toFloat()).semantics { contentDescription = "Grid world after ${agent.returns.size} episodes" }
        .pointerInput(Unit) { awaitEachGesture { val d = awaitFirstDown(); val i = (d.position.y / size.height * GR).toInt().coerceIn(0, GR - 1) * GC + (d.position.x / size.width * GC).toInt().coerceIn(0, GC - 1); if (i != START && i != GOAL) map[i] = when (map[i]) { '.' -> '#'; '#' -> 'X'; else -> '.' } } }) {
        tick; val u = size.width / GC; fun mid(i: Int) = Offset((i % GC + .5f) * u, (i / GC + .5f) * u)
        for (i in 0 until GR * GC) {
            val at = Offset(i % GC * u, i / GC * u); val s = Size(u - 2, u - 2); val m = map[i]
            if (m == '#') { drawRect(k.line, at, s); continue }
            val bg = when (m) { 'G' -> k.good; 'X' -> k.bad; else -> k.signed(agent.worth(i)) }; drawRect(bg, at, s)
            if (m == 'G' || m == 'X') { label(tm, if (m == 'G') "+1" else "\u22121", mid(i), k.on(bg), Type.codeBold, .5f, .5f); continue }
            if (agent.seen[i]) { label(tm, "%.2f".format(agent.worth(i)), at + Offset(u / 2, u - 5.dp.toPx()), k.on(bg), Type.codeSmall, .5f, 1f)
                val a = agent.best(i); val p = if (agent.policy) agent.chances(i)[a] else 1f; val o = mid(i) - Offset(0f, 6.dp.toPx()); val dir = Offset(DX[a].toFloat(), DY[a].toFloat()); val side = Offset(-dir.y, dir.x); val l = u * .19f; val c = k.on(bg).copy(alpha = p.coerceIn(.3f, 1f)); val tip = o + dir * l
                drawLine(c, o - dir * l, tip, 2.dp.toPx()); drawLine(c, tip, tip - dir * (l * .7f) + side * (l * .5f), 2.dp.toPx()); drawLine(c, tip, tip - dir * (l * .7f) - side * (l * .5f), 2.dp.toPx()) }
            if (i == START) label(tm, "start", at + Offset(4.dp.toPx(), 2.dp.toPx()), k.on(bg))
        }
        if (agent.path.size > 1) { val p = Path(); agent.path.forEachIndexed { i, c -> val o = mid(c); if (i == 0) p.moveTo(o.x, o.y) else p.lineTo(o.x, o.y) }; drawPath(p, k.act.copy(alpha = .55f), style = Stroke(3.dp.toPx())) }
    }
    Gap(6); Say("Tap a cell to make it a wall, a pit, or free again. Numbers are the reward expected from there, arrows the preferred move, the line the last walk.", Type.small, k.muted); Gap()
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Act(if (going) "Pause" else "Learn", enabled = going || agent.returns.size < EPISODES) { going = !going }; Quiet("One episode") { play(1) }; Quiet("Forget") { going = false; round++ } }
    tick; val got = agent.returns; val recent = if (got.isEmpty()) 0f else got.takeLast(50).average().toFloat()
    if (got.size > 1) { Gap(); val xs = FloatArray(got.size) { it + 1f }; val ys = FloatArray(got.size) { i -> val a = maxOf(0, i - 19); var q = 0f; for (j in a..i) q += got[j]; q / (i - a + 1) }; Lines(listOf(Series("reward per episode", k.t, xs, ys)), height = 120.dp, xName = "episode") }
    if (!agent.policy) Pair2({ Slide("Random moves \u03b5", eps, 0f..1f, it) { v -> eps = v } }, { Slide("Learning rate", lr, .05f..1f, it) { v -> lr = v } }) else Slide("Learning rate", lr, .05f..2f) { lr = it }
    Pair2({ Slide("Discount \u03b3", gamma, .3f..1f, it) { v -> gamma = v } }, { Slide("Slippery floor", slip, 0f..0.4f, it, show = { "${(it * 100).toInt()}%" }) { v -> slip = v } })
    Note(when {
        got.isEmpty() -> "The agent knows nothing: not where the goal is, not even that there is one. Play single episodes first and look for the first cell that changes its value."
        got.size > 100 && recent < -1f -> "It has learned to **hide**. Falling costs 1, walking about for 60 steps costs only slightly more, and it has stopped trying anything else. A policy gradient cannot learn from what it no longer samples."
        got.size < 15 -> if (agent.policy) "REINFORCE waits for the end of an episode. Then every move on the way is made more likely, or less, by how much better than expected it ended." else "Value appears next to the reward first. Each cell learns only from the next one, so the news walks back one cell per visit."
        slip > .15f -> "The floor sometimes sends you sideways. Look at the arrows next to the pits: many now point away from the edge, although the direct way is shorter."
        gamma < .7f && !agent.policy -> "With \u03b3 = ${num(gamma)} a reward ten steps away counts ${num(gamma.pow(10))}. Far from the goal, only the cost of walking is left to see."
        agent.policy -> "Pale arrows are undecided. This method never stores what a move is worth, only how likely it is, and that is the method that also scales to language models."
        eps > .5f -> "It knows the way and still walks at random, because you force it to. The values improve, the reward does not."
        else -> "The reward spread backwards from the goal, one cell at a time. Change the walls now and watch how long the old habits last."
    })
    val rows = List(GR) { r -> "'" + (0 until GC).joinToString("") { val c = map[r * GC + it]; if (c == 'S') "." else c.toString() } + "'" }
    LabCode("import torch, lab\ntorch.manual_seed(0)\ngrid = [${rows.joinToString()}]\nmoves = [(-1, 0), (0, 1), (1, 0), (0, -1)]\ngamma, lr, slip = ${num(gamma)}, ${num(lr)}, ${num(slip)}\nrand = lambda: torch.rand(()).item()\n\ndef step(s, a):\n    if rand() < slip: a = (a + (1 if rand() < .5 else 3)) % 4\n    y, x = s // $GC + moves[a][0], s % $GC + moves[a][1]\n    if not (0 <= y < $GR and 0 <= x < $GC) or grid[y][x] == '#': y, x = s // $GC, s % $GC\n    c = grid[y][x]\n    return y * $GC + x, {'G': 1., 'X': -1.}.get(c, -$COST), c in 'GX'\n\n" +
        (if (agent.policy) "logits = torch.zeros(${GR * GC}, 4, requires_grad=True)\nbase = torch.zeros(${GR * GC})\nopt = torch.optim.SGD([logits], lr=lr)\nfor episode in range(150):\n    s, seen, acts, rewards = $START, [], [], []\n    while len(acts) < 60:\n        a = torch.multinomial(logits[s].softmax(-1), 1).item()\n        n, r, end = step(s, a)\n        seen.append(s); acts.append(a); rewards.append(r); s = n\n        if end: break\n    g, better = 0., []\n    for s, r in zip(reversed(seen), reversed(rewards)):\n        g = r + gamma * g\n        better.append(g - base[s].item()); base[s] += .1 * better[-1]\n    better = torch.tensor(better[::-1])\n    logp = logits[seen].log_softmax(-1)[range(len(acts)), acts]\n    opt.zero_grad(); (-(better * logp).sum()).backward(); opt.step()\n    lab.log(episode, reward=sum(rewards))\nbest = logits.argmax(1)\n"
        else "Q = torch.zeros(${GR * GC}, 4)\nfor episode in range(150):\n    s, total = $START, 0.\n    for t in range(60):\n        a = int(rand() * 4) if rand() < ${num(eps)} else (Q[s] + 1e-6 * torch.rand(4)).argmax().item()\n        n, r, end = step(s, a)\n        target = r + (0. if end else gamma * Q[n].max().item())\n        Q[s, a] += lr * (target - Q[s, a])                 # move towards what the next cell promises\n        s, total = n, total + r\n        if end: break\n    lab.log(episode, reward=total)\nbest = Q.argmax(1)\n") +
        "for y in range($GR):\n    print(' '.join(grid[y][x] if grid[y][x] != '.' else '^>v<'[best[y * $GC + x]] for x in range($GC)))")
}
