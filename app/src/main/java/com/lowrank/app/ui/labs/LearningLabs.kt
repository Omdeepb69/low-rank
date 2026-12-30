package com.lowrank.app.ui.labs

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import java.util.Random
import kotlin.math.*

private class GNode(val name: String, val op: String, val ins: List<Int>, val x: Float, val y: Float, val local: (FloatArray) -> FloatArray, val f: (FloatArray) -> Float)
private fun leaf(n: String, x: Float, y: Float) = GNode(n, "", emptyList(), x, y, { floatArrayOf() }, { 0f })

@Composable
fun AutogradLab() {
    val k = ink; val tm = rememberTextMeasurer(); var which by remember { mutableStateOf("One neuron") }
    val g = remember(which) { val mul = { a: FloatArray -> floatArrayOf(a[1], a[0]) }; if (which == "One neuron") listOf(
        leaf("w", .08f, .12f), leaf("x", .08f, .42f), leaf("b", .08f, .70f), leaf("y", .38f, .92f),
        GNode("u", "w\u00b7x", listOf(0, 1), .34f, .26f, mul) { it[0] * it[1] }, GNode("p", "u+b", listOf(4, 2), .56f, .44f, { floatArrayOf(1f, 1f) }) { it[0] + it[1] },
        GNode("e", "p\u2212y", listOf(5, 3), .74f, .64f, { floatArrayOf(1f, -1f) }) { it[0] - it[1] }, GNode("L", "e\u00b2", listOf(6), .92f, .40f, { floatArrayOf(2 * it[0]) }) { it[0] * it[0] })
    else listOf(leaf("a", .08f, .25f), leaf("b", .08f, .75f), GNode("s", "a+b", listOf(0, 1), .42f, .2f, { floatArrayOf(1f, 1f) }) { it[0] + it[1] }, GNode("m", "a\u00b7b", listOf(0, 1), .42f, .8f, mul) { it[0] * it[1] }, GNode("L", "s\u00b7m", listOf(2, 3), .86f, .5f, mul) { it[0] * it[1] }) }
    val leaves = g.indices.filter { g[it].ins.isEmpty() }
    val vals = remember(which) { mutableStateListOf(*(if (which == "One neuron") arrayOf(1.5f, 2f, -.5f, 1f) else arrayOf(2f, 3f))) }
    var back by remember(which) { mutableIntStateOf(0) }
    val v = FloatArray(g.size); g.forEachIndexed { i, n -> v[i] = if (n.ins.isEmpty()) vals[leaves.indexOf(i)] else n.f(FloatArray(n.ins.size) { v[n.ins[it]] }) }
    val grad = FloatArray(g.size); grad[g.size - 1] = 1f; val order = g.indices.filter { g[it].ins.isNotEmpty() }.reversed()
    order.take(back).forEach { i -> val l = g[i].local(FloatArray(g[i].ins.size) { v[g[i].ins[it]] }); g[i].ins.forEachIndexed { q, s -> grad[s] += grad[i] * l[q] } }
    val reached = HashSet<Int>().apply { if (back > 0) add(g.size - 1); order.take(back).forEach { addAll(g[it].ins) } }
    Pick(listOf("One neuron", "A value used twice"), which, { it }) { which = it }; Gap()
    Canvas(Modifier.fillMaxWidth().height(290.dp)) {
        fun at(i: Int) = Offset(g[i].x * size.width, g[i].y * size.height)
        g.forEachIndexed { i, n -> n.ins.forEach { s -> val on = order.take(back).contains(i); drawLine(if (on) k.t else k.line, at(s), at(i), (if (on) 3 else 1.5f.toInt() + 1).dp.toPx()) } }
        g.forEachIndexed { i, n ->
            val o = at(i); val w = 62.dp.toPx(); val h = 50.dp.toPx(); val x = (o.x - w / 2).coerceIn(0f, size.width - w)
            drawRect(k.raised, Offset(x, o.y - h / 2), Size(w, h)); drawRect(if (i in reached) k.t else if (n.ins.isEmpty()) k.b else k.line, Offset(x, o.y - h / 2), Size(w, h), style = Stroke(1.5.dp.toPx()))
            label(tm, if (n.op.isEmpty()) n.name else "${n.name}=${n.op}", Offset(x + w / 2, o.y - 15.dp.toPx()), k.muted, Type.codeSmall, .5f, .5f)
            label(tm, num(v[i]), Offset(x + w / 2, o.y), k.text, Type.codeBold, .5f, .5f)
            if (i in reached) label(tm, "grad ${num(grad[i])}", Offset(x + w / 2, o.y + 16.dp.toPx()), k.t, Type.codeSmall, .5f, .5f)
        }
    }
    Gap(8)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Act(if (back < order.size) (if (back == 0) "Go backwards" else "One node back") else "Clear gradients") { back = if (back < order.size) back + 1 else 0 }
        if (which == "One neuron" && back == order.size) Quiet("Step w and b") { vals[0] -= .05f * grad[0]; vals[2] -= .05f * grad[2]; back = 0 }
    }
    val cur = order.getOrNull(back - 1)
    Note(when { back == 0 -> "Values are computed left to right. The last one is the loss, ${num(v.last())}. Now ask how much each input is to blame."
        which != "One neuron" && back == order.size -> "`a` fed two nodes, so it receives two gradients, and they **add up**. That is why `.grad` accumulates, and why you call `zero_grad()`."
        cur != null -> "Node `${g[cur].name}` receives ${num(grad[cur])} and multiplies it by its own local slope for each input. It knows nothing about the rest of the graph."
        else -> "" })
    leaves.chunked(2).forEach { pair -> Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) { pair.forEach { i -> val q = leaves.indexOf(i); Slide(g[i].name, vals[q], -3f..3f, Modifier.weight(1f), k.b, show = ::num) { vals[q] = (it * 20).roundToInt() / 20f } } } }
    LabCode(if (which == "One neuron") "import torch\nw = torch.tensor(${vals[0]}, requires_grad=True)\nx = torch.tensor(${vals[1]}, requires_grad=True)\nb = torch.tensor(${vals[2]}, requires_grad=True)\ny = torch.tensor(${vals[3]}, requires_grad=True)\nL = (w * x + b - y) ** 2\nL.backward()\nprint('loss', L.item())\nfor n, t in dict(w=w, x=x, b=b, y=y).items():\n    print(n, t.grad.item())"
        else "import torch\na = torch.tensor(${vals[0]}, requires_grad=True)\nb = torch.tensor(${vals[1]}, requires_grad=True)\nL = (a + b) * (a * b)\nL.backward()\nprint(L.item(), a.grad.item(), b.grad.item())\nprint('by hand', (2 * a * b + b ** 2).item())")
}

class Act1(val name: String, val f: (Float) -> Float, val d: (Float) -> Float, val note: String, val py: String)
private val NO_ACT = Act1("None", { it }, { 1f }, "", "")
val ACTS = listOf(
    Act1("ReLU", { max(0f, it) }, { if (it > 0) 1f else 0f }, "Slope 1 or 0. It passes gradients untouched or not at all. A unit that is negative for every example never learns again.", "F.relu"),
    Act1("GELU", { x -> x * .5f * (1 + erf(x / 1.4142135f)) }, { x -> .5f * (1 + erf(x / 1.4142135f)) + x * exp(-x * x / 2) / 2.5066283f }, "Smooth, slightly negative left of zero. The usual choice in transformers before gated units.", "F.gelu"),
    Act1("SiLU", { x -> x / (1 + exp(-x)) }, { x -> val s = 1 / (1 + exp(-x)); s + x * s * (1 - s) }, "x times its own sigmoid: a value that gates itself. With a second linear layer as the gate it becomes SwiGLU.", "F.silu"),
    Act1("Tanh", { tanh(it) }, { 1 - tanh(it).pow(2) }, "Centred on zero, but flat at both ends. The slope is below 1 everywhere except at 0, so deep stacks shrink gradients.", "torch.tanh"),
    Act1("Sigmoid", { 1 / (1 + exp(-it)) }, { val s = 1 / (1 + exp(-it)); s * (1 - s) }, "The slope is never above 0.25. Ten layers multiply gradients by at most a millionth. Today it is used for gates and probabilities only.", "torch.sigmoid"),
    Act1("Leaky", { if (it > 0) it else .1f * it }, { if (it > 0) 1f else .1f }, "A small slope on the left keeps every unit alive.", "lambda x: F.leaky_relu(x, 0.1)"),
)
fun erf(x: Float): Float { val t = 1 / (1 + .3275911f * abs(x)); val y = 1 - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - .284496736f) * t + .254829592f) * t * exp(-x * x); return if (x >= 0) y else -y }

@Composable
fun ActivationLab() {
    val k = ink; var a by remember { mutableStateOf(ACTS[0]) }; var x by remember { mutableFloatStateOf(1f) }; var depth by remember { mutableIntStateOf(10) }
    val xs = remember { FloatArray(161) { -4f + it * .05f } }
    Pick(ACTS, a, { it.name }) { a = it }; Gap(14)
    Lines(listOf(Series("output", k.b, xs, FloatArray(161) { a.f(xs[it]) }), Series("slope", k.t, xs, FloatArray(161) { a.d(xs[it]) })), marker = x, yRange = -1.2f..3f, height = 210.dp)
    Slide("Input", x, -4f..4f, show = ::num) { x = it }
    Row { Say("output ${num(a.f(x))}", Type.codeBold, k.b, Modifier.weight(1f)); Say("slope ${num(a.d(x))}", Type.codeBold, k.t, Modifier.weight(1f)) }
    Slide("Layers in a row at this input", depth.toFloat(), 1f..40f, steps = 39, show = { "${it.toInt()}" }) { depth = int(it) }
    Say("The slopes multiply to ${num(a.d(x).pow(depth))}", Type.codeBold); Note(a.note)
    LabCode("import torch, torch.nn.functional as F, lab\nf = ${a.py}\nx = torch.linspace(-4, 4, 81, requires_grad=True)\ny = f(x)\nslope, = torch.autograd.grad(y.sum(), x)\nfor i in range(81):\n    lab.log(x[i].item(), output=y[i].item(), slope=slope[i].item())")
}

@Composable
fun LossLab() {
    val k = ink; var z by remember { mutableFloatStateOf(-2f) }; var grad by remember { mutableStateOf(false) }
    val xs = remember { FloatArray(121) { -6f + it * .1f } }; fun s(x: Float) = 1 / (1 + exp(-x))
    val fs = listOf<Triple<String, (Float) -> Float, (Float) -> Float>>(Triple("cross-entropy", { ln(1 + exp(-it)) }, { s(it) - 1 }), Triple("squared error", { (s(it) - 1).pow(2) }, { 2 * (s(it) - 1) * s(it) * (1 - s(it)) }), Triple("hinge", { max(0f, 1 - it) }, { if (it < 1) -1f else 0f }))
    Say("The right answer is class 1. The network outputs a logit: how much it believes in class 1.", Type.body); Gap()
    Pick(listOf(false, true), grad, { if (it) "Gradient" else "Loss" }) { grad = it }; Gap()
    Lines(fs.mapIndexed { i, (n, f, d) -> Series(n, k.series[i], xs, FloatArray(121) { if (grad) d(xs[it]) else f(xs[it]) }) }, marker = z, height = 210.dp, xName = "logit")
    Slide("Logit", z, -6f..6f, show = ::num) { z = it }
    Say("probability of the right class ${num(s(z))}", Type.codeBold); fs.forEachIndexed { i, (n, f, d) -> Say("$n: loss ${num(f(z))}, pull ${num(d(z))}", Type.code, k.series[i]) }
    Note(if (z < -3) "The network is confidently wrong. Cross-entropy pulls with nearly full force. Squared error on the probability has almost no slope here, so the worst mistakes are corrected the slowest." else if (z > 2) "Already right. Hinge stops caring beyond 1. Cross-entropy keeps a small pull, so logits go on growing." else "Drag the logit far to the left and compare the pulls.")
    LabCode("import torch, torch.nn.functional as F\nz = torch.tensor(${"%.2f".format(java.util.Locale.US, z)}, requires_grad=True)\ny = torch.tensor(1.)\nfor name, L in [('cross-entropy', F.binary_cross_entropy_with_logits(z, y)),\n                ('squared error', (torch.sigmoid(z) - y) ** 2),\n                ('hinge', F.relu(1 - z))]:\n    g, = torch.autograd.grad(L, z)\n    print(f'{name:14} loss {L.item():.4f}  gradient {g.item():+.4f}')")
}

private class Land(val name: String, val f: (Float, Float) -> Float, val g: (Float, Float) -> Pair<Float, Float>, val start: Pair<Float, Float>, val note: String, val py: String)
@Composable
fun OptimizerLab() {
    val k = ink
    val lands = remember { listOf(
        Land("Valley", { x, y -> .5f * x * x + 10 * y * y }, { x, y -> x to 20 * y }, -1.8f to .9f, "The walls are 20 times steeper than the floor. Plain SGD must keep its step below 2/20 or it bounces out, so along the floor it crawls. Momentum averages the bouncing away. Adam rescales each axis.", "0.5 * p[0]**2 + 10 * p[1]**2"),
        Land("Saddle", { x, y -> .5f * x * x - .5f * y * y + .1f * y.pow(4) }, { x, y -> x to -y + .4f * y.pow(3) }, -1.7f to .02f, "Near the saddle the gradient almost vanishes. Methods that rescale it leave quickly. Plain SGD waits.", "0.5 * p[0]**2 - 0.5 * p[1]**2 + 0.1 * p[1]**4"),
        Land("Curved", { x, y -> (1 - x).pow(2) * .3f + 3 * (y - x * x * .5f).pow(2) }, { x, y -> val r = y - x * x * .5f; -.6f * (1 - x) - 6 * r * x to 6 * r }, -1.7f to -.6f, "The valley bends, so yesterday's direction is slightly wrong today. Watch momentum overshoot.", "0.3 * (1 - p[0])**2 + 3 * (p[1] - 0.5 * p[0]**2)**2"),
    ) }
    var l by remember { mutableStateOf(lands[0]) }; var lr by remember { mutableFloatStateOf(-1.3f) }; var beta by remember { mutableFloatStateOf(.9f) }; var step by remember { mutableIntStateOf(40) }
    val rate = 10f.pow(lr); val names = listOf("SGD", "Momentum", "RMSProp", "Adam"); val colors = listOf(k.t, k.b, k.c, k.h)
    val paths = remember(l, lr, beta) { List(4) { m -> val p = ArrayList<Offset>(); var x = l.start.first; var y = l.start.second; var mx = 0f; var my = 0f; var vx = 0f; var vy = 0f; p.add(Offset(x, y))
        for (t in 1..150) { val (gx, gy) = l.g(x, y); when (m) {
            0 -> { x -= rate * gx; y -= rate * gy }
            1 -> { mx = beta * mx + gx; my = beta * my + gy; x -= rate * mx; y -= rate * my }
            2 -> { vx = .99f * vx + .01f * gx * gx; vy = .99f * vy + .01f * gy * gy; x -= rate * gx / (sqrt(vx) + 1e-8f); y -= rate * gy / (sqrt(vy) + 1e-8f) }
            else -> { mx = beta * mx + (1 - beta) * gx; my = beta * my + (1 - beta) * gy; vx = .999f * vx + .001f * gx * gx; vy = .999f * vy + .001f * gy * gy; val a = 1 - beta.pow(t); val b = 1 - .999f.pow(t); x -= rate * (mx / a) / (sqrt(vx / b) + 1e-8f); y -= rate * (my / a) / (sqrt(vy / b) + 1e-8f) } }
            if (!x.isFinite() || !y.isFinite()) { x = 1e6f; y = 1e6f }; p.add(Offset(x, y)) }; p } }
    val field = remember(l, k) { val a = Array(34) { j -> FloatArray(48) { i -> ln(1 + l.f(-2 + 4 * (i + .5f) / 48, -1.4f + 2.8f * (j + .5f) / 34) + if (l.name == "Saddle") .7f else 0f) } }; val lo = a.minOf { it.min() }; val hi = a.maxOf { it.max() }; Array(34) { j -> FloatArray(48) { (a[j][it] - lo) / (hi - lo) } } }
    Pick(lands, l, { it.name }) { l = it }; Gap(14)
    Canvas(Modifier.fillMaxWidth().aspectRatio(1.42f)) {
        val w = size.width / 48; val h = size.height / 34
        for (j in 0 until 34) for (i in 0 until 48) drawRect(androidx.compose.ui.graphics.lerp(k.raised, k.line, (floor(field[j][i] * 9) / 9)), Offset(i * w, j * h), Size(w + 1, h + 1))
        fun at(o: Offset) = Offset(((o.x + 2) / 4 * size.width).coerceIn(-50f, size.width + 50), ((o.y + 1.4f) / 2.8f * size.height).coerceIn(-50f, size.height + 50))
        paths.forEachIndexed { m, p -> val q = Path(); p.take(step + 1).forEachIndexed { i, o -> val a = at(o); if (i == 0) q.moveTo(a.x, a.y) else q.lineTo(a.x, a.y) }; drawPath(q, colors[m], style = Stroke(2.dp.toPx())); drawCircle(k.ground, 6.dp.toPx(), at(p[step])); drawCircle(colors[m], 4.5.dp.toPx(), at(p[step])) }
    }
    Gap(8); FlowRow(horizontalArrangement = Arrangement.spacedBy(16.dp)) { names.forEachIndexed { m, n -> val o = paths[m][step]; val f = l.f(o.x, o.y); Say("$n ${if (!f.isFinite() || f > 1e4) "diverged" else num(f)}", Type.codeBold, colors[m]) } }
    Slide("Step", step.toFloat(), 0f..150f, steps = 150, show = { "${it.toInt()}" }) { step = int(it) }
    Pair2({ Slide("Learning rate", lr, -3f..0f, it, show = { num(10f.pow(it)) }) { v -> lr = v } }, { Slide("Momentum \u03b2", beta, 0f..0.98f, it) { v -> beta = v } })
    Note(l.note)
    LabCode("import torch, lab\nf = lambda p: ${l.py}\ndef race(opt):\n    p = torch.tensor([${l.start.first}, ${l.start.second}], requires_grad=True)\n    make = dict(sgd=lambda: torch.optim.SGD([p], lr=${num(rate)}), momentum=lambda: torch.optim.SGD([p], lr=${num(rate)}, momentum=${num(beta)}),\n                rmsprop=lambda: torch.optim.RMSprop([p], lr=${num(rate)}), adam=lambda: torch.optim.Adam([p], lr=${num(rate)}, betas=(${num(beta)}, 0.999)))\n    o = make[opt]()\n    curve = []\n    for _ in range($step):\n        o.zero_grad(); L = f(p); L.backward(); o.step(); curve.append(L.item())\n    return curve\nlab.sweep(race, opt=['sgd', 'momentum', 'rmsprop', 'adam'])")
}

@Composable
fun ScheduleLab() {
    val k = ink; var kind by remember { mutableStateOf("Cosine") }; var warm by remember { mutableFloatStateOf(.1f) }; var peak by remember { mutableFloatStateOf(-.3f) }
    val N = 300; fun lr(t: Int, kd: String): Float { val w = (warm * N).toInt(); val p = 10f.pow(peak); if (t < w) return p * (t + 1) / w; val u = (t - w).toFloat() / max(1, N - w); return p * when (kd) { "Cosine" -> .5f * (1 + cos(PI.toFloat() * u)); "Linear" -> 1 - u; "Steps" -> if (u < .5f) 1f else if (u < .8f) .1f else .01f; else -> 1f } }
    fun sim(kd: String): FloatArray { val r = Random(3); val h = floatArrayOf(1f, .25f, .05f, 3f); val w = floatArrayOf(2f, 2f, 2f, 2f); return FloatArray(N) { t -> val e = lr(t, kd); for (i in 0..3) w[i] = (w[i] - e * (h[i] * w[i] + .6f * gaussian(r) * sqrt(h[i]))).coerceIn(-1e4f, 1e4f); (0..3).sumOf { (.5f * h[it] * w[it] * w[it]).toDouble() }.toFloat() } }
    fun smooth(a: FloatArray) = FloatArray(a.size) { i -> val s = max(0, i - 12); (s..i).map { a[it] }.average().toFloat() }
    val xs = FloatArray(N) { it.toFloat() }; val a = remember(kind, warm, peak) { smooth(sim(kind)) }; val b = remember(warm, peak) { smooth(sim("Constant")) }
    Pick(listOf("Cosine", "Linear", "Steps", "Constant"), kind, { it }) { kind = it }; Gap()
    Say("Learning rate", Type.small, k.muted); Lines(listOf(Series(kind, k.t, xs, FloatArray(N) { lr(it, kind) })), height = 120.dp)
    Say("Loss on a noisy quadratic bowl", Type.small, k.muted); Lines(listOf(Series(kind.lowercase(), k.t, xs, a)) + if (kind == "Constant") emptyList() else listOf(Series("constant rate", k.b, xs, b)), height = 170.dp, log = true, xName = "step")
    Pair2({ Slide("Warmup", warm, 0f..0.4f, it, steps = 20, show = { "${(it * 100).toInt()}% of steps" }) { v -> warm = v } }, { Slide("Peak rate", peak, -2.5f..0.1f, it, show = { num(10f.pow(it)) }) { v -> peak = v } })
    Note(if (10f.pow(peak) > .67f) "The steepest direction here has curvature 3, so anything above 2/3 diverges. Warmup only delays it." else "A constant rate stops improving at a floor set by noise times rate. Lowering the rate at the end lowers the floor. That final drop is most of what a schedule buys.")
    LabCode("import math, torch, lab\nN, peak, warm = 300, ${num(10f.pow(peak))}, ${(warm * N).toInt()}\ndef rate(t):\n    if t < warm: return (t + 1) / warm\n    u = (t - warm) / max(1, N - warm)\n    return ${when (kind) { "Cosine" -> "0.5 * (1 + math.cos(math.pi * u))"; "Linear" -> "1 - u"; "Steps" -> "1 if u < .5 else .1 if u < .8 else .01"; else -> "1" }}\nw = torch.nn.Parameter(torch.full((4,), 2.)); h = torch.tensor([1, .25, .05, 3])\nopt = torch.optim.SGD([w], lr=peak)\nsched = torch.optim.lr_scheduler.LambdaLR(opt, rate)\nfor t in range(N):\n    loss = (0.5 * h * w ** 2).sum()\n    opt.zero_grad(); loss.backward(); w.grad += .6 * h.sqrt() * torch.randn(4); opt.step(); sched.step()\n    if t % 5 == 0: lab.log(t, loss=loss.item(), rate=opt.param_groups[0]['lr'])")
}

@Composable
fun GradFlowLab() {
    val k = ink; var depth by remember { mutableIntStateOf(20) }; var gain by remember { mutableFloatStateOf(1f) }; var act by remember { mutableStateOf(ACTS[3]) }; var res by remember { mutableStateOf(false) }; var norm by remember { mutableStateOf(false) }
    val W = 40
    val (sig, gr) = remember(depth, gain, act, res, norm) {
        val r = Random(0); val B = 12; var x = Array(B) { FloatArray(W) { gaussian(r) } }; val s0 = gain / sqrt(W.toFloat())
        val ws = ArrayList<Array<FloatArray>>(); val zs = ArrayList<Array<FloatArray>>(); val ys = ArrayList<Array<FloatArray>>(); val rs = ArrayList<FloatArray>(); val sig = FloatArray(depth + 1)
        fun std(a: Array<FloatArray>): Float { var q = 0.0; a.forEach { b -> b.forEach { q += it * it } }; return sqrt(q / (a.size * W)).toFloat() }
        sig[0] = std(x)
        for (l in 0 until depth) { val w = Array(W) { FloatArray(W) { gaussian(r) * s0 } }; ws.add(w)
            val rms = FloatArray(B) { b -> if (norm) sqrt(x[b].sumOf { (it * it).toDouble() } / W).toFloat() + 1e-20f else 1f }; rs.add(rms); val y = Array(B) { b -> FloatArray(W) { x[b][it] / rms[b] } }; ys.add(y)
            val z = Array(B) { b -> FloatArray(W) { j -> var a = 0f; for (i in 0 until W) a += w[j][i] * y[b][i]; a } }; zs.add(z)
            x = Array(B) { b -> FloatArray(W) { j -> act.f(z[b][j]) + if (res) x[b][j] else 0f } }; sig[l + 1] = std(x) }
        var g = Array(B) { FloatArray(W) { gaussian(r) } }; val gr = FloatArray(depth + 1); gr[depth] = std(g)
        for (l in depth - 1 downTo 0) { val w = ws[l]; g = Array(B) { b -> val h = FloatArray(W) { g[b][it] * act.d(zs[l][b][it]) }; val u = FloatArray(W) { i -> var a = 0f; for (j in 0 until W) a += w[j][i] * h[j]; a }
            val y = ys[l][b]; val dot = if (norm) (0 until W).sumOf { (u[it] * y[it]).toDouble() }.toFloat() / W else 0f; FloatArray(W) { (u[it] - y[it] * dot) / rs[l][b] + if (res) g[b][it] else 0f } }; gr[l] = std(g) }
        sig to gr }
    val xs = FloatArray(depth + 1) { it.toFloat() }; fun c(a: FloatArray) = FloatArray(a.size) { a[it].coerceIn(1e-10f, 1e10f) }
    Lines(listOf(Series("signal going forward", k.b, xs, c(sig)), Series("gradient coming back", k.t, xs, c(gr))), log = true, height = 210.dp, xName = "layer")
    Gap(8); Pick(listOf(ACTS[3], ACTS[0], ACTS[1], ACTS[4]), act, { it.name }) { act = it }
    Pair2({ Slide("Layers", depth.toFloat(), 2f..50f, it, steps = 48, show = { "${it.toInt()}" }) { v -> depth = int(v) } }, { Slide("Weight gain", gain, .3f..2.5f, it) { v -> gain = v } })
    Row(horizontalArrangement = Arrangement.spacedBy(22.dp)) { Toggle("Residual", res) { res = it }; Toggle("Normalise input", norm) { norm = it } }
    val ratio = gr[0] / gr[depth]
    Note(when { ratio < 1e-3 -> "The gradient reaches the first layer ${big((1 / max(ratio, 1e-12f)).toDouble())} times smaller than it started. Those layers will hardly learn."
        ratio > 1e3 -> "The gradient grows ${big(ratio.toDouble())} times on its way back. The first step will throw the early layers far away."
        else -> "First and last layer receive gradients of similar size. ${if (act.name == "ReLU" && !res) "For ReLU this happens near a gain of 1.41, the factor in Kaiming initialisation, because half of the signal is cut away." else if (res && norm) "Residual plus normalisation keeps this true for almost any gain. That is why transformers can be deep." else ""}" })
    LabCode("import torch, torch.nn.functional as F, lab\nD, W = $depth, 40\nf = ${act.py}\nws = [torch.randn(W, W) * ${num(gain)} / W ** 0.5 for _ in range(D)]\nx = torch.randn(12, W, requires_grad=True); h = x; hs = [h]\nfor w in ws:\n    y = ${if (norm) "h / h.pow(2).mean(-1, keepdim=True).sqrt()" else "h"}\n    h = ${if (res) "h + " else ""}f(y @ w.T); h.retain_grad(); hs.append(h)\nh.backward(torch.randn_like(h))\nfor i, h in enumerate(hs):\n    lab.log(i, signal=h.std().log10().item(), gradient=h.grad.std().log10().item())\nprint('values are powers of ten')")
}

@Composable
fun NormLab() {
    val k = ink; var kind by remember { mutableStateOf("Layer") }; var sel by remember { mutableStateOf(Triple(1, 1, 2)) }; val B = 3; val C = 4; val T = 5
    fun same(b: Int, c: Int, t: Int) = when (kind) { "Batch" -> c == sel.second; "Layer", "RMS" -> b == sel.first && t == sel.third; "Instance" -> b == sel.first && c == sel.second; else -> b == sel.first && c / 2 == sel.second / 2 }
    val x = remember { val r = Random(2); Array(B) { b -> Array(C) { c -> FloatArray(T) { gaussian(r) * (1 + c * .6f) + (b - 1) * 2 + c * .5f } } } }
    val group = buildList { for (b in 0 until B) for (c in 0 until C) for (t in 0 until T) if (same(b, c, t)) add(x[b][c][t]) }
    val mean = group.average().toFloat(); val sd = sqrt(group.sumOf { ((it - mean) * (it - mean)).toDouble() } / group.size).toFloat(); val rms = sqrt(group.sumOf { (it * it).toDouble() } / group.size).toFloat(); val v = x[sel.first][sel.second][sel.third]
    Pick(listOf("Batch", "Layer", "Instance", "Group", "RMS"), kind, { it }) { kind = it }; Gap(14)
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) { for (b in 0 until B) Column(Modifier.weight(1f)) { Say("example $b", Type.codeSmall, k.b); Gap(4); Heat(C, T, Modifier.fillMaxWidth(), cell = 40.dp, maxCell = 40.dp, scale = 6f, values = false, mark = { c, t -> if (Triple(b, c, t) == sel) k.text else if (same(b, c, t)) k.t else null }, onTap = { c, t -> sel = Triple(b, c, t) }) { c, t -> x[b][c][t] } } }
    Gap(6); Row { Say("rows are channels ", Type.small, k.c); Say(" columns are time", Type.small, k.t) }; Gap()
    Say("${group.size} cells share one ${if (kind == "RMS") "root mean square" else "mean and spread"}", Type.codeBold); Say(if (kind == "RMS") "${num(v)} / ${num(rms)} = ${num(v / rms)}" else "(${num(v)} \u2212 ${num(mean)}) / ${num(sd)} = ${num((v - mean) / sd)}", Type.codeBold, k.t)
    Note(when (kind) { "Batch" -> "One channel over the whole batch and all positions. Your result depends on who else is in the batch, so evaluation has to use stored running averages."
        "Layer" -> "One position of one example, over its channels. Nothing depends on other examples or on other positions, which is why sequence models use it."
        "Instance" -> "One channel of one example. It removes the contrast of that example, which is useful for style transfer."
        "Group" -> "Channels in groups of 2, within one example. It works with tiny batches, for example in detection."
        else -> "Like layer norm but without subtracting the mean. That saves work and performs just as well in large language models." })
    LabCode("import torch, torch.nn as nn\nx = torch.randn($B, $C, $T) * 2 + 1       # (B, C, T)\n${when (kind) { "Batch" -> "y = nn.BatchNorm1d($C, affine=False)(x)\nprint('mean over B and T:', y.mean((0, 2)))"; "Layer" -> "y = nn.LayerNorm($C, elementwise_affine=False)(x.transpose(1, 2)).transpose(1, 2)\nprint('mean over C:', y.mean(1))"; "Instance" -> "y = nn.InstanceNorm1d($C)(x)\nprint('mean over T:', y.mean(2))"; "Group" -> "y = nn.GroupNorm(2, $C, affine=False)(x)\nprint('mean over a group:', y.view($B, 2, -1).mean(-1))"; else -> "y = nn.RMSNorm($C, elementwise_affine=False)(x.transpose(1, 2)).transpose(1, 2)\nprint('mean square over C:', y.pow(2).mean(1))" }}")
}

/** A small multilayer network with manual backpropagation, fast enough to train inside a frame. */
private class Mlp(val sizes: List<Int>, val act: Act1, seed: Long) {
    val r = Random(seed); val w = List(sizes.size - 1) { l -> Array(sizes[l + 1]) { FloatArray(sizes[l] + 1) { i -> if (i == sizes[l]) 0f else gaussian(r) * (if (act.name == "ReLU") 1.4f else 1f) / sqrt(sizes[l].toFloat()) } } }
    val m = w.map { a -> Array(a.size) { FloatArray(a[0].size) } }; val z = sizes.drop(1).map { FloatArray(it) }; val a = sizes.map { FloatArray(it) }
    fun forward(x: Float, y: Float): Float { a[0][0] = x; a[0][1] = y; for (l in w.indices) { val inp = a[l]; for (j in w[l].indices) { val q = w[l][j]; var s = q[inp.size]; for (i in inp.indices) s += q[i] * inp[i]; z[l][j] = s; a[l + 1][j] = if (l == w.size - 1) s else act.f(s) } }; return z.last()[0] }
    fun step(xs: Array<FloatArray>, ys: IntArray, idx: IntRange, lr: Float, wd: Float): Float {
        val g = w.map { q -> Array(q.size) { FloatArray(q[0].size) } }; var loss = 0f; val n = idx.last - idx.first + 1
        for (e in idx) { val o = forward(xs[e][0], xs[e][1]); val t = ys[e]; val p = 1 / (1 + exp(-o)); loss += if (t == 1) ln(1 + exp(-o.coerceIn(-30f, 30f))) else ln(1 + exp(o.coerceIn(-30f, 30f))); var d = floatArrayOf(p - t)
            for (l in w.size - 1 downTo 0) { val inp = a[l]; val nd = FloatArray(inp.size); for (j in d.indices) { val dj = if (l == w.size - 1) d[j] else d[j] * act.d(z[l][j]); val q = w[l][j]; val gq = g[l][j]; for (i in inp.indices) { gq[i] += dj * inp[i]; nd[i] += dj * q[i] }; gq[inp.size] += dj }; d = nd } }
        for (l in w.indices) for (j in w[l].indices) for (i in w[l][j].indices) { m[l][j][i] = .9f * m[l][j][i] + g[l][j][i] / n + if (i < w[l][j].size - 1) wd * w[l][j][i] else 0f; w[l][j][i] -= lr * m[l][j][i] }
        return loss / n }
    fun loss(xs: Array<FloatArray>, ys: IntArray, idx: IntRange) = idx.sumOf { e -> val o = forward(xs[e][0], xs[e][1]).coerceIn(-30f, 30f); ln(1 + exp(if (ys[e] == 1) -o else o)).toDouble() }.toFloat() / (idx.last - idx.first + 1)
}

@Composable
fun PlaygroundLab() {
    val k = ink; var data by remember { mutableStateOf("Moons") }; var width by remember { mutableIntStateOf(6) }; var depth by remember { mutableIntStateOf(2) }; var act by remember { mutableStateOf(ACTS[3]) }; var lr by remember { mutableFloatStateOf(-1.2f) }; var wd by remember { mutableFloatStateOf(-5f) }; var few by remember { mutableStateOf(false) }; var going by remember { mutableStateOf(false) }; var seed by remember { mutableLongStateOf(0L) }
    val N = 240; val (xs, ys) = remember(data) { val r = Random(5); val x = Array(N) { FloatArray(2) }; val y = IntArray(N) { it % 2 }
        for (i in 0 until N) { val c = y[i]; val u = r.nextFloat(); when (data) {
            "Moons" -> { val a = u * PI.toFloat(); x[i][0] = (if (c == 0) cos(a) - .5f else .5f - cos(a)) * 1.1f; x[i][1] = (if (c == 0) sin(a) - .25f else .25f - sin(a)) * 1.1f }
            "Rings" -> { val a = u * 2 * PI.toFloat(); val q = if (c == 0) .55f else 1.4f; x[i][0] = q * cos(a); x[i][1] = q * sin(a) }
            "XOR" -> { x[i][0] = (r.nextFloat() * 1.4f + .1f) * if (r.nextBoolean()) 1 else -1; x[i][1] = (r.nextFloat() * 1.4f + .1f) * (if ((x[i][0] > 0) == (c == 1)) 1 else -1) }
            else -> { val a = u * 3.2f * PI.toFloat() + c * PI.toFloat(); val q = .2f + u * 1.4f; x[i][0] = q * cos(a); x[i][1] = q * sin(a) } }
            x[i][0] += gaussian(r) * .1f; x[i][1] += gaussian(r) * .1f }; x to y }
    val net = remember(width, depth, act, seed, data) { Mlp(listOf(2) + List(depth) { width } + 1, act, seed) }; val train = remember(net, few) { ArrayList<Float>() }; val test = remember(net, few) { ArrayList<Float>() }; var tick by remember(net, few) { mutableIntStateOf(0) }
    val split = if (few) 0..23 else 0..159
    LaunchedEffect(going, net, few, lr, wd) { while (going) { withFrameNanos { }; var l = 0f; repeat(6) { l = net.step(xs, ys, split, 10f.pow(lr), if (wd < -4.9f) 0f else 10f.pow(wd)) }; if (tick % 3 == 0 && train.size < 900) { train.add(l); test.add(net.loss(xs, ys, 160 until N)) }; tick++ } }
    Pick(listOf("Moons", "Rings", "XOR", "Spiral"), data, { it }) { data = it }; Gap(14)
    Canvas(Modifier.fillMaxWidth().aspectRatio(1.25f)) { tick; val G = 36; val w = size.width / G; val h = size.height / G
        for (j in 0 until G) for (i in 0 until G) { val p = 1 / (1 + exp(-net.forward(-2 + 4 * (i + .5f) / G, -1.7f + 3.4f * (j + .5f) / G))); drawRect(k.signed((p - .5f) * 1.5f), Offset(i * w, j * h), Size(w + 1, h + 1)) }
        for (i in (split.toList() + (160 until N))) { val o = Offset((xs[i][0] + 2) / 4 * size.width, (xs[i][1] + 1.7f) / 3.4f * size.height); val seen = i in split; drawCircle(k.ground, (if (seen) 4.5f else 3f).dp.toPx(), o); if (seen) drawCircle(if (ys[i] == 1) k.t else k.b, 3.2.dp.toPx(), o) else drawCircle(if (ys[i] == 1) k.t else k.b, 2.2.dp.toPx(), o, style = Stroke(1.2.dp.toPx())) } }
    Gap(10); Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Act(if (going) "Pause" else "Train") { going = !going }; Quiet("New weights") { seed++ } }
    if (tick > 0 && train.isNotEmpty()) { val x = FloatArray(train.size) { it * 18f }; Gap(); Lines(listOf(Series("training", k.t, x, train.toFloatArray()), Series("unseen points", k.b, x, test.toFloatArray())), height = 130.dp, xName = "step") }
    Gap(14); Pick(ACTS.filter { it.name in setOf("Tanh", "ReLU", "GELU", "Sigmoid") } + NO_ACT, act, { it.name }) { act = it }
    Pair2({ Slide("Width", width.toFloat(), 1f..16f, it, steps = 15, show = { "${it.toInt()}" }) { v -> width = int(v) } }, { Slide("Hidden layers", depth.toFloat(), 1f..4f, it, steps = 3, show = { "${it.toInt()}" }) { v -> depth = int(v) } })
    Pair2({ Slide("Learning rate", lr, -3f..0.5f, it, show = { num(10f.pow(it)) }) { v -> lr = v } }, { Slide("Weight decay", wd, -5f..-1f, it, show = { if (it < -4.9f) "off" else num(10f.pow(it)) }) { v -> wd = v } })
    Toggle("Only 24 training points", few) { few = it }
    Note(when { act.name == "None" -> "Without a bend, any number of layers is still one straight line. Try it on the rings."; few -> "Filled dots are used for training, open ones are not. Watch the two curves part: that gap is overfitting."; width < 3 -> "Each hidden unit contributes one fold. Two folds cannot enclose a ring."; else -> "Every hidden unit draws one soft line. Later layers combine the lines." })
    LabCode("import torch, torch.nn as nn, torch.nn.functional as F, lab\nx, y = lab.moons(240)\nact = ${if (act.name == "None") "nn.Identity" else "nn." + act.name.let { if (it == "Leaky") "LeakyReLU" else it }}\nlayers, d = [], 2\nfor _ in range($depth):\n    layers += [nn.Linear(d, $width), act()]; d = $width\nnet = nn.Sequential(*layers, nn.Linear(d, 1))\nopt = torch.optim.SGD(net.parameters(), lr=${num(10f.pow(lr))}, momentum=0.9, weight_decay=${if (wd < -4.9f) "0" else num(10f.pow(wd))})\nn = ${if (few) 24 else 160}\nfor i in range(400):\n    loss = F.binary_cross_entropy_with_logits(net(x[:n])[:, 0], y[:n].float())\n    opt.zero_grad(); loss.backward(); opt.step()\n    if i % 10 == 0:\n        with torch.no_grad(): v = F.binary_cross_entropy_with_logits(net(x[160:])[:, 0], y[160:].float())\n        lab.log(i, training=loss.item(), unseen=v.item())")
}
