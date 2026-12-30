package com.lowrank.app.ui.labs

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import kotlinx.coroutines.delay
import java.util.Random
import kotlin.math.*

@Composable
fun ConvLab() {
    val k = ink; val N = 10
    val presets = listOf("Vertical edge" to listOf(-1, 0, 1, -1, 0, 1, -1, 0, 1), "Horizontal edge" to listOf(-1, -1, -1, 0, 0, 0, 1, 1, 1), "Blur" to List(9) { 1 }, "Sharpen" to listOf(0, -1, 0, -1, 5, -1, 0, -1, 0), "Identity" to listOf(0, 0, 0, 0, 1, 0, 0, 0, 0))
    var name by remember { mutableStateOf(presets[0].first) }; val ker = remember { mutableStateListOf(*presets[0].second.toTypedArray()) }
    var stride by remember { mutableIntStateOf(1) }; var pad by remember { mutableIntStateOf(0) }; var dil by remember { mutableIntStateOf(1) }; var sel by remember { mutableStateOf(2 to 2) }
    val img = remember { Array(N) { y -> FloatArray(N) { x -> if ((x in 2..3 && y in 1..8) || (y in 1..2 && x in 2..7) || (y in 4..5 && x in 2..6)) 1f else 0f } } }
    val span = dil * 2 + 1; val out = (N + 2 * pad - span) / stride + 1; val scale = if (name == "Blur") 9f else 1f
    fun px(y: Int, x: Int) = img.getOrNull(y)?.getOrNull(x) ?: 0f
    val res = Array(max(out, 1)) { i -> FloatArray(max(out, 1)) { j -> var a = 0f; for (u in 0..2) for (w in 0..2) a += ker[u * 3 + w] * px(i * stride - pad + u * dil, j * stride - pad + w * dil); a / scale } }
    val si = sel.first.coerceAtMost(out - 1); val sj = sel.second.coerceAtMost(out - 1)
    fun covered(y: Int, x: Int): Boolean { val a = y - (si * stride - pad); val b = x - (sj * stride - pad); return a >= 0 && b >= 0 && a % dil == 0 && b % dil == 0 && a / dil < 3 && b / dil < 3 }
    Pick(presets, presets.first { it.first == name }, { it.first }) { name = it.first; ker.clear(); ker.addAll(it.second) }; Gap(14)
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Column(Modifier.weight(1f)) { Say("input $N \u00d7 $N", Type.small, k.muted); Heat(N, N, Modifier.fillMaxWidth(), cell = 30.dp, maxCell = 30.dp, scale = 1f, values = false, mark = { y, x -> if (covered(y, x)) k.text else null }) { y, x -> img[y][x] } }
        Column(Modifier.weight(1f)) { Say("output $out \u00d7 $out", Type.small, k.muted); Heat(out, out, Modifier.fillMaxWidth(), cell = 30.dp, maxCell = 30.dp, values = false, mark = { i, j -> if (i == si && j == sj) k.text else null }, onTap = { i, j -> sel = i to j }) { i, j -> res[i][j] } }
    }
    Gap(); Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
        Column { Say("kernel, tap to change", Type.small, k.muted); Heat(3, 3, cell = 40.dp, scale = 3f, onTap = { i, j -> val p = i * 3 + j; ker[p] = if (ker[p] >= 2) -2 else ker[p] + 1 }) { i, j -> ker[i * 3 + j].toFloat() } }
        Column(Modifier.weight(1f)) { Say("\u230a($N + 2\u00b7$pad \u2212 $span) / $stride\u230b + 1 = $out", Type.codeBold); Say("This output cell is ${num(res[si][sj])}. It sums 9 products and sees nothing outside the outlined cells.", Type.small, k.muted, Modifier.padding(top = 6.dp)) }
    }
    Slide("Stride", stride.toFloat(), 1f..3f, steps = 2, show = { "${it.toInt()}" }) { stride = int(it) }
    Pair2({ Slide("Padding", pad.toFloat(), 0f..2f, it, steps = 2, show = { "${it.toInt()}" }) { v -> pad = int(v) } }, { Slide("Dilation", dil.toFloat(), 1f..3f, it, steps = 2, show = { "${it.toInt()}" }) { v -> dil = int(v) } })
    Note("Nine shared weights cover the whole image. A linear layer from $N\u00d7$N to $out\u00d7$out would need ${N * N * out * out}, and would have to learn the same edge again at every place.")
    LabCode("import torch, torch.nn.functional as F, lab\nimg = torch.zeros(1, 1, 10, 10)\nimg[..., 1:9, 2:4] = 1; img[..., 1:3, 2:8] = 1; img[..., 4:6, 2:7] = 1\nk = torch.tensor(${ker.toList()}).float().view(1, 1, 3, 3)${if (scale > 1) " / 9" else ""}\ny = F.conv2d(img, k, stride=$stride, padding=$pad, dilation=$dil)\nprint(y.shape)\nlab.show(y, 'feature map')")
}

private data class Lay(val name: String, val k: Int, val s: Int, val d: Int)
@Composable
fun ReceptiveLab() {
    val k = ink; val kinds = listOf(Lay("conv 3", 3, 1, 1), Lay("conv 3, stride 2", 3, 2, 1), Lay("conv 5", 5, 1, 1), Lay("conv 3, dilation 2", 3, 1, 2), Lay("pool 2", 2, 2, 1))
    val net = remember { mutableStateListOf(kinds[0], kinds[0], kinds[1]) }
    data class R(val rf: Int, val jump: Int); val rs = net.runningFold(R(1, 1)) { r, l -> R(r.rf + (l.k - 1) * l.d * r.jump, r.jump * l.s) }; val last = rs.last(); val show = min(last.rf + 4, 61)
    Say("Sees ${last.rf} of the input", Type.title); Gap(8)
    // walk back from one output unit through every layer
    val levels = ArrayList<Set<Int>>().apply { add(setOf(0)); for (l in net.reversed()) add(last().flatMap { o -> (0 until l.k).map { o * l.s + it * l.d } }.toSet()) }.reversed()
    val width = levels[0].max() + 1
    Canvas(Modifier.fillMaxWidth().height((net.size * 38 + 30).dp)) {
        val u = size.width / max(show, width); val rowH = 38.dp.toPx(); fun jump(l: Int) = rs[l].jump
fun off(l: Int): Float { var o = 0f; for (i in 0 until l) o += (net[i].k - 1) * net[i].d / 2f * rs[i].jump; return o }
        fun at(l: Int, i: Int) = Offset((off(l) + i * jump(l) + .5f) * u, size.height - 14.dp.toPx() - l * rowH)
        for (l in net.indices.reversed()) levels[l + 1].forEach { o -> for (q in 0 until net[l].k) drawLine(k.line, at(l + 1, o), at(l, o * net[l].s + q * net[l].d), 1.dp.toPx()) }
        for (l in 0..net.size) levels[l].forEach { val z = min(u * .8f * if (l == 0) 1f else 1.3f, 9.dp.toPx()); drawRect(if (l == net.size) k.t else k.s, at(l, it) - Offset(z / 2, z / 2), Size(z, z)) }
    }
    net.forEachIndexed { i, l -> Row(Modifier.fillMaxWidth().heightIn(min = 44.dp).tap("Remove ${l.name}") { if (net.size > 1) net.removeAt(i) }, verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) { Plain { Say(l.name, Type.body, modifier = Modifier.weight(1f)); Say("field ${rs[i + 1].rf}, step ${rs[i + 1].jump}", Type.code, k.muted); Say("   \u2715", Type.body, k.muted) } } }
    Gap(); Say("Add a layer on top", Type.small, k.muted); FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) { kinds.forEach { l -> Quiet(l.name, enabled = net.size < 7) { net.add(l) } } }
    Note("Each layer adds (kernel \u2212 1) \u00d7 dilation \u00d7 step. Stride does not widen the field of its own layer. It multiplies the step for every layer **after** it. That is why networks downsample early.")
    LabCode("import torch, torch.nn as nn\nlayers = [${net.joinToString { if (it.name == "pool 2") "nn.AvgPool1d(2)" else "nn.Conv1d(1, 1, ${it.k}, stride=${it.s}, dilation=${it.d}, bias=False)" }}]\nnet = nn.Sequential(*layers)\nfor p in net.parameters(): nn.init.ones_(p)\nx = torch.zeros(1, 1, 200, requires_grad=True)\ny = net(x)\ny[0, 0, y.size(-1) // 2].backward()       # which inputs does one output depend on?\nused = x.grad[0, 0].nonzero()\nprint('receptive field', (used.max() - used.min() + 1).item())")
}

private val TARGETS = mapOf<String, (Random) -> Offset>(
    "Moons" to { r -> val a = r.nextFloat() * PI.toFloat(); if (r.nextBoolean()) Offset((cos(a) - .5f) * 1.1f, (sin(a) - .25f) * 1.1f) else Offset((.5f - cos(a)) * 1.1f, (.25f - sin(a)) * 1.1f) },
    "Eight clusters" to { r -> val a = r.nextInt(8) * PI.toFloat() / 4; Offset(1.35f * cos(a) + .06f * gaussian(r), 1.35f * sin(a) + .06f * gaussian(r)) },
    "Spiral" to { r -> val u = r.nextFloat(); val a = u * 3.6f * PI.toFloat(); Offset((.15f + 1.35f * u) * cos(a), (.15f + 1.35f * u) * sin(a)) },
)
@Composable
fun DiffusionLab() {
    val k = ink; var kind by remember { mutableStateOf("Moons") }; var sched by remember { mutableStateOf("Cosine") }; var t by remember { mutableFloatStateOf(0f) }; var steps by remember { mutableIntStateOf(30) }; var det by remember { mutableStateOf(false) }; var run by remember { mutableIntStateOf(0) }
    val M = 260; val data = remember(kind) { val r = Random(7); List(M) { TARGETS[kind]!!(r) } }; val eps = remember(kind) { val r = Random(8); List(M) { Offset(gaussian(r), gaussian(r)) } }
    fun ab(u: Float): Float = if (sched == "Cosine") (cos((u + .008f) / 1.008f * PI.toFloat() / 2) / cos(.008f / 1.008f * PI.toFloat() / 2)).pow(2).coerceIn(1e-4f, 1f) else exp(-(.1f * u + .5f * 19.9f * u * u)).coerceIn(1e-5f, 1f)
    var gen by remember { mutableStateOf<List<Offset>?>(null) }; var at by remember { mutableIntStateOf(0) }
    LaunchedEffect(run) { if (run == 0) return@LaunchedEffect; val r = Random(run.toLong()); var x = List(160) { Offset(gaussian(r), gaussian(r)) }; gen = x
        for (s in steps downTo 1) { at = s; val a = ab(s / steps.toFloat()); val p = ab((s - 1) / steps.toFloat()); val va = 1 - a
            // The best possible denoiser for this finite data set: a softmax-weighted average of the data points.
            x = x.map { q -> val lw = FloatArray(M) { -((q.x - sqrt(a) * data[it].x).pow(2) + (q.y - sqrt(a) * data[it].y).pow(2)) / (2 * (va + .004f * a)) }; val w = softmax(lw); var mx = 0f; var my = 0f; for (i in 0 until M) { mx += w[i] * data[i].x; my += w[i] * data[i].y }
                val ex = (q.x - sqrt(a) * mx) / sqrt(va); val ey = (q.y - sqrt(a) * my) / sqrt(va); val sg = if (det || s == 1) 0f else sqrt(((1 - p) / (1 - a) * (1 - a / p)).coerceAtLeast(0f)); val c = sqrt((1 - p - sg * sg).coerceAtLeast(0f)); Offset(sqrt(p) * mx + c * ex + sg * gaussian(r), sqrt(p) * my + c * ey + sg * gaussian(r)) }
            gen = x; delay((1400L / steps).coerceIn(16, 140)) }; at = 0 }
    Pick(TARGETS.keys.toList(), kind, { it }) { kind = it; gen = null }; Gap(14)
    Canvas(Modifier.fillMaxWidth().aspectRatio(1.15f)) { drawRect(k.raised); fun p(o: Offset) = Offset((o.x / 5.6f + .5f) * size.width, (o.y / 4.9f + .5f) * size.height)
        val g = gen; if (g != null) { data.forEach { drawCircle(k.line, 1.6.dp.toPx(), p(it)) }; g.forEach { drawCircle(k.t, 2.6.dp.toPx(), p(it)) } } else { val a = ab(t); data.forEachIndexed { i, d -> drawCircle(k.b, 2.6.dp.toPx(), p(Offset(sqrt(a) * d.x + sqrt(1 - a) * eps[i].x, sqrt(a) * d.y + sqrt(1 - a) * eps[i].y))) } } }
    Gap(); val a = ab(if (gen != null) at / steps.toFloat() else t); Say(if (gen != null) "generating, noise level $at of $steps" else "signal ${num(sqrt(a))} \u00b7 x + noise ${num(sqrt(1 - a))} \u00b7 \u03b5", Type.codeBold, if (gen != null) k.t else k.b)
    Slide("Add noise (forward)", t, 0f..1f, color = k.b, show = { "t = ${num(it)}" }) { t = it; gen = null }
    Slide("Steps back", steps.toFloat(), 2f..80f, color = k.t, steps = 78, show = { "${it.toInt()}" }) { steps = int(it) }
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) { Act("Generate from noise") { run++ }; Toggle("Deterministic (DDIM)", det) { det = it } }
    Gap(8); Pick(listOf("Cosine", "Linear"), sched, { "$it schedule" }) { sched = it }
    Note(if (gen == null) "Slide to t = 1. The shape is gone, and what is left is a plain Gaussian, which anyone can sample. That is where generation starts." else if (steps < 8) "With so few steps each jump is a rough guess, and points land between the parts of the shape." else "Every step estimates the clean point, then moves a little towards it.")
    Say("The denoiser here is computed exactly from the data points, not learned. A trained network approximates it.", Type.small, k.muted)
    LabCode("import torch, math, lab\nx0, _ = lab.moons(260); x0 = (x0 - x0.mean(0)) / x0.std()\nN = $steps\nu = torch.arange(N + 1) / N\nab = ${if (sched == "Cosine") "(torch.cos((u + .008) / 1.008 * math.pi / 2) ** 2).clamp(1e-4, 1); ab = ab / ab[0]" else "torch.exp(-(0.1 * u + 9.95 * u ** 2)).clamp(1e-5, 1)"}\nx = torch.randn(200, 2)\nfor s in range(N, 0, -1):\n    a, p = ab[s], ab[s - 1]\n    d = (x[:, None] - a.sqrt() * x0[None]).pow(2).sum(-1)          # (samples, data)\n    w = (-d / (2 * (1 - a + 0.004 * a))).softmax(-1)\n    clean = w @ x0                                                  # best guess of x0\n    eps = (x - a.sqrt() * clean) / (1 - a).sqrt()\n    sg = ${if (det) "torch.tensor(0.)" else "((1 - p) / (1 - a) * (1 - a / p)).clamp(min=0).sqrt() * (s > 1)"}\n    x = p.sqrt() * clean + (1 - p - sg ** 2).clamp(min=0).sqrt() * eps + sg * torch.randn_like(x)\nnear = torch.cdist(x, x0).min(1).values\nprint('mean distance to the data', near.mean().item())")
}

@Composable
fun LatentLab() {
    val k = ink; val tm = rememberTextMeasurer(); var lb by remember { mutableFloatStateOf(-2f) }; var z by remember { mutableStateOf(Offset(.3f, -.4f)) }
    val beta = 10f.pow(lb); val s2 = .3f; val shrink = 1 / (1 + beta * s2); val sd = sqrt(beta * s2 / (1 + beta * s2)); val cs = listOf(Offset(-2.2f, -1.4f), Offset(2f, -1.8f), Offset(.2f, .3f), Offset(-1.6f, 2f), Offset(2.3f, 1.5f)); val col = listOf(k.b, k.t, k.c, k.h, k.s)
    val rec = cs.map { (it - it * shrink).getDistanceSquared() + 2 * sd * sd }.average().toFloat(); val kl = cs.map { val m = it * shrink; .5f * (m.getDistanceSquared() + 2 * sd * sd - 2 - 2 * ln(sd * sd)) }.average().toFloat()
    val w = softmax(FloatArray(5) { -(z - cs[it] * shrink).getDistanceSquared() / (2 * sd * sd + 1e-3f) }); val inside = cs.any { (z - it * shrink).getDistance() < 2.2f * sd }
    Canvas(Modifier.fillMaxWidth().aspectRatio(1.2f).let { m -> m.then(Modifier.dragPoint { o, sz -> z = Offset((o.x / sz.width - .5f) * 7.2f, (o.y / sz.height - .5f) * 6f) }) }) { drawRect(k.raised); fun p(o: Offset) = Offset((o.x / 7.2f + .5f) * size.width, (o.y / 6f + .5f) * size.height)
val u = size.width / 7.2f
        for (r in 1..2) drawCircle(k.line, r * u, p(Offset.Zero), style = Stroke(1.dp.toPx()))
        cs.forEachIndexed { i, c -> drawCircle(col[i].copy(alpha = .22f), 2 * sd * u, p(c * shrink)); drawCircle(col[i].copy(alpha = .4f), sd * u, p(c * shrink)); drawCircle(col[i], 3.dp.toPx(), p(c * shrink)); label(tm, "${i + 1}", p(c * shrink) + Offset(8f, 0f), k.text, Type.codeBold, 0f, .5f) }
        drawCircle(k.text, 7.dp.toPx(), p(z), style = Stroke(2.dp.toPx())) }
    Gap(); Slide("KL weight \u03b2", lb, -3f..1.5f, show = { num(10f.pow(it)) }) { lb = it }
    Row { Say("reconstruction error ${num(rec)}", Type.codeBold, k.b, Modifier.weight(1f)); Say("KL ${num(kl)} nats", Type.codeBold, k.t, Modifier.weight(1f)) }
    Gap(6); Say("Your point decodes to", Type.small, k.muted); Parts(List(5) { Triple("class ${it + 1}", if (inside) w[it] else 0f, col[it]) }, 1f) { "${(it * 100).toInt()}%" }
    Note(when { !inside -> "You are in a hole. The decoder never saw a point from here, so its output would be meaningless. A plain autoencoder is full of such holes."; beta > 3 -> "Every code is squeezed into the prior. The clouds overlap, and the decoder can no longer tell the classes apart. This is posterior collapse."; beta < .02f -> "Tiny, distant clouds: perfect reconstruction, but almost all of the space is empty. Random samples would fail."; else -> "The clouds touch without merging. You can walk from one class to another and decode something sensible all the way." })
    Say("This model is linear and Gaussian, so the best encoder is known exactly: it shrinks each centre by 1/(1 + \u03b2\u00b7s\u00b2).", Type.small, k.muted)
    LabCode("import torch\nbeta, s2 = ${num(beta)}, 0.3\ncentres = torch.tensor([[-2.2, -1.4], [2., -1.8], [.2, .3], [-1.6, 2.], [2.3, 1.5]])\nmu = centres.clone().requires_grad_(); logvar = torch.zeros(5, 2, requires_grad=True)\nopt = torch.optim.Adam([mu, logvar], lr=0.05)\nfor _ in range(1500):\n    rec = ((centres - mu) ** 2 + logvar.exp()).sum(1).mean() / (2 * s2)\n    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1).mean()\n    loss = rec + beta * kl\n    opt.zero_grad(); loss.backward(); opt.step()\nprint('learned shrink', (mu / centres).mean().item(), ' theory', 1 / (1 + beta * s2))\nprint('learned std', (0.5 * logvar).exp().mean().item(), ' theory', (beta * s2 / (1 + beta * s2)) ** 0.5)")
}

/** A small tanh network with Adam that also returns the gradient of its input, which is what a generator learns from. */
private class Tiny(val sizes: List<Int>, r: Random) {
    val w = List(sizes.size - 1) { l -> Array(sizes[l + 1]) { FloatArray(sizes[l] + 1) { i -> if (i == sizes[l]) (r.nextFloat() - .5f) else gaussian(r) / sqrt(sizes[l].toFloat()) } } }
    private val g = w.map { a -> Array(a.size) { FloatArray(a[0].size) } }; private val m = w.map { a -> Array(a.size) { FloatArray(a[0].size) } }; private val v = w.map { a -> Array(a.size) { FloatArray(a[0].size) } }
    private val a = sizes.map { FloatArray(it) }; private val d = sizes.map { FloatArray(it) }; private var t = 0
    fun forward(x: Float): Float { a[0][0] = x
        for (l in w.indices) { val inp = a[l]; for (j in w[l].indices) { val q = w[l][j]; var s = q[inp.size]; for (i in inp.indices) s += q[i] * inp[i]; a[l + 1][j] = if (l == w.size - 1) s else tanh(s) } }
        return a.last()[0] }
    /** Sends a gradient of the output back through the last forward pass. Returns the gradient of the input. */
    fun back(out: Float, learn: Boolean): Float { d.last()[0] = out
        for (l in w.indices.reversed()) { val inp = a[l]; d[l].fill(0f)
            for (j in w[l].indices) { val o = a[l + 1][j]; val e = d[l + 1][j] * if (l == w.size - 1) 1f else 1 - o * o; val q = w[l][j]; val c = g[l][j]
                for (i in inp.indices) { d[l][i] += q[i] * e; if (learn) c[i] += e * inp[i] }; if (learn) c[inp.size] += e } }
        return d[0][0] }
    fun step(lr: Float) { t++; val c1 = 1 - .5f.pow(t); val c2 = 1 - .99f.pow(t)
        for (l in w.indices) for (j in w[l].indices) for (i in w[l][j].indices) { val e = g[l][j][i]; m[l][j][i] = .5f * m[l][j][i] + .5f * e; v[l][j][i] = .99f * v[l][j][i] + .01f * e * e; w[l][j][i] -= lr * (m[l][j][i] / c1) / (sqrt(v[l][j][i] / c2) + 1e-8f); g[l][j][i] = 0f } }
}
private val HUMPS = listOf("One hump" to listOf(1.5f), "Two humps" to listOf(-1.5f, 1.5f), "Three humps" to listOf(-2f, 0f, 2f))

/** Generator and discriminator in one dimension, small enough to train between two frames. */
class ForgeryGame(val centres: List<Float>, seed: Long) {
    private val r = Random(seed); private val g = Tiny(listOf(1, 16, 16, 1), r); private val d = Tiny(listOf(1, 16, 16, 1), r); private val z = FloatArray(600) { gaussian(r) }; var steps = 0; var pull = 0f
    private fun s(x: Float) = 1 / (1 + exp(-x))
    fun step(rounds: Int, lr: Float, original: Boolean) { val n = 32
        repeat(rounds) { repeat(n) {
            val real = d.forward(centres[r.nextInt(centres.size)] + .25f * gaussian(r)); d.back((s(real) - 1) / n, true)
            val fake = d.forward(g.forward(gaussian(r))); d.back(s(fake) / n, true) }; d.step(lr) }
        var sum = 0f
        repeat(n) { val f = d.forward(g.forward(gaussian(r))); val slope = if (original) -s(f) else s(f) - 1; sum += abs(slope); g.back(d.back(slope / n, false), true) }
        g.step(lr); pull = sum / n; steps++ }
    fun samples() = FloatArray(z.size) { g.forward(z[it]) }
    fun verdict(x: Float) = s(d.forward(x))
}

@Composable
fun GanLab() {
    val k = ink; var data by remember { mutableStateOf(HUMPS[2]) }; var rounds by remember { mutableIntStateOf(1) }; var lr by remember { mutableFloatStateOf(-2.5f) }; var original by remember { mutableStateOf(false) }; var round by remember { mutableLongStateOf(0L) }
    val game = remember(data, round) { ForgeryGame(data.second, round) }; var tick by remember { mutableIntStateOf(0) }; var going by remember { mutableStateOf(false) }
    LaunchedEffect(going, game, rounds, lr, original) { while (going) { withFrameNanos { }; repeat(3) { game.step(rounds, 10f.pow(lr), original) }; tick++ } }
    Pick(HUMPS, data, { it.first }) { data = it }; Gap(14)
    val view = remember(game, tick) { val xs = FloatArray(71) { -3.5f + it * .1f }; val c = data.second; val s = game.samples(); val hist = FloatArray(71); s.forEach { x -> val b = ((x + 3.5f) / .1f).roundToInt(); if (b in 0..70) hist[b]++ }
        val real = FloatArray(71) { i -> c.sumOf { exp(-(xs[i] - it).pow(2) / .125f).toDouble() }.toFloat() }; val top = real.max(); val unit = s.size * .1f / (c.size * .25f * 2.5066f)
        val fake = FloatArray(71) { i -> var q = 0f; var n = 0; for (j in maxOf(0, i - 1)..minOf(70, i + 1)) { q += hist[j]; n++ }; q / n / unit }
        Triple(listOf(xs, FloatArray(71) { real[it] / top }, fake, FloatArray(71) { game.verdict(xs[it]) }), c.map { m -> s.count { abs(it - m) < .6f } / s.size.toFloat() }, 0) }
    val (xs, real, fake, says) = view.first
    Lines(listOf(Series("real", k.b, xs, real), Series("generated", k.t, xs, fake), Series("D says real", k.c, xs, says)), height = 220.dp, yRange = 0f..1.4f)
    Gap(8); Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Act(if (going) "Pause" else "Train") { going = !going }; Quiet("New weights") { round++ } }; Gap()
    Say("step ${game.steps}, samples near each hump: ${view.second.joinToString("  ") { "${(it * 100).roundToInt()}%" }}", Type.codeBold)
    Say("average pull on the generator ${num(game.pull)}", Type.code, k.muted)
    Pair2({ Slide("D steps per G step", rounds.toFloat(), 1f..5f, it, k.c, steps = 4, show = { "${it.toInt()}" }) { v -> rounds = int(v) } }, { Slide("Learning rate", lr, -3.5f..-1.5f, it, show = { num(10f.pow(it)) }) { v -> lr = v } })
    Toggle("Original loss, log(1 \u2212 D)", original) { original = it }
    val share = 1f / data.second.size; val thin = view.second.min() < share * .35f; val spread = view.second.sum()
    Note(when {
        game.steps == 0 -> "The generator turns one random number into one number. It never sees the blue curve. All it gets is the slope of the green one, at the places where its own samples lie."
        game.steps < 150 -> "Follow the green curve. The amber samples climb towards wherever it is high, and it sinks where they gather."
        thin && data.second.size > 1 -> "**Mode collapse.** At least one hump gets far less than its share. The samples can look perfect one by one, and the loss of D gives no warning. You have to count."
        spread < .6f -> "Many samples lie between the humps or far outside. The generator is a continuous map, so it can cross a gap quickly but never jump it."
        else -> "Every hump gets its share. Green now hovers near 0.5 where samples lie: D is guessing. Keep training and see whether it stays that way, because nothing here promises to settle."
    })
    Say("Heights are scaled: 1 is the top of the real curve, and D is a probability.", Type.small, k.muted)
    LabCode("import torch, torch.nn as nn, torch.nn.functional as F, lab\ntorch.manual_seed(0)\nhumps = torch.tensor(${data.second})\nreal = lambda n: humps[torch.randint(len(humps), (n, 1))] + .25 * torch.randn(n, 1)\nnet = lambda: nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))\nG, D = net(), net()\nog, od = (torch.optim.Adam(n.parameters(), ${num(10f.pow(lr))}, betas=(.5, .99)) for n in (G, D))\nfor step in range(${1200 / (rounds + 1)}):\n    for _ in range($rounds):\n        loss = F.softplus(-D(real(64))).mean() + F.softplus(D(G(torch.randn(64, 1)).detach())).mean()\n        od.zero_grad(); loss.backward(); od.step()\n    fooled = D(G(torch.randn(64, 1)))\n    g_loss = ${if (original) "-F.softplus(fooled).mean()                   # log(1 - D): flat while D wins" else "F.softplus(-fooled).mean()                   # -log D: steep while D wins"}\n    og.zero_grad(); g_loss.backward(); og.step()\n    if step % 20 == 0:\n        near = ((G(torch.randn(1000, 1)) - humps).abs() < .6).float().mean(0)\n        lab.log(step, **{f'hump {i + 1}': v.item() for i, v in enumerate(near)})\nprint('share near each hump', near)")
}
