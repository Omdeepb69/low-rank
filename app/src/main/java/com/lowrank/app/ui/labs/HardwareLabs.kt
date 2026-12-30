package com.lowrank.app.ui.labs

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import java.util.Random
import kotlin.math.*

private class Fmt(val name: String, val e: Int, val m: Int, val note: String)
@Composable
fun FloatLab() {
    val k = ink; val fs = remember { listOf(Fmt("fp32", 8, 23, "The reference. Seven decimal digits, enormous range."), Fmt("bf16", 8, 7, "The range of fp32 with only two to three digits. Rarely overflows, so it needs no loss scaling."), Fmt("fp16", 5, 10, "Three to four digits, but everything above 65504 becomes infinity and small gradients vanish. Hence loss scaling."), Fmt("fp8", 4, 3, "One digit. The scale has to be managed per tensor.")) }
    var f by remember { mutableStateOf(fs[2]) }; var bits by remember { mutableStateOf(0L) }; val n = 1 + f.e + f.m; val bias = (1 shl (f.e - 1)) - 1
    fun value(b: Long): Double { val s = if ((b shr (n - 1)) and 1L == 1L) -1.0 else 1.0; val e = ((b shr f.m) and ((1L shl f.e) - 1)).toInt(); val m = (b and ((1L shl f.m) - 1)).toDouble() / (1L shl f.m); return if (e == (1 shl f.e) - 1) (if (m == 0.0) s * Double.POSITIVE_INFINITY else Double.NaN) else if (e == 0) s * m * 2.0.pow(1 - bias) else s * (1 + m) * 2.0.pow(e - bias) }
    fun encode(x: Double): Long { var best = 0L; val a = abs(x); if (a == 0.0) return 0L; var e = floor(ln(a) / ln(2.0)).toInt(); if (e > bias) return ((1L shl f.e) - 1) shl f.m; val sign = if (x < 0) 1L shl (n - 1) else 0L
        if (e < 1 - bias) { best = Math.round(a / 2.0.pow(1 - bias) * (1L shl f.m)) } else { var m = Math.round((a / 2.0.pow(e) - 1) * (1L shl f.m)); if (m == 1L shl f.m) { m = 0; e++ }; best = ((e + bias).toLong() shl f.m) or m }; return best or sign }
    var want by remember { mutableDoubleStateOf(.1) }; LaunchedEffect(f, want) { bits = encode(want) }; val v = value(bits); val up = value(bits + 1)
    Pick(fs, f, { it.name }) { f = it; bits = 0L }; Gap(14)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(3.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) { for (i in n - 1 downTo 0) { val on = (bits shr i) and 1L == 1L; val c = if (i == n - 1) k.h else if (i >= f.m) k.t else k.b; Box(Modifier.size(if (n > 16) 26.dp else 34.dp, 44.dp).background(if (on) c else k.raised).tap("bit $i, ${if (on) 1 else 0}") { bits = bits xor (1L shl i) }, Alignment.Center) { Plain { Say(if (on) "1" else "0", Type.codeBold, if (on) k.on(c) else c) } } } }
    Row(Modifier.padding(top = 6.dp)) { Say("sign  ", Type.small, k.h); Say("exponent: how big  ", Type.small, k.t); Say("fraction: which digits", Type.small, k.b) }; Gap()
    Say("%.10g".format(v), Type.title); Say("next number up: ${"%.10g".format(up)}", Type.code, k.muted); Say("gap ${"%.3g".format(up - v)}, largest finite ${"%.4g".format(value((((1L shl f.e) - 2) shl f.m) or ((1L shl f.m) - 1)))}", Type.code, k.muted); Gap()
    Say("Try storing", Type.small, k.muted); Pick(listOf(.1, 1.0, 1.001, 2049.0, 65520.0, 1e-8), want, { "%s".format(it).removeSuffix(".0") }) { want = it; bits = encode(it) }
    Note(when { v.isInfinite() -> "Too large for this format. One such value turns a softmax or a loss into nan."; v == 0.0 && want != 0.0 -> "It became exactly 0. A gradient of this size would be lost, which is what loss scaling prevents."; abs(v - want) > abs(want) * 1e-9 && bits == encode(want) -> "You asked for $want and got the nearest number that exists. " + f.note; else -> f.note })
    LabCode("import torch\nx = torch.tensor($want, dtype=torch.float64)\nfor d in (torch.float32, torch.bfloat16, torch.float16):\n    i = torch.finfo(d)\n    print(f'{str(d):15} stored {x.to(d).double().item():.12g}   largest {i.max:.4g}   gap at 1: {i.eps:.2g}')")
}

@Composable
fun QuantLab() {
    val k = ink; var bits by remember { mutableIntStateOf(4) }; var per by remember { mutableStateOf(false) }; var aff by remember { mutableStateOf(false) }; var out by remember { mutableStateOf(true) }; val R = 6; val C = 10
    val w = remember(out) { val r = Random(3); Array(R) { i -> FloatArray(C) { gaussian(r) * (.3f + .12f * i) + .1f }.also { if (out && i == 2) it[4] = 4.5f } } }
    fun q(v: FloatArray, all: List<Float>): FloatArray { val lo = min(0f, all.min()); val hi = max(0f, all.max()); return if (aff) { val s = (hi - lo) / ((1 shl bits) - 1); val z = (-lo / s).roundToInt(); FloatArray(v.size) { ((v[it] / s).roundToInt() + z).coerceIn(0, (1 shl bits) - 1).let { i -> (i - z) * s } } } else { val m = (1 shl (bits - 1)) - 1; val s = max(hi, -lo) / m; FloatArray(v.size) { (v[it] / s).roundToInt().coerceIn(-m, m) * s } } }
    val flat = w.flatMap { it.toList() }; val z = Array(R) { q(w[it], if (per) w[it].toList() else flat) }; val err = sqrt((0 until R).sumOf { i -> (0 until C).sumOf { ((w[i][it] - z[i][it]).toDouble()).pow(2) } } / (R * C)); val sd = sqrt(flat.sumOf { (it * it).toDouble() } / flat.size)
    Say("weights", Type.small, k.muted); Heat(R, C, Modifier.fillMaxWidth(), cell = 34.dp, scale = 1.6f) { i, j -> w[i][j] }; Gap(8); Say("after rounding to ${(1 shl bits) - if (aff) 0 else 1} levels", Type.small, k.muted); Heat(R, C, Modifier.fillMaxWidth(), cell = 34.dp, scale = 1.6f) { i, j -> z[i][j] }; Gap(8); Say("error", Type.small, k.muted); Heat(R, C, Modifier.fillMaxWidth(), cell = 34.dp, scale = .5f, values = false) { i, j -> z[i][j] - w[i][j] }
    Gap(); Say("error ${"%.1f".format(err / sd * 100)}% of the weights, ${32 / bits} times smaller than fp32", Type.codeBold)
    Slide("Bits", bits.toFloat(), 2f..8f, steps = 6, show = { "${it.toInt()}" }) { bits = int(it) }; FlowRow(horizontalArrangement = Arrangement.spacedBy(20.dp)) { Toggle("One scale per row", per) { per = it }; Toggle("Affine (zero point)", aff) { aff = it }; Toggle("One outlier", out) { out = it } }
    Note(if (out && !per) "A single weight of 4.5 sets the step size for everybody. Most others fall on the same few levels. Give each row its own scale and watch the damage stay in one row." else if (per) "Per-row scales cost one extra number per row and usually pay for themselves many times over." else "Without outliers even 4 bits keep the pattern. Quantisation is mostly a fight against extremes.")
    LabCode("import torch\ntorch.manual_seed(3)\nw = torch.randn(6, 10) * (.3 + .12 * torch.arange(6.))[:, None] + .1\n${if (out) "w[2, 4] = 4.5\n" else ""}bits = $bits\n${if (per) "lo, hi = w.min(1, keepdim=True).values.clamp(max=0), w.max(1, keepdim=True).values.clamp(min=0)" else "lo, hi = w.min().clamp(max=0), w.max().clamp(min=0)"}\n${if (aff) "s = (hi - lo) / (2 ** bits - 1); z = (-lo / s).round()\nq = ((w / s).round() + z).clamp(0, 2 ** bits - 1)\nr = (q - z) * s" else "m = 2 ** (bits - 1) - 1; s = torch.max(hi, -lo) / m\nr = (w / s).round().clamp(-m, m) * s"}\nprint('relative error', ((r - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item())")
}

@Composable
fun MemoryLab() {
    val k = ink; var p by remember { mutableFloatStateOf(9.85f) }; var B by remember { mutableIntStateOf(4) }; var t by remember { mutableFloatStateOf(11f) }; var amp by remember { mutableStateOf("bf16") }; var opt by remember { mutableStateOf("AdamW") }; var ck by remember { mutableStateOf(false) }; var lora by remember { mutableStateOf(false) }
    val P = 10.0.pow(p.toDouble()); val L = max(2.0, (P / 7e9).pow(.33) * 32); val C = sqrt(P / (12 * L)); val T = 2.0.pow(t.toDouble()); val by = if (amp == "fp32") 4 else 2; val train = if (lora) L * 4 * 2 * 16 * C else P
    val weights = P * by + if (amp != "fp32" && !lora) P * 4 else 0.0; val grads = train * 4; val state = train * (when (opt) { "AdamW" -> 8; "SGD" -> 0; else -> 4 }); val perLayer = 16.0 * B * T * C * by; val acts = if (ck) (B * T * C * by * L + perLayer) else perLayer * L; val gb = { x: Double -> (x / 1e9).toFloat() }; val total = gb(weights + grads + state + acts)
    Say("${if (total < 10) "%.1f".format(total) else "%.0f".format(total)} GB", Type.poster, if (total > 80) k.bad else k.text); Say(when { total < 8 -> "Fits on a laptop GPU"; total < 24 -> "Fits on a 24 GB card"; total < 80 -> "Needs an 80 GB card"; else -> "Needs ${ceil(total / 72).toInt()} cards of 80 GB or more" }, Type.body, k.muted); Gap(16)
    Parts(listOf(Triple("weights", gb(weights), k.b), Triple("gradients", gb(grads), k.t), Triple("optimiser", gb(state), k.h), Triple("activations", gb(acts), k.c)), max(total, 1f)) { if (it < 1) "${(it * 1000).toInt()} MB" else "${"%.1f".format(it)} GB" }; Gap()
    Slide("Parameters", p, 7f..11f, show = { big(10.0.pow(it.toDouble())) }) { p = it }; Pair2({ Slide("Batch", B.toFloat(), 1f..64f, it, k.b, show = { "${it.toInt()}" }) { v -> B = int(v) } }, { Slide("Length", t, 7f..15f, it, k.t, steps = 8, show = { "${2.0.pow(it.toDouble()).toInt()}" }) { v -> t = v } })
    Pick(listOf("fp32", "bf16"), amp, { if (it == "fp32") "32 bit" else "mixed 16 bit" }) { amp = it }; Gap(8); Pick(listOf("AdamW", "SGD + momentum", "SGD"), opt, { it }) { opt = it }; Row(horizontalArrangement = Arrangement.spacedBy(20.dp)) { Toggle("Checkpointing", ck) { ck = it }; Toggle("LoRA, rank 16", lora) { lora = it } }
    val top = listOf("weights" to weights, "gradients" to grads, "optimiser" to state, "activations" to acts).maxBy { it.second }.first
    Note(when (top) { "activations" -> if (ck) "Activations still dominate. Shorter sequences or a smaller batch with gradient accumulation are next." else "Activations dominate. They grow with batch and length, not with your optimiser. Checkpointing recomputes them for roughly a third more compute."; "optimiser" -> "AdamW keeps two extra numbers for every weight. With fewer trained weights, as in LoRA, this disappears."; else -> "The model itself is the largest part. The next steps are lower precision, sharding over several GPUs, or a smaller model." })
    Say("An estimate: about 16 stored values per token, layer and channel, without the attention matrix, allocator overhead or fragmentation. Mixed precision keeps a 32-bit master copy of trained weights.", Type.small, k.muted)
    LabCode("P, B, T = ${"%.3e".format(P)}, $B, ${T.toInt()}\nL = max(2, (P / 7e9) ** .33 * 32); C = (P / (12 * L)) ** .5; size = $by\ntrained = ${if (lora) "L * 4 * 2 * 16 * C" else "P"}\nparts = dict(weights=P * size${if (amp != "fp32" && !lora) " + P * 4" else ""}, gradients=trained * 4, optimiser=trained * ${when (opt) { "AdamW" -> 8; "SGD" -> 0; else -> 4 }},\n             activations=${if (ck) "B * T * C * size * (L + 16)" else "16 * B * T * C * size * L"})\nfor k, v in parts.items(): print(f'{k:12} {v / 1e9:8.2f} GB')\nprint(f'{\"total\":12} {sum(parts.values()) / 1e9:8.2f} GB')")
}

@Composable
fun RooflineLab() {
    val k = ink; val tm = rememberTextMeasurer(); var bw by remember { mutableFloatStateOf(2f) }; var pk by remember { mutableFloatStateOf(60f) }; var n by remember { mutableFloatStateOf(9f) }; var fuse by remember { mutableIntStateOf(1) }
    val N = 2.0.pow(n.toDouble()).toFloat(); val ops = listOf(Triple("add", fuse / 8f, k.b), Triple("softmax", 1.2f, k.h), Triple("conv 3\u00d73", 18f, k.s), Triple("matmul", N / 6f, k.t)); fun att(i: Float) = min(pk, bw * i)
val knee = pk / bw
    Say("Speed you can reach, against work per byte read", Type.small, k.muted); Gap(4)
    Canvas(Modifier.fillMaxWidth().height(230.dp)) { val l = 36.dp.toPx(); val b = size.height - 20.dp.toPx(); fun x(i: Float) = l + (log10(i) + 1.3f) / 4.6f * (size.width - l)
fun y(p: Float) = b - (log10(p) + 1.3f) / 3.6f * b
        for (e in -1..3) { drawLine(k.line, Offset(x(10f.pow(e)), 0f), Offset(x(10f.pow(e)), b), 1f); label(tm, num(10f.pow(e)), Offset(x(10f.pow(e)), b + 4.dp.toPx()), k.muted, ax = .5f) }; for (e in -1..2) label(tm, num(10f.pow(e)), Offset(l - 4.dp.toPx(), y(10f.pow(e))), k.muted, ax = 1f, ay = .5f)
        drawLine(k.b, Offset(x(.05f), y(att(.05f))), Offset(x(knee), y(pk)), 3.dp.toPx()); drawLine(k.t, Offset(x(knee), y(pk)), Offset(size.width, y(pk)), 3.dp.toPx())
        ops.forEach { (s, i, c) -> val o = Offset(x(i.coerceIn(.05f, 1900f)), y(att(i))); drawLine(c, o, Offset(o.x, b), 1.dp.toPx()); drawCircle(k.ground, 7.dp.toPx(), o); drawCircle(c, 5.dp.toPx(), o); label(tm, s, o + Offset(8.dp.toPx(), 12.dp.toPx()), k.text, ax = if (o.x > size.width * .75f) 1.2f else 0f) } }
    Say("FLOPs per byte", Type.small, k.muted); Gap(8); ops.forEach { (s, i, c) -> Row { Say(s, Type.codeBold, c, Modifier.width(92.dp)); Say("${num(att(i))} TFLOP/s, ${if (i < knee) "waits for memory, ${"%.0f".format(att(i) / pk * 100)}% of the chip in use" else "limited by arithmetic"}", Type.small) } }
    Slide("Matrix size of the matmul", n, 4f..13f, color = k.t, steps = 9, show = { "${2.0.pow(it.toDouble()).toInt()}" }) { n = it }; Slide("Elementwise operations fused together", fuse.toFloat(), 1f..32f, color = k.b, steps = 31, show = { "${it.toInt()}" }) { fuse = int(it) }; Pair2({ Slide("Bandwidth", bw, .1f..4f, it, show = { "${num(it)} TB/s" }) { v -> bw = v } }, { Slide("Peak", pk, 5f..100f, it, show = { "${num(it)} TFLOP/s" }) { v -> pk = v } })
    Note(if (fuse > 4) "Fusing $fuse operations into one kernel reads and writes memory once instead of $fuse times. That is the main thing torch.compile does." else "An addition does one FLOP for every 8 bytes it moves, so most of the chip idles. A faster GPU core would not help it at all. Fuse some operations and watch the point climb.")
    LabCode("import torch, time\ndef speed(fn, flops, reps=20):\n    fn(); t = time.perf_counter()\n    for _ in range(reps): fn()\n    return flops * reps / (time.perf_counter() - t) / 1e9\na, b = torch.randn(512, 512), torch.randn(512, 512)\nx, y = torch.randn(4_000_000), torch.randn(4_000_000)\nprint(f'matmul 512   {speed(lambda: a @ b, 2 * 512**3):8.1f} GFLOP/s on this phone')\nprint(f'add          {speed(lambda: x + y, 4e6):8.1f} GFLOP/s on this phone')")
}

@Composable
fun ParallelLab() {
    val k = ink; var how by remember { mutableStateOf("Data") }; var g by remember { mutableIntStateOf(3) }; var step by remember { mutableIntStateOf(0) }; val N = 1 shl g; val P = 7e9; val gb = 1e9; val w = P * 2 / gb; val grad = P * 2 / gb; val o = P * 8 / gb; val act = 12.0
    // For one 7B model, one step, mixed precision without a master copy.
    val (parts, traffic, note) = when (how) {
        "Data" -> Triple(listOf(w, grad, o, act), 2 * grad * (N - 1) / N, "Every GPU holds everything. Only throughput grows, never the size of model you can train. Traffic per GPU stays below twice the gradient, however many join.")
        "ZeRO-3 / FSDP" -> Triple(listOf(w / N, grad / N, o / N, act + w / 32), 3 * w * (N - 1) / N, "Each GPU owns 1/$N of the weights, gradients and optimiser state. Layers are gathered just before use and dropped afterwards. The maths does not change at all, but weights travel twice and gradients once.")
        "Tensor" -> Triple(listOf(w / N, grad / N, o / N, act / N * 1.15), 4.0 * 32 * 4 * 2048 * 4096 * 2 / gb * (N - 1) / N * 2, "Each matrix is cut into $N strips. Every layer has to combine partial results twice, forwards and backwards, so this belongs on GPUs with the fastest links, inside one machine.")
        else -> Triple(listOf(w / N, grad / N, o / N, act / N), 2.0 * 4 * 2048 * 4096 * 2 / gb, "Each GPU runs ${32 / N} of 32 layers. Little traffic, but stages wait for each other: with 8 micro-batches, ${"%.0f".format((N - 1) * 100.0 / (8 + N - 1))}% of the time is idle.")
    }
    Pick(listOf("Data", "ZeRO-3 / FSDP", "Tensor", "Pipeline"), how, { it }) { how = it }; Gap(14); val total = parts.sum()
    Say("${"%.0f".format(total)} GB per GPU", Type.title, if (total > 80) k.bad else k.text); Say("${"%.1f".format(traffic)} GB sent per GPU and step", Type.body, k.muted); Gap()
    Parts(listOf(Triple("weights", parts[0].toFloat(), k.b), Triple("gradients", parts[1].toFloat(), k.t), Triple("optimiser", parts[2].toFloat(), k.h), Triple("activations", parts[3].toFloat(), k.c)), (w + grad + o + act).toFloat()) { "${"%.1f".format(it)} GB" }
    Slide("GPUs", g.toFloat(), 0f..5f, steps = 5, show = { "${1 shl it.roundToInt()}" }) { g = int(it) }; Note(note); Say("A 7B model, 4 sequences of 2048 tokens per step. Rough numbers for comparing plans.", Type.small, k.muted)
    Gap(26); Rule(); Gap(18); Say("Ring all-reduce", Type.title); Say("Four GPUs must end up with the sum of all gradients. Each passes one quarter to its neighbour at a time.", Type.small, k.muted); Gap()
    val R = 4; val have = Array(R) { r -> Array(R) { mutableSetOf(r) } }; for (s in 0 until step) { val snap = Array(R) { r -> Array(R) { have[r][it].toSet() } }; for (r in 0 until R) { val to = (r + 1) % R; val c = if (s < 3) Math.floorMod(r - s, R) else Math.floorMod(r + 1 - (s - 3), R); if (s < 3) have[to][c].addAll(snap[r][c]) else { have[to][c].clear(); have[to][c].addAll(snap[r][c]) } } }
    for (r in 0 until R) Row(Modifier.padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) { Say("GPU $r", Type.codeSmall, k.muted, Modifier.width(52.dp)); for (c in 0 until R) { val n = have[r][c].size; val moving = step < 6 && c == (if (step < 3) Math.floorMod(r - step, R) else Math.floorMod(r + 1 - (step - 3), R)); val bg = k.heat(if (n == 1) .1f else n / 4f); Box(Modifier.weight(1f).padding(end = 3.dp).height(38.dp).background(bg).then(if (moving) Modifier.background(androidx.compose.ui.graphics.Color.Transparent) else Modifier), Alignment.Center) { Say(have[r][c].sorted().joinToString("+") + if (moving) " \u2193" else "", Type.codeSmall, k.on(bg)) } } }
    Gap(8); Slide("Round", step.toFloat(), 0f..6f, color = k.t, steps = 6, show = { "${it.toInt()} of 6" }) { step = int(it) }
    Note(when { step < 3 -> "Reduce-scatter: every quarter collects one more gradient per hop."; step == 3 -> "Each GPU now owns one finished quarter. Stop here and you have a reduce-scatter, which is all that ZeRO needs."; step < 6 -> "All-gather: the finished quarters travel around the ring."; else -> "Done. Each GPU sent 6 quarters, 1.5 times the gradient, and with more GPUs this never exceeds twice." })
    LabCode("import torch\nR = 4\ng = [torch.randn(8) for _ in range(R)]; want = sum(g)\nbuf = [list(x.clone().chunk(R)) for x in g]\nfor s in range(R - 1):                                 # reduce-scatter\n    send = [(r, (r - s) % R, buf[r][(r - s) % R].clone()) for r in range(R)]\n    for r, c, x in send: buf[(r + 1) % R][c] = buf[(r + 1) % R][c] + x\nfor s in range(R - 1):                                 # all-gather\n    send = [(r, (r + 1 - s) % R, buf[r][(r + 1 - s) % R].clone()) for r in range(R)]\n    for r, c, x in send: buf[(r + 1) % R][c] = x\nprint(all(torch.allclose(torch.cat(b), want) for b in buf))")
}
