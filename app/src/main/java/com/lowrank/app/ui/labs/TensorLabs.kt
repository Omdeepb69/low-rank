package com.lowrank.app.ui.labs

import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import java.util.Random
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

@Composable
fun MatmulLab() {
    val k = ink
    var n by remember { mutableIntStateOf(2) }; var m by remember { mutableIntStateOf(3) }; var p by remember { mutableIntStateOf(4) }; var m2 by remember { mutableIntStateOf(3) }; var step by remember { mutableIntStateOf(0) }
    val r = Random(4); val A = Array(6) { IntArray(6) { r.nextInt(5) - 1 } }; val B = Array(6) { IntArray(6) { r.nextInt(5) - 1 } }
    val fits = m == m2; val last = n * p - 1; val at = step.coerceIn(0, last); val i = at / p; val j = at % p
    fun y(a: Int, b: Int) = (0 until m).sumOf { A[a][it] * B[it][b] }
    Row(Modifier.fillMaxWidth()) {
        Spacer(Modifier.width((m * 28 + 14).dp))
        Column { Row { Say("W ", Type.codeBold, k.muted); ShapeText(listOf(m2, p)) }; Heat(m2, p, cell = 28.dp, scale = 5f, mark = { _, c -> if (fits && c == j) k.t else null }) { a, b -> B[a][b].toFloat() } }
    }
    Gap(10)
    Row {
        Column(Modifier.width((m * 28 + 14).dp)) { Heat(n, m, cell = 28.dp, scale = 5f, mark = { a, _ -> if (fits && a == i) k.b else null }) { a, b -> A[a][b].toFloat() }; Row { Say("X ", Type.codeBold, k.muted); ShapeText(listOf(n, m)) } }
        if (fits) Column { Heat(n, p, cell = 28.dp, scale = 12f, mark = { a, b -> if (a == i && b == j) k.text else null }, onTap = { a, b -> step = a * p + b }) { a, b -> if (a * p + b <= at) y(a, b).toFloat() else 0f }; Row { Say("X @ W ", Type.codeBold, k.muted); ShapeText(listOf(n, p)) } }
        else Column(Modifier.weight(1f)) { Say("Cannot multiply", Type.head, k.bad); Say("Each row of X holds $m numbers, but each column of W holds $m2. There is nothing to pair the extra ones with.", Type.small) }
    }
    Gap()
    if (fits) {
        Say((0 until m).joinToString(" + ") { "${A[i][it]}\u00b7${B[it][j]}" } + " = ${y(i, j)}", Type.codeBold)
        Say("Row $i of X with column $j of W gives entry ($i, $j).", Type.small, k.muted)
        if (last > 0) Slide("Step", at.toFloat(), 0f..last.toFloat(), color = k.t, steps = last, show = { "${it.toInt() + 1} of ${last + 1}" }) { step = int(it) }
    }
    Pair2({ Slide("Rows of X", n.toFloat(), 1f..5f, it, steps = 4, show = { "${it.toInt()}" }) { v -> n = int(v) } }, { Slide("Columns of X", m.toFloat(), 1f..5f, it, steps = 4, show = { "${it.toInt()}" }) { v -> m = int(v) } })
    Pair2({ Slide("Rows of W", m2.toFloat(), 1f..5f, it, steps = 4, show = { "${it.toInt()}" }) { v -> m2 = int(v) } }, { Slide("Columns of W", p.toFloat(), 1f..5f, it, steps = 4, show = { "${it.toInt()}" }) { v -> p = int(v) } })
    LabCode("import torch\nX = torch.tensor(${List(n) { a -> List(m) { A[a][it] } }})\nW = torch.tensor(${List(m2) { a -> List(p) { B[a][it] } }})\nprint(X.shape, W.shape)\nprint(X @ W)")
}

@Composable
fun BroadcastLab() {
    val k = ink; var a by remember { mutableStateOf("8, 1, 6") }; var b by remember { mutableStateOf("7, 1") }
    fun dims(s: String) = Regex("\\d+").findAll(s).map { it.value.toInt() }.toList().takeLast(5)
    val x = dims(a); val y = dims(b); val n = max(x.size, y.size)
    fun at(d: List<Int>, i: Int) = d.getOrNull(i - (n - d.size))
    val out = List(n) { i -> val p = at(x, i) ?: 1; val q = at(y, i) ?: 1; if (p == q || q == 1) p else if (p == 1) q else -1 }
    Pair2({ Entry(a, { a = it }, it, "8, 1, 6", Type.codeBold) }, { Entry(b, { b = it }, it, "7, 1", Type.codeBold) }); Gap(16)
    if (n > 0) Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        @Composable fun line(name: String, f: (Int) -> Pair<String, androidx.compose.ui.graphics.Color>) = Row { Say(name, Type.small, k.muted, Modifier.width(76.dp)); for (i in 0 until n) { val (t, c) = f(i); Say(t, Type.codeBold, c, Modifier.width(46.dp)) } }
        line("first") { i -> val v = at(x, i); (v?.toString() ?: "\u00b7") to (if (v == null || v == 1 && out[i] != 1) k.t else k.text) }
        line("second") { i -> val v = at(y, i); (v?.toString() ?: "\u00b7") to (if (v == null || v == 1 && out[i] != 1) k.t else k.text) }
        Rule(Modifier.width((76 + 46 * n).dp))
        line("result") { i -> (if (out[i] < 0) "\u2717" else "${out[i]}") to if (out[i] < 0) k.bad else k.good }
    }
    val bad = out.indexOf(-1)
    if (bad >= 0) Note("These do not fit: ${at(x, bad)} against ${at(y, bad)}. Sizes must be equal, or one of them must be 1 or missing.")
    else Note("Amber sizes are stretched. No memory is copied: a stretched axis simply gets stride 0. The result holds ${out.fold(1L) { p, q -> p * q }} numbers.")
    if (x.size == y.size + 1 && bad < 0 && x.size == 2 && x[0] == x[1]) Note("Careful with square shapes: a vector of ${y[0]} always aligns with the *last* axis, even if you meant the rows.")
    LabCode("import torch\na = torch.zeros(${x.joinToString()})\nb = torch.zeros(${y.joinToString()})\ntry:\n    print((a + b).shape)\nexcept RuntimeError as e:\n    print('error:', e)")
}

private class View(val name: String, val code: String, val shape: List<Int>, val stride: List<Int>, val offset: Int = 0, val note: String)

@Composable
fun StridesLab() {
    val k = ink
    val views = remember { listOf(
        View("view(3, 4)", "x.view(3, 4)", listOf(3, 4), listOf(4, 1), 0, "Move one row down and you jump 4 places in memory. Move one column right and you jump 1."),
        View("then .T", "x.view(3, 4).T", listOf(4, 3), listOf(1, 4), 0, "Transposing only swaps the strides. No number moves. Memory is no longer read in order, so view() refuses from here on and reshape() has to copy."),
        View("view(2, 6)", "x.view(2, 6)", listOf(2, 6), listOf(6, 1), 0, "The same memory with a different row length."),
        View("[:, ::2]", "x.view(3, 4)[:, ::2]", listOf(3, 2), listOf(4, 2), 0, "Slicing with a step doubles a stride. This is still the same memory: writing to it changes x."),
        View("[1:, 1:3]", "x.view(3, 4)[1:, 1:3]", listOf(2, 2), listOf(4, 1), 5, "A block starts at an offset of 5 and keeps the strides of its parent."),
        View("expand", "x[:4].view(1, 4).expand(3, 4)", listOf(3, 4), listOf(0, 1), 0, "A stride of 0 reads the same row again and again. Three rows, but only four numbers exist."),
        View("heads", "x.view(2, 3, 2).transpose(0, 1).reshape(3, 4)", listOf(3, 4), listOf(-1), 0, "This one cannot be written with strides, so reshape() copies into new memory. Splitting attention heads and merging them back does exactly this."),
    ) }
    var v by remember { mutableStateOf(views[0]) }; var sel by remember { mutableStateOf(1 to 2) }
    val copy = v.stride[0] == -1
    fun mem(i: Int, j: Int): Int = if (copy) { val q = j / 2; val r = j % 2; q * 6 + i * 2 + r } else v.offset + i * v.stride[0] + j * v.stride[1]
    val (r, c) = v.shape; val si = sel.first.coerceAtMost(r - 1); val sj = sel.second.coerceAtMost(c - 1)
    Pick(views, v, { it.name }) { v = it }; Gap(16)
    Say("Memory", Type.small, k.muted); Gap(4)
    Heat(1, 12, maxCell = 30.dp, cell = 30.dp, signed = false, scale = 14f, mark = { _, j -> if (j == mem(si, sj)) k.text else null }) { _, j -> j.toFloat() }
    Gap(16); Row { Say("What you see  ", Type.small, k.muted); ShapeText(v.shape, style = Type.codeBold); if (!copy) Say("  strides (${v.stride.joinToString(", ")})", Type.code, k.muted) }; Gap(4)
    Heat(r, c, cell = 44.dp, signed = false, scale = 14f, mark = { i, j -> if (i == si && j == sj) k.text else null }, onTap = { i, j -> sel = i to j }) { i, j -> mem(i, j).toFloat() }
    Gap()
    if (!copy) Say("[$si, $sj] reads ${v.offset} + $si\u00b7${v.stride[0]} + $sj\u00b7${v.stride[1]} = ${mem(si, sj)}", Type.codeBold) else Say("[$si, $sj] was copied from place ${mem(si, sj)}", Type.codeBold)
    Note(v.note)
    LabCode("import torch\nx = torch.arange(12)\ny = ${v.code}\nprint(y)\nprint('strides', y.stride(), 'offset', y.storage_offset())\nprint('contiguous', y.is_contiguous())\nprint('same memory', y.storage().data_ptr() == x.storage().data_ptr())")
}

/** One-sided Jacobi SVD. Returns U, singular values, V with columns sorted by size. */
fun svd(a: Array<FloatArray>): Triple<Array<FloatArray>, FloatArray, Array<FloatArray>> {
    val m = a.size; val n = a[0].size; val u = Array(m) { a[it].copyOf() }; val v = Array(n) { i -> FloatArray(n) { if (it == i) 1f else 0f } }
    repeat(40) {
        var off = 0f
        for (p in 0 until n) for (q in p + 1 until n) {
            var al = 0f; var be = 0f; var ga = 0f
            for (i in 0 until m) { al += u[i][p] * u[i][p]; be += u[i][q] * u[i][q]; ga += u[i][p] * u[i][q] }
            if (abs(ga) < 1e-9f || abs(ga) <= 1e-7f * sqrt(al * be)) continue
            off += abs(ga); val z = (be - al) / (2 * ga); val t = (if (z >= 0) 1f else -1f) / (abs(z) + sqrt(1 + z * z)); val c = 1 / sqrt(1 + t * t); val s = c * t
            for (i in 0 until m) { val x = u[i][p]; u[i][p] = c * x - s * u[i][q]; u[i][q] = s * x + c * u[i][q] }
            for (i in 0 until n) { val x = v[i][p]; v[i][p] = c * x - s * v[i][q]; v[i][q] = s * x + c * v[i][q] }
        }
        if (off < 1e-6f) return@repeat
    }
    val s = FloatArray(n) { j -> sqrt((0 until m).sumOf { (u[it][j] * u[it][j]).toDouble() }).toFloat() }
    val o = s.indices.sortedByDescending { s[it] }
    return Triple(Array(m) { i -> FloatArray(n) { j -> if (s[o[j]] > 1e-9f) u[i][o[j]] / s[o[j]] else 0f } }, FloatArray(n) { s[o[it]] }, Array(n) { i -> FloatArray(n) { j -> v[i][o[j]] } })
}

@Composable
fun LowRankLab() {
    val k = ink; val N = 24; var kind by remember { mutableStateOf("Letter") }; var r by remember { mutableIntStateOf(2) }
    val img = remember(kind) { val g = Random(1); Array(N) { y -> FloatArray(N) { x -> when (kind) {
        "Letter" -> if (x in 5..8 && y in 3..20 || y in 3..6 && x in 5..18 || y in 10..13 && x in 5..15) 1f else 0f
        "Smooth" -> (.5f + .5f * kotlin.math.sin(x * .35f) * kotlin.math.cos(y * .22f)) * (1 - .3f * y / N)
        "Circle" -> { val d = sqrt(((x - 11.5f) * (x - 11.5f) + (y - 11.5f) * (y - 11.5f))); if (d in 5f..9f) 1f else 0f }
        else -> g.nextFloat() } } } }
    val (u, s, v) = remember(img) { svd(img) }
    val rec = remember(img, r) { Array(N) { y -> FloatArray(N) { x -> var a = 0f; for (q in 0 until r) a += u[y][q] * s[q] * v[x][q]; a } } }
    val total = s.sumOf { (it * it).toDouble() }; val kept = (0 until r).sumOf { (s[it] * s[it]).toDouble() } / total
    Pick(listOf("Letter", "Smooth", "Circle", "Noise"), kind, { it }) { kind = it }; Gap(14)
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Column(Modifier.weight(1f)) { Heat(N, N, Modifier.fillMaxWidth(), maxCell = 14.dp, cell = 14.dp, signed = false, scale = 1f, values = false) { i, j -> img[i][j] }; Say("original", Type.small, k.muted) }
        Column(Modifier.weight(1f)) { Heat(N, N, Modifier.fillMaxWidth(), maxCell = 14.dp, cell = 14.dp, signed = false, scale = 1f, values = false) { i, j -> rec[i][j].coerceIn(0f, 1f) }; Say("rank $r", Type.small, k.t) }
    }
    Slide("Rank", r.toFloat(), 1f..24f, color = k.t, steps = 23, show = { "${it.toInt()}" }) { r = int(it) }
    Say("Singular values", Type.small, k.muted); Heat(1, N, Modifier.fillMaxWidth(), maxCell = 14.dp, cell = 14.dp, signed = false, values = false, mark = { _, j -> if (j < r) k.t else null }) { _, j -> s[j] }
    Gap(10); Say("${r * 2 * N} numbers instead of ${N * N}, ${"%.1f".format(kept * 100)}% of the energy", Type.codeBold)
    Note(if (kind == "Noise") "Noise has no strong directions, so every singular value matters and low rank fails. Compression works only where there is structure." else if (kind == "Circle") "A circle needs more directions than a letter made of straight strokes, because no row is a multiple of another." else "A few directions carry nearly everything. LoRA bets that the *change* a model needs while fine-tuning looks like this.")
    LabCode("import torch\nN, r = 24, $r\ny, x = torch.meshgrid(torch.arange(N).float(), torch.arange(N).float())\nM = ${when (kind) { "Smooth" -> "(.5 + .5 * torch.sin(x * .35) * torch.cos(y * .22)) * (1 - .3 * y / N)"; "Circle" -> "(((x - 11.5)**2 + (y - 11.5)**2).sqrt().sub(7).abs() <= 2).float()"; "Letter" -> "(((x >= 5) & (x <= 8) & (y >= 3) & (y <= 20)) | ((y >= 3) & (y <= 6) & (x >= 5) & (x <= 18)) | ((y >= 10) & (y <= 13) & (x >= 5) & (x <= 15))).float()"; else -> "torch.rand(N, N)" }}\nU, S, V = torch.svd(M)\nMr = U[:, :r] * S[:r] @ V[:, :r].T\nprint('kept energy', (S[:r]**2).sum().item() / (S**2).sum().item())\nprint('largest error', (M - Mr).abs().max().item())\nimport lab; lab.show(Mr, 'rank ' + str(r))")
}
