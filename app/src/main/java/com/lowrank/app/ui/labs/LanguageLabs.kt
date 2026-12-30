package com.lowrank.app.ui.labs

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.lowrank.app.ui.kit.*
import java.util.Random
import kotlin.math.*
import kotlin.math.log2

/** Reports the finger position while it is down. */
@Composable
fun Modifier.dragPoint(onMove: (Offset, IntSize) -> Unit): Modifier { val f by rememberUpdatedState(onMove); return this.pointerInput(Unit) { awaitEachGesture { val d = awaitFirstDown(); d.consume(); f(d.position, size); while (true) { val e = awaitPointerEvent().changes.first(); if (!e.pressed) break; e.consume(); f(e.position, size) } } } }

/** Draggable arrows on a plane of [-r, r]. */
@Composable
fun Plane(points: List<Triple<String, Offset, androidx.compose.ui.graphics.Color>>, r: Float, modifier: Modifier = Modifier, fixed: List<Pair<String, Offset>> = emptyList(), weights: FloatArray? = null, onMove: (Int, Offset) -> Unit) {
    val k = ink; val tm = rememberTextMeasurer(); var held by remember { mutableIntStateOf(-1) }; val now by rememberUpdatedState(points); val f by rememberUpdatedState(onMove)
    Canvas(modifier.fillMaxWidth().aspectRatio(1.3f).pointerInput(points.size) { awaitEachGesture { val d = awaitFirstDown(); d.consume(); val u = size.height / (2 * r); fun inv(o: Offset) = Offset((o.x - size.width / 2) / u, -(o.y - size.height / 2) / u)
        held = now.indices.minBy { (now[it].second - inv(d.position)).getDistance() }; while (true) { val e = awaitPointerEvent().changes.first(); if (!e.pressed) break; e.consume(); val p = inv(e.position); f(held, Offset((p.x * 20).roundToInt() / 20f, (p.y.coerceIn(-r, r) * 20).roundToInt() / 20f)) }; held = -1 } }) {
        drawRect(k.raised); val u = size.height / (2 * r); val o = center; fun p(q: Offset) = Offset(o.x + q.x * u, o.y - q.y * u)
        drawLine(k.line, Offset(0f, o.y), Offset(size.width, o.y)); drawLine(k.line, Offset(o.x, 0f), Offset(o.x, size.height))
        fixed.forEach { (n, q) -> drawCircle(k.muted, 2.5.dp.toPx(), p(q)); label(tm, n, p(q) + Offset(7.dp.toPx(), 0f), k.muted, Type.codeSmall, 0f, .5f) }
        points.forEachIndexed { i, (n, q, c) -> val w = weights?.getOrNull(i); drawLine(c.copy(alpha = if (w == null) 1f else .35f + .65f * w), o, p(q), (if (w == null) 2.5f else 1.5f + 6 * w).dp.toPx()); drawCircle(c, (if (i == held) 9 else 6).dp.toPx(), p(q)); label(tm, n, p(q) + Offset(10.dp.toPx(), -9.dp.toPx()), k.text, Type.codeBold, 0f, .5f) }
    }
}

private val WORDS = listOf("king" to Offset(1.5f, 1.7f), "queen" to Offset(.4f, 1.9f), "man" to Offset(1.6f, .5f), "woman" to Offset(.5f, .7f), "apple" to Offset(-1.4f, -.7f), "pear" to Offset(-1.6f, -1.1f), "the" to Offset(-.1f, -.25f), "Paris" to Offset(-1.7f, 1.2f))
@Composable
fun EmbeddingLab() {
    val k = ink; var a by remember { mutableStateOf(Offset(1.1f, .9f)) }; var b by remember { mutableStateOf(Offset(.8f, -.6f)) }; var how by remember { mutableStateOf("cosine") }
    fun dot(p: Offset, q: Offset) = p.x * q.x + p.y * q.y
fun cos(p: Offset, q: Offset) = dot(p, q) / (p.getDistance() * q.getDistance() + 1e-6f)
    Plane(listOf(Triple("a", a, k.t), Triple("b", b, k.b)), 2.2f, fixed = WORDS) { i, o -> if (i == 0) a = o else b = o }; Gap()
    Say("a\u00b7b ${num(dot(a, b))}   cosine ${num(cos(a, b))}   distance ${num((a - b).getDistance())}", Type.codeBold); Gap(10)
    Pick(listOf("dot product", "cosine", "distance"), how, { it }) { how = it }
    Say("Words closest to a", Type.small, k.muted, Modifier.padding(top = 12.dp, bottom = 6.dp))
    WORDS.map { (n, q) -> n to when (how) { "cosine" -> cos(a, q); "distance" -> -(a - q).getDistance(); else -> dot(a, q) } }.sortedByDescending { it.second }.take(4).forEach { (n, s) -> Row { Say(n, Type.body, modifier = Modifier.width(90.dp)); Say(num(if (how == "distance") -s else s), Type.code, k.muted) } }
    val target = WORDS[0].second - WORDS[2].second + WORDS[3].second; Gap(); Quiet("Put a at king \u2212 man + woman") { a = target }
    Note(when (how) { "dot product" -> "The dot product rewards long vectors. A frequent word with a long vector can win even when its direction is a little off."; "cosine" -> "Cosine looks only at direction. Double the length of a and nothing changes."; else -> "Distance punishes different lengths. For vectors of length 1 it gives the same ranking as cosine." })
    LabCode("import torch, torch.nn.functional as F\nwords = ${WORDS.map { "'${it.first}'" }}\nE = torch.tensor([${WORDS.joinToString { "[${it.second.x}, ${it.second.y}]" }}])\na = torch.tensor([${a.x}, ${a.y}])\nfor name, s in dict(dot=E @ a, cosine=F.cosine_similarity(E, a[None]), distance=-(E - a).norm(dim=1)).items():\n    print(f'{name:9}', [words[i] for i in s.argsort(descending=True)[:4]])")
}

@Composable
fun AttentionLab() {
    val k = ink; val toks = listOf("the", "cat", "sat", "down", "here"); val keys = remember { mutableStateListOf(Offset(.3f, .2f), Offset(1.5f, .6f), Offset(-.6f, 1.3f), Offset(-1.1f, -.6f), Offset(.4f, -1.4f)) }; val qs = remember { mutableStateListOf(Offset(.6f, .3f), Offset(.9f, .9f), Offset(1.5f, .2f), Offset(-.5f, 1.2f), Offset(-.9f, -.9f)) }
    var row by remember { mutableIntStateOf(2) }; var temp by remember { mutableFloatStateOf(1f) }; var mask by remember { mutableStateOf(false) }; var heads by remember { mutableStateOf(false) }; val cols = listOf(k.b, k.t, k.c, k.h, k.s)
    fun weights(q: Offset, r: Int, second: Boolean = false): FloatArray { val z = FloatArray(5) { j -> if (mask && j > r) Float.NEGATIVE_INFINITY else { val a = keys[j]; (if (second) q.x * -a.y + q.y * a.x else q.x * a.x + q.y * a.y) / sqrt(2f) } }; return softmax(z, temp) }
    Say("Query of", Type.small, k.muted); Gap(4); Pick(toks.indices.toList(), row, { toks[it] }) { row = it }; Gap()
    val w = weights(qs[row], row)
    Plane(keys.mapIndexed { i, o -> Triple(toks[i], o, cols[i]) } + Triple("query", qs[row], k.text), 1.9f, weights = w + floatArrayOf(.5f)) { i, o -> if (i < 5) keys[i] = o else qs[row] = o }
    Gap(); Say("What \"${toks[row]}\" collects", Type.small, k.muted)
    Canvas(Modifier.fillMaxWidth().height(26.dp).padding(top = 4.dp)) { var x = 0f; w.forEachIndexed { i, v -> drawRect(cols[i], Offset(x, 0f), Size(size.width * v, size.height)); x += size.width * v } }
    Row(Modifier.padding(top = 4.dp)) { toks.indices.forEach { Say("${toks[it]} ${(w[it] * 100).roundToInt()}%", Type.codeSmall, cols[it], Modifier.weight(1f)) } }; Gap(14)
    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) { @Composable fun mat(m: Modifier, second: Boolean) = Column(m) { Say(if (heads) (if (second) "head 2" else "head 1") else "all weights, one row per query", Type.small, k.muted); Gap(4); Heat(5, 5, Modifier.fillMaxWidth(), cell = 40.dp, maxCell = 40.dp, signed = false, scale = 1f, rowNames = toks, mark = { i, _ -> if (i == row) k.text else null }, onTap = { i, _ -> row = i }) { i, j -> weights(qs[i], i, second)[j] } }
        mat(Modifier.weight(1f), false); if (heads) mat(Modifier.weight(1f), true) }
    Slide("Temperature", temp, .05f..3f) { temp = it }; Row(horizontalArrangement = Arrangement.spacedBy(20.dp)) { Toggle("Causal mask", mask) { mask = it }; Toggle("Second head", heads) { heads = it } }
    Note(when { mask && row == 0 -> "The first token can see only itself, so it always gets weight 1 on its own value, whatever its query says."; w.max() > .9f -> "Nearly one-hot: the softmax has saturated. Small changes of the query now change almost nothing, so its gradient is close to zero."; temp > 2 -> "A high temperature flattens the weights towards a plain average."; heads -> "The second head compares the same vectors after a turn by 90 degrees. Another projection, another notion of relevance."; else -> "Longer keys attract more weight, because the dot product grows with length. Drag one outwards to see it." })
    fun list(l: List<Offset>) = l.joinToString { "[${it.x}, ${it.y}]" }
    LabCode("import torch, lab\nQ = torch.tensor([${list(qs)}])\nK = torch.tensor([${list(keys)}])\nscores = Q @ K.T / 2 ** 0.5\n${if (mask) "scores = scores.masked_fill(torch.ones(5, 5).triu(1).bool(), float('-inf'))\n" else ""}W = (scores / ${num(temp)}).softmax(-1)\nprint(W)\nprint('rows sum to', W.sum(-1))\nlab.show(W, 'weights')")
}

@Composable
fun PositionLab() {
    val k = ink; var kind by remember { mutableStateOf("Sinusoids") }; var p by remember { mutableIntStateOf(8) }; var d by remember { mutableIntStateOf(5) }; val T = 32; val C = 16
    fun pe(t: Int, c: Int): Float { val w = 10000f.pow(-(c / 2 * 2) / C.toFloat()); return if (c % 2 == 0) sin(t * w) else cos(t * w) }
    Pick(listOf("Sinusoids", "RoPE", "ALiBi"), kind, { it }) { kind = it }; Gap(14)
    when (kind) {
        "Sinusoids" -> { Heat(C, T, Modifier.fillMaxWidth(), cell = 14.dp, maxCell = 14.dp, scale = 1f, values = false, mark = { _, t -> if (t == p) k.text else null }) { c, t -> pe(t, c) }; Row { Say("position", Type.small, k.t, Modifier.weight(1f)); Say("features from top to bottom", Type.small, k.c) }; Gap()
            Say("Similarity of position $p with every other", Type.small, k.muted); Lines(listOf(Series("dot product", k.t, FloatArray(T) { it.toFloat() }, FloatArray(T) { t -> (0 until C).sumOf { (pe(t, it) * pe(p, it)).toDouble() }.toFloat() })), marker = p.toFloat(), height = 130.dp); Slide("Position", p.toFloat(), 0f..31f, color = k.t, steps = 31, show = { "${it.toInt()}" }) { p = int(it) }
            Note("Fast waves on top, slow ones below, like the digits of a clock. Move the position: the hump moves along with the same shape, because the dot product depends only on the distance.") }
        "RoPE" -> { val pairs = 4; Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { for (i in 0 until pairs) { val w = 10000f.pow(-i / pairs.toFloat()); Column(Modifier.weight(1f)) { Canvas(Modifier.fillMaxWidth().aspectRatio(1f)) { val r = size.width / 2 * .85f; drawCircle(k.line, r, style = Stroke(1.dp.toPx())); fun ray(a: Float, c: androidx.compose.ui.graphics.Color) = drawLine(c, center, center + Offset(cos(a) * r, -sin(a) * r), 3.dp.toPx())
ray(.4f + p * w, k.b); ray(.4f + (p + d) * w, k.t) }; Say("angle ${num(d * w)}", Type.codeSmall, k.muted) } } }
            Row(Modifier.padding(top = 6.dp)) { Say("query at $p", Type.codeBold, k.b, Modifier.weight(1f)); Say("key at ${p + d}", Type.codeBold, k.t, Modifier.weight(1f)) }
            val score = (0 until pairs).sumOf { cos(d * 10000f.pow(-it / pairs.toFloat())).toDouble() }; Say("query \u00b7 key = ${num(score.toFloat())}", Type.codeBold); Slide("Shift both", p.toFloat(), 0f..100f, color = k.b, show = { "${it.toInt()}" }) { p = int(it).coerceAtMost(100) }; Slide("Distance between them", d.toFloat(), 0f..40f, color = k.t, show = { "${it.toInt()}" }) { d = int(it) }
            Note("Each pair of features is a clock hand, turned by position times its own speed. Shift both and every pair turns together: the angle between them, and so the score, **does not change**. Only the distance counts.") }
        else -> { val sl = listOf(.5f, .25f, .125f, .0625f); val N = 10; Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) { sl.take(2).forEachIndexed { h, m -> Column(Modifier.weight(1f)) { Say("head ${h + 1}, slope $m", Type.codeSmall, k.h); Heat(N, N, Modifier.fillMaxWidth(), cell = 20.dp, maxCell = 20.dp, scale = 5f, values = false) { q, j -> if (j > q) 0f else -m * (q - j) } } } }; Gap()
            Say("Weight on the past when all contents are equal", Type.small, k.muted); Lines(sl.mapIndexed { h, m -> Series("head ${h + 1}", k.series[h], FloatArray(T) { it.toFloat() }, softmax(FloatArray(T) { -m * it })) }, height = 150.dp, xName = "distance back")
            Note("Nothing is added to the embeddings. A penalty that grows with distance is added to the scores, with a different slope per head: steep heads read nearby words, flat heads read far back.") }
    }
    LabCode(when (kind) { "Sinusoids" -> "import torch, math, lab\nT, C = 32, 16\nt = torch.arange(T).float()[:, None]\nw = torch.exp(-math.log(10000) * torch.arange(0, C, 2) / C)\npe = torch.zeros(T, C); pe[:, 0::2] = torch.sin(t * w); pe[:, 1::2] = torch.cos(t * w)\nlab.show(pe.T, 'encoding')\nfor i, s in enumerate(pe @ pe[${p.coerceAtMost(31)}]): lab.log(i, similarity=s.item())"
        "RoPE" -> "import torch\ndef rope(x, pos):\n    C = x.size(-1); w = 10000 ** (-torch.arange(0, C, 2) / C)\n    a, b = x[..., 0::2], x[..., 1::2]; c, s = torch.cos(pos * w), torch.sin(pos * w)\n    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)\nq, k = torch.randn(8), torch.randn(8)\nfor shift in (0, $p, 1000):\n    print(shift, (rope(q, shift) @ rope(k, shift + $d)).item())"
        else -> "import torch, lab\nT, H = 10, 4\nm = 2.0 ** -torch.arange(1, H + 1)\ndist = (torch.arange(T)[:, None] - torch.arange(T)[None]).clamp(min=0)\nbias = -m[:, None, None] * dist                  # (H, T, T)\nprint(bias.shape); lab.show(bias[0], 'head 1')" })
}

@Composable
fun BpeLab() {
    val k = ink; var text by remember { mutableStateOf("the cat sat on the mat and the rat sat on the cat") }; var n by remember { mutableIntStateOf(6) }
    val (toks, merges) = remember(text, n) { var seq = text.map { if (it == ' ') "\u2423" else it.toString() }; val ms = ArrayList<Triple<String, String, Int>>(); repeat(n) { val c = LinkedHashMap<Pair<String, String>, Int>(); for (i in 0 until seq.size - 1) { if (seq[i + 1].startsWith("\u2423")) continue; val p = seq[i] to seq[i + 1]; c[p] = (c[p] ?: 0) + 1 }; val b = c.maxByOrNull { it.value } ?: return@repeat; if (b.value < 2) return@repeat; ms.add(Triple(b.key.first, b.key.second, b.value)); val o = ArrayList<String>(); var i = 0; while (i < seq.size) { if (i < seq.size - 1 && seq[i] == b.key.first && seq[i + 1] == b.key.second) { o.add(seq[i] + seq[i + 1]); i += 2 } else o.add(seq[i++]) }; seq = o }; seq to ms }
    Entry(text, { text = it.take(240) }, Modifier.fillMaxWidth(), "Type something", Type.body, single = false); Gap()
    val ids = toks.distinct(); FlowRow(horizontalArrangement = Arrangement.spacedBy(3.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) { toks.forEach { t -> val c = k.series[ids.indexOf(t) % 6]; Box(Modifier.background(c.copy(alpha = if (t.length > 1) .34f else .13f)).padding(horizontal = 5.dp, vertical = 3.dp)) { Say(t, Type.code) } } }
    Gap(); Say("${text.length} characters, ${toks.size} tokens, vocabulary of ${text.toSet().size + merges.size}", Type.codeBold); Slide("Merges", n.toFloat(), 0f..30f, color = k.t, steps = 30, show = { "${it.toInt()}" }) { n = int(it) }
    merges.takeLast(6).forEachIndexed { i, (a, b, c) -> Say("${merges.size - minOf(6, merges.size) + i + 1}.  $a + $b, seen $c times", Type.code, k.muted) }
    Note(if (merges.size < n) "No pair appears twice any more, so training stops by itself." else "Merges never cross into the next word here, as in GPT-2. Type a rare word, or another language, and count the tokens: text unlike the training data costs more.")
    LabCode("from collections import Counter\ntext = ${"\"" + text.replace("\\", "").replace("\"", "'").replace("\n", " ") + "\""}\nseq = ['_' if c == ' ' else c for c in text]\nfor step in range($n):\n    pairs = Counter((a, b) for a, b in zip(seq, seq[1:]) if not b.startswith('_'))\n    if not pairs: break\n    (a, b), count = pairs.most_common(1)[0]\n    if count < 2: break\n    out, i = [], 0\n    while i < len(seq):\n        if seq[i:i + 2] == [a, b]: out.append(a + b); i += 2\n        else: out.append(seq[i]); i += 1\n    seq = out\n    print(step + 1, repr(a + b), count, len(seq))\nprint(seq)")
}

@Composable
fun SamplingLab() {
    val k = ink; val words = listOf("mat", "floor", "sofa", "roof", "bed", "chair", "moon", "idea", "of", "xyz"); val z = floatArrayOf(4.2f, 3.4f, 3.1f, 2.4f, 2.2f, 2f, .6f, -.4f, -1f, -3f); var t by remember { mutableFloatStateOf(1f) }; var topk by remember { mutableIntStateOf(10) }; var topp by remember { mutableFloatStateOf(1f) }; val hits = remember { mutableStateListOf(*Array(10) { 0 }) }; val r = remember { Random() }
    val p = softmax(z, max(t, .02f)); val keep = BooleanArray(10) { it < topk }; var cum = 0f; val renorm = p.take(topk).sum(); for (i in 0 until topk) { if (cum >= topp && i > 0) keep[i] = false; cum += p[i] / renorm }; val s = p.filterIndexed { i, _ -> keep[i] }.sum(); val q = FloatArray(10) { if (keep[it]) p[it] / s else 0f }
    Say("The cat sat on the \u2026", Type.title); Gap(); val n = hits.sum()
    words.forEachIndexed { i, w -> Row(Modifier.padding(vertical = 3.dp), verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) { Say(w, Type.body, if (keep[i]) k.text else k.muted, Modifier.width(62.dp)); Canvas(Modifier.weight(1f).height(18.dp)) { drawRect(k.raised, size = Size(size.width * softmax(z)[i], size.height)); drawRect(k.t, size = Size(size.width * q[i], size.height * .62f)); if (n > 0) drawRect(k.b, Offset(0f, size.height * .72f), Size(size.width * hits[i] / n, size.height * .28f)) }; Say("${"%.1f".format(q[i] * 100)}%", Type.codeSmall, k.muted, Modifier.width(52.dp).padding(start = 8.dp)) } }
    val ent = -q.filter { it > 0 }.sumOf { (it * ln(it)).toDouble() }; Gap(8); Say("Like choosing among ${"%.1f".format(exp(ent))} equal options", Type.codeBold)
    Slide("Temperature", t, 0f..2.5f) { t = it; hits.indices.forEach { hits[it] = 0 } }; Pair2({ Slide("Top-k", topk.toFloat(), 1f..10f, it, steps = 9, show = { "${it.toInt()}" }) { v -> topk = int(v) } }, { Slide("Top-p", topp, .1f..1f, it) { v -> topp = v } })
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) { Quiet("Draw 1") { hits[draw(q, r)]++ }; Quiet("Draw 200") { repeat(200) { hits[draw(q, r)]++ } } }
    Note(if (t < .3f) "Almost greedy: the same word every time. In long texts this tends to loop." else if (t > 1.6f) "Now nonsense gets real probability. Top-p cuts that tail and still leaves many good words." else "Top-k keeps a fixed number of words. Top-p adapts: few when the model is sure, many when it is not.")
    LabCode("import torch\nz = torch.tensor(${z.toList()})\np = (z / ${num(max(t, .02f))}).softmax(-1)\ns, i = p.sort(descending=True)\ns[$topk:] = 0; s = s / s.sum()\ns[s.cumsum(-1) - s >= ${num(topp)}] = 0\nq = torch.zeros_like(p).scatter(0, i, s / s.sum())\nprint(q)\nprint('counts', torch.multinomial(q, 200, replacement=True).bincount(minlength=10))")
}
private fun draw(q: FloatArray, r: Random): Int { var u = r.nextFloat(); q.forEachIndexed { i, p -> u -= p; if (u < 0) return i }; return q.indexOfLast { it > 0 } }

@Composable
fun BlockLab() {
    val k = ink; var pre by remember { mutableStateOf("GPT-2 small") }; var T by remember { mutableIntStateOf(1024) }; var C by remember { mutableIntStateOf(768) }; var H by remember { mutableIntStateOf(12) }; var G by remember { mutableIntStateOf(12) }; var L by remember { mutableIntStateOf(12) }; var V by remember { mutableIntStateOf(50257) }; var glu by remember { mutableStateOf(false) }; var tied by remember { mutableStateOf(true) }; var ff by remember { mutableIntStateOf(3072) }
    fun set(n: String) { pre = n; when (n) { "GPT-2 small" -> { T = 1024; C = 768; H = 12; G = 12; L = 12; V = 50257; glu = false; tied = true; ff = 3072 }; "Llama 3 8B" -> { T = 8192; C = 4096; H = 32; G = 8; L = 32; V = 128256; glu = true; tied = false; ff = 14336 }; else -> { T = 64; C = 64; H = 4; G = 4; L = 2; V = 61; glu = false; tied = true; ff = 256 } } }
    val c = C.toDouble(); val hd = C / H; val qkv = c * (H + 2 * G) * hd; val proj = c * c; val mlp = if (glu) 3 * c * ff else 2 * c * ff; val emb = V * c; val head = if (tied) 0.0 else emb; val per = qkv + proj + mlp; val total = L * per + emb + head
    val fAtt = T * (qkv + proj) * 2; val fScore = 2.0 * T * T * c * 2; val fMlp = 2 * T * mlp; val fHead = 2.0 * T * c * V; val fl = L * (fAtt + fScore + fMlp) + fHead
    Pick(listOf("Phone-size", "GPT-2 small", "Llama 3 8B"), pre, { it }) { set(it) }; Gap(14)
    @Composable fun line(n: String, dims: List<Any>, names: List<String>, p: Double, note: String = "") = Column(Modifier.fillMaxWidth().padding(vertical = 6.dp)) { Row { Say(n, Type.body, modifier = Modifier.weight(1f)); ShapeText(dims, names) }; if (p > 0 || note.isNotEmpty()) Say((if (p > 0) "${big(p)} parameters" else "") + (if (p > 0 && note.isNotEmpty()) ", " else "") + note, Type.small, k.muted) }
    line("Token embedding", listOf("B", T, C), listOf("B", "T", "C"), emb); Rule()
    Say("$L blocks, each", Type.smallBold, k.act, Modifier.padding(top = 8.dp)); line("Queries", listOf("B", H, T, hd), listOf("B", "H", "T", "C"), c * c); line(if (G == H) "Keys and values" else "Keys and values, $G shared", listOf("B", G, T, hd), listOf("B", "H", "T", "C"), 2 * c * G * hd); line("Scores", listOf("B", H, T, T), listOf("B", "H", "T", "T"), 0.0, "${big(H.toDouble() * T * T)} numbers per example, never stored by FlashAttention"); line("Output projection", listOf("B", T, C), listOf("B", "T", "C"), proj); line(if (glu) "SwiGLU" else "Feed-forward", listOf("B", T, ff), listOf("B", "T", "C"), mlp, "the widest point"); Rule(); line("Logits", listOf("B", T, V), listOf("B", "T", "V"), head, if (tied) "shares the embedding matrix" else "")
    Gap(); Say("${big(total)} parameters, ${big(fl)} FLOPs forward", Type.title); Gap(); Say("Where the work goes", Type.small, k.muted); Gap(6)
    Parts(listOf(Triple("projections", (L * fAtt / fl).toFloat(), k.c), Triple("scores", (L * fScore / fl).toFloat(), k.t), Triple("feed-forward", (L * fMlp / fl).toFloat(), k.h), Triple("logits", (fHead / fl).toFloat(), k.v)), 1f) { "${"%.0f".format(it * 100)}%" }
    Slide("Sequence length", log2(T.toFloat()), 4f..17f, color = k.t, steps = 13, show = { "${2.0.pow(it.toDouble()).toInt()}" }) { T = 1 shl int(it) }
    Pair2({ Slide("Heads", log2(H.toFloat()), 0f..6f, it, k.h, show = { "$H" }) { v -> val h = 1 shl int(v); if (C % h == 0) { H = h; if (G > h || h % G != 0) G = h } } }, { Slide("Layers", L.toFloat(), 1f..80f, it, steps = 79, show = { "${it.toInt()}" }) { v -> L = int(v) } })
    Note("Slide the length up. Parameters stay the same, but the scores grow with T\u00b2 and overtake everything else. Now change the heads: the parameter count of queries does not move, because heads only cut C into pieces.")
    LabCode("C, H, G, L, V, ff, T = $C, $H, $G, $L, $V, $ff, $T\nqkv = C * (H + 2 * G) * (C // H)\nproj = C * C\nmlp = ${if (glu) 3 else 2} * C * ff\ntotal = L * (qkv + proj + mlp) + V * C${if (tied) "" else " * 2"}\nprint(f'{total:,} parameters, without norms, biases and position tables')\nflops = L * 2 * T * (qkv + proj + mlp) + L * 4 * T * T * C + 2 * T * C * V\nprint(f'{flops:.3e} FLOPs for one forward pass')")
}

@Composable
fun CacheLab() {
    val k = ink; var step by remember { mutableIntStateOf(4) }; var cache by remember { mutableStateOf(true) }; var kind by remember { mutableStateOf("GQA") }; var ctx by remember { mutableFloatStateOf(13f) }; val N = 12; val P = 4; val T = P + step
    Toggle("Keep keys and values", cache) { cache = it }; Gap(4)
    Heat(N, N, cell = 24.dp, signed = false, scale = 1f, values = false, mark = { i, j -> if (i == T - 1 && j <= i && step > 0) k.t else null }) { i, j -> if (j > i || i >= T) 0f else if (step == 0) .55f else if (i == T - 1) 1f else if (cache) .25f else .55f }
    Gap(6); Say(if (step == 0) "Prefill: all $P prompt tokens at once" else if (cache) "Token $T: one new row, ${T} scores" else "Token $T: all $T rows again, ${T * (T + 1) / 2} scores for one new word", Type.codeBold); Slide("Generated tokens", step.toFloat(), 0f..8f, color = k.t, steps = 8, show = { "${it.toInt()}" }) { step = int(it) }
    val xs = FloatArray(200) { it + 1f }; Say("Total rows computed while generating", Type.small, k.muted); Lines(listOf(Series("without cache", k.b, xs, FloatArray(200) { (it + 1f) * (it + 2f) / 2 }), Series("with cache", k.t, xs, FloatArray(200) { it + 1f })), height = 140.dp, xName = "tokens")
    Gap(); Say("The price is memory", Type.head); Say("32 layers, 32 heads of 128 features, 16-bit numbers", Type.small, k.muted); Gap(8)
    val g = when (kind) { "MHA" -> 32; "GQA" -> 8; else -> 1 }; val t = 2.0.pow(ctx.toDouble()); val gb = 2.0 * 32 * g * 128 * t * 2 / 1e9; Pick(listOf("MHA", "GQA", "MQA"), kind, { it }) { kind = it }; Slide("Context", ctx, 10f..17f, steps = 7, show = { "${2.0.pow(it.toDouble()).toInt()} tokens" }) { ctx = it }
    Say("${"%.2f".format(gb)} GB for one conversation", Type.title, k.act); Note("A 16 GB weight file on a 24 GB card leaves 8 GB: room for ${(8 / gb).toInt()} such conversations at once. That is why sharing keys and values between heads (GQA) and paging the cache (vLLM) decide the cost of serving.")
    LabCode("import torch\nL, G, D, T = 32, $g, 128, ${t.toInt()}\nbytes_ = 2 * L * G * D * T * 2                 # keys and values, 2 bytes each\nprint(bytes_ / 1e9, 'GB')\n\n# cached and uncached attention agree\ntorch.manual_seed(0)\nx = torch.randn(6, 8); W = torch.randn(3, 8, 8)\nq, k, v = (x @ w for w in W)\nmask = torch.ones(6, 6).triu(1).bool()\nfull = ((q @ k.T / 8 ** .5).masked_fill(mask, float('-inf'))).softmax(-1) @ v\nlast = (q[5:] @ k.T / 8 ** .5).softmax(-1) @ v        # only one new query\nprint(torch.allclose(full[5:], last))")
}
