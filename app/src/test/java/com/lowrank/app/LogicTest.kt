package com.lowrank.app

import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import com.lowrank.app.data.*
import com.lowrank.app.mind.*
import com.lowrank.app.mind.Learner.Facet
import com.lowrank.app.ui.kit.Api
import com.lowrank.app.ui.kit.Editing
import com.lowrank.app.ui.labs.ForgeryGame
import com.lowrank.app.ui.labs.GridAgent
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File
import java.io.FileNotFoundException

private val bundle by lazy { Content { File(ROOT, "app/src/main/assets/content/$it").readText() } }

class FsrsTest {
    @Test fun recallIsNinetyPercentAfterOneStability() { for (s in listOf(.5, 3.0, 100.0)) { assertEquals(.9, Fsrs.recall(s, s), 1e-9); assertEquals(s, Fsrs.interval(s, .9), 1e-9) } }
    @Test fun recallOnlyFalls() { val r = (0..400).map { Fsrs.recall(it.toDouble(), 10.0) }; assertEquals(1.0, r[0], 0.0); r.zipWithNext { a, b -> assertTrue(b < a) } }
    @Test fun betterGradesGiveLongerIntervals() {
        val f = Fsrs.Grade.entries.map { Fsrs.first(it).stability }; assertEquals(f.sorted(), f)
        val m = Fsrs.first(Fsrs.Grade.Good); val n = Fsrs.Grade.entries.map { Fsrs.next(m, 3.0, it).stability }; assertEquals(n.sorted(), n); assertTrue(n[0] < m.stability && n[2] > m.stability)
    }
    @Test fun successWhenAlmostForgottenHelpsMore() { val m = Fsrs.Memory(10.0, 5.0); assertTrue(Fsrs.next(m, 20.0, Fsrs.Grade.Good).stability > Fsrs.next(m, 2.0, Fsrs.Grade.Good).stability) }
    @Test fun difficultyStaysInRange() { var m = Fsrs.first(Fsrs.Grade.Forgot); repeat(50) { m = Fsrs.next(m, 1.0, Fsrs.Grade.Forgot); assertTrue(m.difficulty in 1.0..10.0 && m.stability >= .1) } }
}

class EditingTest {
    private fun v(s: String): TextFieldValue { val i = s.indexOf('|'); return TextFieldValue(s.removeRange(i, i + 1), TextRange(i)) }
    private fun show(t: TextFieldValue) = t.text.substring(0, t.selection.start) + "|" + t.text.substring(t.selection.start)
    private fun type(s: String, c: String): String { val a = v(s); return show(Editing.onEdit(a, Editing.insert(a, c))) }
    @Test fun enterIndents() { assertEquals("def f():\n    |", type("def f():|", "\n")); assertEquals("    x = 1\n    |", type("    x = 1|", "\n")); assertEquals("    return x\n|", type("    return x|", "\n")); assertEquals("if a:  # why\n    |", type("if a:  # why|", "\n")) }
    @Test fun backspaceRemovesToTheStop() { val a = v("      |x"); val b = TextFieldValue("     x", TextRange(5)); assertEquals("    |x", show(Editing.onEdit(a, b))) }
    @Test fun commentTogglesBothWays() { val a = TextFieldValue("  a\n\n  b", TextRange(0, 8)); val c = Editing.comment(a); assertEquals("  # a\n\n  # b", c.text); assertEquals("  a\n\n  b", Editing.comment(c).text) }
    @Test fun prefixFindsOwner() { assertEquals("torch" to "ze", Editing.prefix(v("x = torch.ze|"))); assertEquals("nn" to "", Editing.prefix(v("nn.|"))); assertNull(Editing.prefix(v("x|"))); assertNull(Editing.prefix(v("xy|z"))) }
    @Test fun suggestsRealNames() {
        val api = Api(File(ROOT, "app/src/main/assets/api.txt").readText())
        assertTrue("zeros" in api.suggest("torch", "zer", "")); assertTrue("Linear" in api.suggest("nn", "Lin", "")); assertTrue("transpose" in api.suggest("y", "transp", "")); assertTrue("softmax" in api.suggest("F", "softm", ""))
        assertEquals(listOf("hidden"), api.suggest("self", "hi", "self.hidden = 3")); assertEquals("x = torch.zeros|", show(Editing.complete(v("x = torch.ze|"), "ze", "zeros")))
    }
}

class ContentTest {
    private val c = bundle
    @Test fun graphHasNoCyclesAndNoBrokenLinks() {
        val done = HashSet<String>(); fun visit(id: String, path: Set<String>) { assertFalse("cycle at $id", id in path); assertTrue("missing $id", id in c.nodes); if (done.add(id)) c.nodes[id]!!.needs.forEach { visit(it, path + id) } }
        c.nodes.keys.forEach { visit(it, emptySet()) }
        c.core.nodes.forEach { n -> assertTrue(n.idea in c.ideas && n.land in c.lands); n.needs.forEach { assertTrue("$it after ${n.id}", c.order[it]!! < c.order[n.id]!!) } }
    }
    @Test fun everyItemOpensAndPointsSomewhere() {
        c.core.sessions.forEach { s -> val f = c.session(s.id); assertTrue(s.id, f.blocks.isNotEmpty()); s.teaches.forEach { assertTrue("${s.id} $it", it in c.nodes) }; s.problems.forEach { assertTrue("${s.id} -> $it", it in c.problems) }
            f.blocks.forEach { b -> if (b.k == "lab") assertTrue("lab ${b.id} in ${s.id}", b.id in com.lowrank.app.ui.labs.LABS); if (b.k == "predict") assertEquals("${s.id}: ${b.q}", 1, b.opts.count { it.ok }); if (b.k == "shapes") c.shapeRows(b); if (b.k == "table") c.tableRows(b) } }
        c.core.problems.forEach { p -> c.problem(p.id); assertTrue(p.node in c.nodes); p.tags.forEach { assertTrue("${p.id} tag $it", it in Learner.TAGS) } }
        c.core.templates.forEach { c.template(it.id); assertTrue(it.node in c.nodes) }
        c.core.cards.forEach { assertTrue(it.node in c.nodes) }
    }
    @Test fun searchPutsTitlesFirst() { assertTrue(c.search("lora").first().title.contains("LoRA", true)); assertTrue(c.search("").isEmpty()); assertTrue(c.search("qqqzzz").isEmpty()) }
    @Test fun missingItemsFailClearly() { assertThrows(FileNotFoundException::class.java) { c.problem("nope") } }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class MindTest {
    private var now = 1_800_000_000_000L; private lateinit var store: Store; private lateinit var mind: Learner; private lateinit var plan: Planner; private val c = bundle
    @Before fun start() { store = Store(RuntimeEnvironment.getApplication(), null); mind = Learner(c, store) { now }; plan = Planner(c, mind) }
    private fun days(n: Int) { now += n * Fsrs.DAY }
    private val node = c.core.cards.first { it.node in c.problemsOf }.node

    @Test fun evidenceRaisesSkillAndTimeCoolsIt() {
        assertEquals(0.0, mind.skill(node), 0.0); mind.record(node, Facet.Explain, 1.0, 1.0); val a = mind.skill(node); mind.record(node, Facet.Build, 1.0, 2.0); val b = mind.skill(node); assertTrue(a >= Learner.KNOWN); assertTrue(b > a && b > .85)
        val warm = mind.strength(node); days(60); assertTrue(mind.strength(node) < warm * .8); assertEquals(b, mind.skill(node), 1e-9)
    }
    @Test fun everythingSurvivesARestart() {
        mind.record(node, Facet.Build, .8, 1.0, "shape"); val card = c.cardsOf[node]!!.first(); mind.introduce(node); days(1); mind.grade(card, Fsrs.Grade.Good); mind.saveCode("p", "x = 1"); mind.saveProgress(Store.Progress("s", 3, 0, now, "{}")); mind.claim(listOf("index.py"))
        val again = Learner(c, store) { now }; assertEquals(mind.skill(node), again.skill(node), 1e-9); assertEquals("x = 1", again.work["p"]!!.code); assertEquals(3, again.progress["s"]!!.step); assertEquals(mind.cards[card.id], again.cards[card.id]); assertEquals(mind.claims, again.claims)
    }
    @Test fun forgottenCardsComeBackSoonAndGoodOnesLater() {
        val card = c.cardsOf[node]!!.first(); mind.introduce(node); assertTrue(mind.due().isEmpty()); days(1); assertTrue(card in mind.due()); mind.grade(card, Fsrs.Grade.Forgot); now += 11 * 60_000; assertTrue(card in mind.due()); mind.grade(card, Fsrs.Grade.Good); assertFalse(card in mind.due()); days(40); assertTrue(card in mind.due())
    }
    @Test fun claimsAreTestedNotTrusted() { val id = c.core.cards.first().node; mind.claim(listOf(id)); assertTrue(mind.skill(id) >= .55); assertTrue(mind.due().any { it.node == id }); mind.record(id, Facet.Explain, 0.0, 1.0); assertFalse(id in mind.claims); assertTrue(mind.skill(id) < Learner.KNOWN) }
    @Test fun claimsNeverPutAnExamBeforeTheFirstLesson() {
        mind.claim(c.core.nodes.filter { it.land in setOf("py", "math") }.map { it.id }); for (b in listOf(10, 25, 50, 90)) { val p = plan.plan(b); assertFalse("$b: ${p.items.map { it.kind }}", p.items.first().kind.asks); assertEquals(Planner.Kind.Check, p.items.last().kind); assertTrue(p.items.last().id.toInt() <= Planner.CHECKS) }
        val card = mind.due().first(); mind.grade(card, Fsrs.Grade.Forgot); assertFalse(card.node in mind.claims); assertFalse(mind.unchecked(card))
    }
    @Test fun everyQuestionHasThreeDifferentChoices() { c.core.cards.forEach { assertTrue(it.q, it.right.isNotBlank() && it.wrong.size == 2 && (it.wrong + it.right).toSet().size == 3) } }
    @Test fun numbersAreReadTheWayPeopleTypeThem() {
        fun v(s: String) = com.lowrank.app.ui.screens.Step.values(s)
        assertTrue(1.5 in v("1,5")); assertTrue(15050.0 in v("15,050")); assertTrue(15050.0 in v("15 050")); assertEquals(listOf(.25), v("1/4")); assertEquals(listOf(-3e-4), v("\u22123e-4")); assertTrue(v("abc").isEmpty()); assertTrue(v("1/0").isEmpty()); assertTrue(v("").isEmpty())
        for (d in listOf(21.0, .25, -3.0, 1e-7, 16777217.0, 3.14159, 2.4e9)) assertTrue("$d ${com.lowrank.app.ui.screens.Step.plain(d)}", v(com.lowrank.app.ui.screens.Step.plain(d)).any { Math.abs(it - d) <= Math.abs(d) * 1e-5 })
    }
    /** Three wrong tries or "Show me" always end a step, for every question in every lesson, and what is typed survives. */
    @Test fun noQuestionIsADeadEnd() {
        var n = 0
        for (m in c.core.sessions) c.session(m.id).blocks.filter { it.k in com.lowrank.app.ui.screens.Step.ASKS }.forEach { b -> n++
            fun step() = com.lowrank.app.ui.screens.Step(b, if (b.k == "shapes") c.shapeRows(b) else emptyList())
            if (b.k == "reflect") { val s = step(); assertNull(s.check()); assertTrue(s.open); assertNotNull(s.judge("Yes", 1.0)); return@forEach }
            val a = step(); val r = a.reveal(); assertNotNull("${m.id} ${b.k}", r); assertTrue(a.over); assertEquals(0.0, r!!.score, 0.0); val back = step(); back.restore(r.answer); assertTrue(back.over)
            if (b.k in setOf("number", "fill", "shapes")) { val w = step(); w.text.indices.forEach { w.type(it, "987654321") }; val d = step(); d.resume(w.draft()); assertEquals(w.text.toList(), d.text.toList()); var last: Any? = null; repeat(3) { if (last == null) last = w.check() }; assertNotNull("${m.id} ${b.k} stays open", last) }
        }
        assertTrue("$n questions", n > 300)
    }
    @Test fun explainingWithoutBuildingIsAGap() { repeat(2) { mind.record(node, Facet.Explain, 1.0, 1.0) }; val g = mind.gaps().single(); assertEquals(Facet.Build, g.weak); val p = plan.plan(50); assertTrue(p.headline, p.headline.contains("Time to build it")); assertTrue(p.items.any { it.kind == Planner.Kind.Build && it.node == node }) }
    @Test fun mistakesAreCountedByKind() { repeat(3) { mind.record(node, Facet.Build, 0.0, 1.0, "shape") }; mind.record(node, Facet.Build, 0.0, 1.0, "mask"); mind.record(node, Facet.Build, 0.0, 1.0, "syntax"); assertEquals(listOf("shape" to 3, "mask" to 1), mind.residuals().map { it.tag to it.count }) }
    @Test fun plansFitTheTimeAndGiveReasons() { for (b in listOf(10, 25, 50, 90)) { val p = plan.plan(b); assertTrue(p.items.isNotEmpty()); assertTrue(p.items.all { it.why.isNotBlank() }) }; assertEquals("nothing is known, so nothing to repeat", 0, plan.plan(25).items.count { it.kind == Planner.Kind.Recall }) }
    @Test fun aGoalIsClosedUnderPrerequisites() { for (g in Planner.GOALS) { store.set("goal", g.id); val r = plan.route(); r.forEach { n -> c.nodes[n]!!.needs.forEach { assertTrue(it in r) } } }; store.set("goal", "sys"); val sys = plan.route().size; store.set("goal", "all"); assertTrue(sys < plan.route().size) }
    @Test fun neighboursDifferWhenInterleaved() { val l = Learner.interleave(List(6) { "a$it" } + List(6) { "b$it" }) { it.take(1) }; assertEquals(12, l.toSet().size); l.zipWithNext { a, b -> assertNotEquals(a[0], b[0]) } }

    /** A tireless learner who follows every plan must reach the end, never get stuck, and always meet foundations first. */
    @Test fun followingThePlanTeachesTheWholeRoute() {
        var steps = 0; var early = 0; val late = ArrayList<String>()
        while (steps++ < 900) {
            val s = plan.nextSession() ?: break
            if (s.teaches.flatMap { mind.missing(it) }.any { it !in s.teaches }) { early++; late.add(s.id + " needs " + s.teaches.flatMap { mind.missing(it) }.filter { it !in s.teaches }) }
            s.teaches.forEach { mind.record(it, Facet.Explain, .9, 1.0); mind.introduce(it) }; mind.saveProgress(Store.Progress(s.id, 9, now, now, "")); now += Fsrs.DAY / 2
        }
        assertNull(plan.nextSession()); println("sessions followed: $steps, opened before all foundations: $early"); late.take(12).forEach(::println)
        val open = plan.route().filter { mind.skill(it) < Learner.KNOWN }; println("nodes no session teaches yet: ${open.size} $open"); assertEquals(0, early); assertTrue(open.isEmpty())
    }
}

/** What the texts of the live labs promise. */
class LiveLabTest {
    private val room = "......" + "..#..." + "..#X.." + "..#..." + "S.#..G"
    private fun agent(policy: Boolean, seed: Long, lr: Float, episodes: Int = 400) = GridAgent(policy, seed).apply { repeat(episodes) { episode(room, if (policy) 0f else .1f, .95f, lr, 0f) } }
    private fun GridAgent.recent() = returns.takeLast(50).average()
    @Test fun bothAgentsFindTheWay() { for (seed in 0L..4L) assertTrue("Q $seed", agent(false, seed, .5f).recent() > .3); assertTrue("REINFORCE", (0L..4L).count { agent(true, it, .5f).recent() > .5 } >= 3) }
    @Test fun valueStartsNextToTheGoal() { val a = GridAgent(false, 1); while (a.returns.lastOrNull().let { it == null || it < 0 }) a.episode(room, .1f, .95f, .5f, 0f); val positive = a.q.indices.filter { a.q[it].max() > 0f }; assertEquals(1, positive.size); assertTrue(positive[0] in listOf(28, 23)) }
    @Test fun fastPolicyGradientHides() { val bad = (0L..7L).count { agent(true, it, 1.5f).recent() < -1.0 }; assertTrue("hides in $bad of 8", bad >= 6) }
    @Test fun generatorCoversTwoHumps() { val near = (0L..2L).map { seed -> val g = ForgeryGame(listOf(-1.5f, 1.5f), seed); repeat(1500) { g.step(1, .003f, false) }; val s = g.samples(); listOf(-1.5f, 1.5f).minOf { m -> s.count { kotlin.math.abs(it - m) < .6f } / s.size.toFloat() } }; assertTrue("$near", near.count { it > .25f } >= 2) }
    @Test fun strongInspectorLosesTheMiddle() {
        fun middle(rounds: Int, seed: Long): Float { val g = ForgeryGame(listOf(-2f, 0f, 2f), seed); repeat(1200) { g.step(rounds, .00316f, false) }; val s = g.samples(); return s.count { kotlin.math.abs(it) < .6f } / s.size.toFloat() }
        val one = (0L..4L).map { middle(1, it) }; val three = (0L..4L).map { middle(3, it) }; println("middle hump, 1 D step $one, 3 D steps $three"); assertTrue("$one $three", three.count { it < .117f } > one.count { it < .117f })
    }
}

class CopyTest {
    private val f = com.lowrank.app.ui.kit.Formulas

    @Test fun aFormulaIsOneCharacterUntilItIsCopied() {
        val a = f.sign("\\frac{a}{b}"); val b = f.sign("3 - 1"); assertEquals(1, a.length); assertNotEquals(a, b); assertEquals(a, f.sign("\\frac{a}{b}"))
        assertEquals("so \$\\frac{a}{b}\$ and 3 - 1.", f.restore("so $a and $b.")); assertEquals("plain", f.restore("plain"))
        assertEquals("(B, T)", f.paste("(\\ax{B}, \\ax{T})")); assertEquals("\$\$x^2\$\$", f.paste("x^2", true))
        // More formulas than there are characters to stand for them: the rest are plain TeX in the text.
        (0..7000).map { f.sign("y_{$it}") }.forEachIndexed { i, x -> assertEquals("\$y_{$i}\$", f.restore(x)) }
    }
}
