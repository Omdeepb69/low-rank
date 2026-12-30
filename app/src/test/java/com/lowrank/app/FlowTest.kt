package com.lowrank.app

import android.graphics.Bitmap
import androidx.activity.ComponentActivity
import androidx.compose.foundation.text.contextmenu.data.*
import androidx.compose.foundation.text.contextmenu.provider.*
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import com.lowrank.app.data.*
import com.lowrank.app.lab.*
import com.lowrank.app.mind.*
import com.lowrank.app.mind.Learner.Facet
import com.lowrank.app.ui.Root
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.labs.LABS
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File

/** The magnifying glass above a finger that selects text needs a real display. */
@org.robolectric.annotation.Implements(android.widget.Magnifier::class)
class NoMagnifier {
    @org.robolectric.annotation.Implementation fun show(x: Float, y: Float) {}
    @org.robolectric.annotation.Implementation fun show(x: Float, y: Float, a: Float, b: Float) {}
    @org.robolectric.annotation.Implementation fun update() {}
    @org.robolectric.annotation.Implementation fun dismiss() {}
}

/** A learner's path through the real interface, with the real Python engine and PyTorch behind it. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xhdpi", shadows = [NoMagnifier::class])
class FlowTest {
    @get:Rule val rule = createAndroidComposeRule<ComponentActivity>()
    private lateinit var s: Services; private var now = 1_800_000_000_000L
    private val content = Content { File(ROOT, "app/src/main/assets/content/$it").readText() }
    private lateinit var store: Store

    @Before fun start() { store = Store(RuntimeEnvironment.getApplication(), null) }
    private fun open(r: Route? = null) { if (r != null) store.set("welcomed", "1"); s = Services(content, store, HostLab()) { now }; rule.setContent { Root(s) }; if (r != null) rule.runOnIdle { s.nav.go(r) }; rule.waitForIdle() }
    private fun shot(n: String) { rule.waitForIdle(); val v = rule.activity.window.decorView; val b = Bitmap.createBitmap(v.width, v.height, Bitmap.Config.ARGB_8888); rule.runOnIdle { v.draw(android.graphics.Canvas(b)) }; val d = File(System.getProperty("shots")!!).apply { mkdirs() }; File(d, "flow-$n.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 90, it) } }
    private fun tap(t: String, sub: Boolean = false) { rule.onAllNodesWithText(t, substring = sub).onFirst().performClick(); rule.waitForIdle() }
    private fun press(t: String) { rule.onAllNodes(hasText(t) and hasClickAction()).onLast().performClick(); rule.waitForIdle() }
    private fun tapDesc(t: String) { rule.onAllNodes(hasContentDescription(t.replace("**", "").replace("`", "")) and hasClickAction() and isEnabled()).onLast().performScrollTo().performClick(); rule.waitForIdle() }
    /** Waits for one of the texts, separated by |. */
    private fun see(t: String, seconds: Int = 40) = rule.waitUntil("text: $t", seconds * 1000L) { t.split('|').any { rule.onAllNodesWithText(it, substring = true).fetchSemanticsNodes().isNotEmpty() } }
    /** The run must really end: the button offers a new run again. */
    private fun ended() { rule.waitUntil("the run ends", 20_000) { rule.onAllNodesWithText("Stop").fetchSemanticsNodes().isEmpty() }; rule.waitForIdle() }
    private fun editor() = rule.onNode(hasContentDescription("Code editor") and hasSetTextAction())

    @Test fun welcomeLeadsToTheFirstPlan() {
        open(); see("fewer ideas"); tap("Begin"); shot("welcome-level"); tap("I write Python"); tap("Next"); shot("welcome-goal"); tap("Language models"); tap("Show me the first step")
        assertEquals(Route.Tab.Now, s.nav.top); assertEquals("llm", store.get("goal")); assertTrue("compose.py" in s.mind.claims); shot("first-plan")
        assertTrue(s.planner.plan(25).items.isNotEmpty())
    }

    @Test fun wrongCodeIsDiagnosedAndRightCodeCounts() {
        val p = content.problem("causal-attention"); open(Route.Problem(p.id)); tap("Write the code")
        editor().performTextReplacement(p.solution.replace(Regex(" / [^\\n]*(\\*\\* ?0?\\.5|sqrt\\([^\\n]*\\))"), "")); assertNotEquals(p.solution, s.mind.work[p.id]?.code)
        tap("Run tests"); see("tests pass"); ended(); shot("problem-wrong"); assertEquals(1, s.mind.work[p.id]!!.attempts); assertFalse(s.mind.solved(p.id)); assertTrue(s.mind.residuals().isNotEmpty())
        tap("Code"); editor().performTextReplacement(p.solution); tap("Trace"); rule.waitUntil("trace", 30_000) { rule.onAllNodesWithContentDescription("Step back", useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty() || rule.onAllNodesWithText(" of ", substring = true).fetchSemanticsNodes().isNotEmpty() }; ended(); shot("problem-trace")
        tap("Run tests"); see("All "); ended(); shot("problem-right"); assertTrue(s.mind.solved(p.id)); assertTrue(s.mind.facet(p.node, Facet.Build)!!.m > .5)
        assertEquals(p.solution, Learner(content, store).work[p.id]!!.code)
    }

    @Test fun aSessionRemembersWhereYouStopped() {
        val id = "soft-lookup"; val first = content.session(id).blocks[0]; open(Route.Session(id))
        tap(first.opts.first { !it.ok }.t); see(first.opts.first { !it.ok }.why.take(20).substringBefore('$').substringBefore('*').substringBefore('`')); shot("session-wrong"); tap(first.opts.first { it.ok }.t); tap("Continue")
        assertEquals(1, s.mind.progress[id]!!.step); assertTrue(s.mind.touched(first.node.ifEmpty { s.content.sessions[id]!!.teaches[0] }))
        val again = Services(content, store, HostLab()) { now }; assertEquals(Route.Session(id), again.nav.top); assertEquals(1, again.mind.progress[id]!!.step); assertTrue(again.planner.nextSession()!!.id == id)
    }

    @Test fun recallCanBeAnsweredByTapping() {
        store.set("welcomed", "1"); val pre = Learner(content, store) { now }; content.core.cards.map { it.node }.distinct().take(2).forEach(pre::introduce); now += 2 * Fsrs.DAY; val due = pre.due(now); val n = due.size
        open(Route.Recall); see("$n left"); see("Matrix"); shot("recall")
        // a right answer
        tapDesc(due[0].right); see("Right."); shot("recall-right"); val rested = s.mind.cards[due[0].id]!!.due; tap("Next"); see("${n - 1} left"); assertTrue(s.mind.cards[due[0].id]!!.due > rested); assertEquals(n - 1, s.mind.due().size)
        // a wrong one comes back in this sitting, and the right answer is shown
        tapDesc(due[1].wrong[0]); see("Not quite"); shot("recall-wrong"); tap("Next"); see("${n - 1} left"); assertEquals(1, s.mind.cards[due[1].id]!!.lapses)
        // not knowing is allowed, and an answer counts even without "Next"
        tap("I do not know"); see("Here is the answer"); rule.runOnIdle { s.nav.go(Route.Tab.Now) }; rule.waitForIdle(); assertEquals(1, s.mind.cards[due[2].id]!!.reps)
    }

    @Test fun aSittingOfQuestionsEnds() {
        store.set("welcomed", "1"); val pre = Learner(content, store) { now }; pre.introduce(content.core.cards[0].node); now += 2 * Fsrs.DAY; val n = pre.due(now).size; open(Route.Recall)
        repeat(2 * n) { tap("I do not know"); tap("Next") }; see("Done. 0 of $n right."); press("Done"); assertEquals(Route.Tab.Now, s.nav.top)
    }

    /** The first minutes for every kind of beginner: a lesson, never an exam. */
    @Test fun everyStartBeginsWithALesson() {
        for ((i, level) in listOf("I have never programmed", "I write Python", "I know Python and the maths", "I train networks in PyTorch").withIndex()) {
            val db = Store(RuntimeEnvironment.getApplication(), null); s = Services(content, db, HostLab()) { now }; shown.value = s; if (i == 0) rule.setContent { androidx.compose.runtime.key(shown.value) { Root(shown.value!!) } }; rule.waitForIdle()
            tap("Begin"); tap(level); tap("Next"); tap("Show me the first step"); val p = s.planner.plan(25)
            assertTrue("$level: ${p.items.map { it.kind }}", p.items.first().kind == Planner.Kind.Learn); assertEquals(level, if (i == 0) 0 else 1, p.items.count { it.kind == Planner.Kind.Check })
            tap("Start, ", sub = true); assertTrue(level, s.nav.top is Route.Session); see("Continue|Show me|Compare"); see("Matrix"); shot("start-$i")
            if (i > 0) { rule.runOnIdle { s.nav.go(Route.Tab.Now) }; rule.waitForIdle(); tap("Quick check"); see("left"); tap("I do not know"); see("Next") }
        }
    }
    private val shown = androidx.compose.runtime.mutableStateOf<Services?>(null)

    /** Every lesson, step by step: each question can be answered on the screen, and the button is always there. */
    @Test fun everyLessonCanBeAnsweredA() = lessons(0)
    @Test fun everyLessonCanBeAnsweredB() = lessons(1)
    @Test fun everyLessonCanBeAnsweredC() = lessons(2)
    @Test fun everyLessonCanBeAnsweredD() = lessons(3)
    private fun lessons(part: Int) {
        open(Route.Tab.Now); val seen = HashMap<String, Int>()
        for ((n, m) in content.core.sessions.withIndex()) {
            if (n % 4 != part) continue
            val steps = content.session(m.id).blocks; rule.runOnIdle { s.nav.go(Route.Tab.Now); s.mind.saveProgress(Store.Progress(m.id, 0, 0, now, "")) }
            // Programs, labs and texts have their own tests. Here the lesson jumps from question to question.
            for ((i, b) in steps.withIndex()) {
                if (b.k !in com.lowrank.app.ui.screens.Step.ASKS) continue
                val done = org.json.JSONObject(); (0 until i).filter { steps[it].k in com.lowrank.app.ui.screens.Step.ASKS }.forEach { done.put("$it", when (steps[it].k) { "predict" -> "0"; "reflect" -> "Yes|x"; else -> "ok" }) }
                rule.runOnIdle { s.nav.go(Route.Tab.Now); s.mind.saveProgress(Store.Progress(m.id, i, 0, now, done.toString())) }; rule.waitForIdle(); rule.runOnIdle { s.nav.go(Route.Session(m.id)) }; rule.waitForIdle(); rule.onNode(hasScrollToIndexAction()).performScrollToIndex(i + 1); rule.waitForIdle()
                val at = "${m.id} step ${i + 1} (${b.k})"; val turn = seen.merge(b.k, 1, Int::plus)!!
                try { if (turn % 3 == 0 && b.k != "reflect") tap("Show me") else answer(b) } catch (e: Throwable) { throw AssertionError("$at: ${e.message?.take(300)}", e) }
                assertTrue("$at was not counted", org.json.JSONObject(s.mind.progress[m.id]!!.answers).has("$i"))
                val go = rule.onNodeWithText(if (i == steps.size - 1) "Finish" else "Continue"); go.assertIsDisplayed()
            }
        }
        println("part $part: $seen")
    }
    private fun answer(b: Block) {
        fun list() = rule.onNode(hasScrollToIndexAction())
        fun type(label: String, v: String) { val open = hasContentDescription(label) and isEnabled(); list().performScrollToNode(hasAnyDescendant(open) or open); rule.onNode(open).performScrollTo().performTextReplacement(v) }
        when (b.k) {
            "predict" -> tapDesc(b.opts.first { it.ok }.t)
            "number" -> { type("Type a number", com.lowrank.app.ui.screens.Step.plain(b.answer)); tap("Check") }
            "fill" -> { b.blanks.forEachIndexed { i, v -> type("Blank ${i + 1}", v[0]) }; tap("Check") }
            "shapes" -> { content.shapeRows(b).forEachIndexed { i, r -> type("Shape ${i + 1}", r.dims.joinToString(", ")) }; tap("Check") }
            "parsons" -> { b.lines.forEachIndexed { i, l -> rule.onAllNodesWithContentDescription(l)[if (b.lines.take(i).any { it == l }) b.lines.take(i).count { it == l } else 0].performScrollTo().performClick() }; tap("Check") }
            "bug" -> rule.onAllNodes(SemanticsMatcher("line ${b.line + 1}") { n -> n.config.getOrElse(androidx.compose.ui.semantics.SemanticsProperties.ContentDescription) { emptyList() }.any { it.startsWith("Line ${b.line + 1}:") } } and isEnabled()).onLast().performScrollTo().performClick()
            "reflect" -> { type("Your answer", "because"); tap("Compare"); tap("Yes") }
        }
        rule.waitForIdle()
    }

    @Test fun enterLeadsToTheNextBlank() {
        val b = content.session("first-function").blocks; val i = b.indexOfFirst { it.k == "fill" }; val done = org.json.JSONObject(); (0 until i).filter { b[it].k == "predict" }.forEach { done.put("$it", "0") }
        store.set("welcomed", "1"); Learner(content, store) { now }.saveProgress(Store.Progress("first-function", i, 0, now, done.toString())); open(Route.Session("first-function"))
        rule.onNodeWithContentDescription("Blank 1").performScrollTo().performClick(); rule.onNodeWithContentDescription("Blank 1").performImeAction(); rule.waitForIdle(); rule.onNodeWithContentDescription("Blank 2").assertIsFocused()
    }

    /** Stands in for the floating menu with "Copy" and "Select all". The entries are the app's own. */
    private class Menu : TextContextMenuProvider {
        private var open: TextContextMenuDataProvider? = null; private var end = CompletableDeferred<Unit>()
        val shown get() = open != null
        override suspend fun showTextContextMenu(dataProvider: TextContextMenuDataProvider) { end = CompletableDeferred(); open = dataProvider; try { end.await() } finally { open = null } }
        fun press(key: Any) = with(open!!.data().components.filterIsInstance<TextContextMenuItem>().first { it.key === key }) { onClick(object : TextContextMenuSession { override fun close() { end.complete(Unit) } }) }
    }
    private fun openWithMenu(r: Route): Menu { val m = Menu(); store.set("welcomed", "1"); s = Services(content, store, HostLab()) { now }; rule.setContent { androidx.compose.runtime.CompositionLocalProvider(LocalTextContextMenuToolbarProvider provides m) { Root(s) } }; rule.runOnIdle { s.nav.go(r) }; rule.waitForIdle(); return m }
    private fun SemanticsNodeInteraction.hold() { performTouchInput { longClick(center) }; rule.waitForIdle() }
    private fun clip() = RuntimeEnvironment.getApplication().getSystemService(android.content.ClipboardManager::class.java).primaryClip?.getItemAt(0)?.text?.toString() ?: ""

    @Test fun textCanBeSelectedAndCopiedWithItsFormulas() {
        // A step with a formula inside a sentence.
        val (id, i) = content.core.sessions.firstNotNullOf { m -> content.session(m.id).blocks.indexOfFirst { it.k == "text" && it.md.length in 80..700 && Regex("[^$]\\$[^$\n]*\\\\[a-z][^$\n]*\\$[^$]").containsMatchIn(it.md) && "$$" !in it.md && "```" !in it.md && "\\ax" !in it.md }.takeIf { it > 0 }?.let { m.id to it } }
        val md = content.session(id).blocks[i].md; val tex = Regex("\\$[^$\n]*\\\\[a-z][^$\n]*\\$").find(md)!!.value
        val m = openWithMenu(Route.Tab.Now); rule.runOnIdle { s.mind.saveProgress(Store.Progress(id, i, 0, now, "")); s.nav.go(Route.Session(id)) }; rule.waitForIdle(); rule.onNode(hasScrollToIndexAction()).performScrollToIndex(i + 1)
        val word = Regex("[A-Za-z]{4,}").find(md.substringBefore('$'))!!.value
        rule.onAllNodesWithText(word, substring = true).onFirst().hold(); assertTrue("the menu opens", m.shown); shot("select")
        rule.runOnIdle { m.press(TextContextMenuKeys.SelectAllKey) }; rule.waitForIdle(); shot("select-all"); rule.runOnIdle { m.press(TextContextMenuKeys.CopyKey) }; rule.waitForIdle()
        println("copied: " + clip().take(300)); assertTrue("$tex in ${clip()}", tex in clip()); assertTrue(word in clip()); assertTrue(clip().none { it.code in 0xE000..0xF8FF }); assertFalse("the menu closes", m.shown)
    }

    @Test fun holdingAnOpenAnswerOrAButtonSelectsNothing() {
        val id = "soft-lookup"; val b = content.session(id).blocks[0]; assertEquals("predict", b.k); val m = openWithMenu(Route.Session(id)); val right = b.opts.first { it.ok }
        fun choice() = rule.onAllNodes(hasContentDescription(right.t.replace("**", "").replace("`", ""))).onFirst().performScrollTo()
        rule.onNodeWithText("Matrix").hold(); assertFalse("a tab is for tapping", m.shown); assertEquals(Route.Tab.Matrix, s.nav.top); rule.runOnIdle { s.nav.go(Route.Session(id)) }; rule.waitForIdle()
        // A finger that rests too long on an answer still answers.
        choice().hold(); assertFalse("an open answer is for tapping", m.shown); see("Continue"); choice().performTouchInput { longClick(androidx.compose.ui.geometry.Offset(60f, 50f)) }; rule.waitForIdle(); assertTrue("an answered one is text", m.shown); press("Continue"); assertEquals(1, s.mind.progress[id]!!.step)
    }

    @Test fun codeIsCopiedWithOneTap() {
        val t = content.template(content.core.templates[0].id); open(Route.Template(t.id)); rule.onAllNodesWithContentDescription("Copy code").onFirst().performScrollTo().performClick(); rule.waitForIdle(); assertEquals(t.code, clip())
    }

    @Test fun halfAnAnswerSurvivesLeaving() {
        val m = content.core.sessions.first { x -> content.session(x.id).blocks.any { it.k == "reflect" } }; val i = content.session(m.id).blocks.indexOfFirst { it.k == "reflect" }
        val done = org.json.JSONObject(); content.session(m.id).blocks.take(i).forEachIndexed { n, b -> if (b.k in com.lowrank.app.ui.screens.Step.ASKS) done.put("$n", "0") }; store.set("welcomed", "1"); Learner(content, store) { now }.saveProgress(Store.Progress(m.id, i, 0, now, done.toString()))
        open(Route.Session(m.id)); rule.onNodeWithContentDescription("Your answer").performScrollTo().performTextReplacement("half a thought"); rule.waitForIdle(); tap("Shelf"); assertEquals(Route.Tab.Shelf, s.nav.top)
        assertTrue(s.mind.progress[m.id]!!.answers.contains("half a thought")); rule.runOnIdle { s.nav.go(Route.Session(m.id)) }; see("half a thought"); shot("draft")
        val again = Services(content, store, HostLab()) { now }; assertEquals("half a thought", com.lowrank.app.ui.screens.Run(again, content.session(m.id)).at(i).text[0])
    }

    @Test fun benchPlotsInspectsAndStops() {
        open(Route.Tab.Bench); rule.runOnIdle { s.bench.open("Curve", "import torch, lab\nw = torch.randn(3, 4)\nfor i in range(20): lab.log(i, loss=1 / (i + 1))\nprint('hello', w.shape)\n") }; tap("Run"); see("Finished in"); see("hello"); ended(); shot("bench"); assertTrue(s.bench.out.vars.any { it.name == "w" && it.shape == listOf(3, 4) }); assertTrue(s.bench.out.plotTick == 20)
        rule.runOnIdle { s.bench.open("Loop", "while True: pass\n") }; tap("Run"); rule.waitUntil(5000) { s.bench.job != null }; tap("Stop"); rule.waitUntil(5000) { s.bench.job == null }
        rule.runOnIdle { s.bench.open("Bug", "import torch\nx = torch.ones(2, 3)\ny = x @ x\n") }; tap("Run"); see("line 3"); ended(); shot("bench-error"); assertEquals("shape", s.bench.out.failure!!.tag)
        val again = Services(content, store, HostLab()) { now }; assertTrue("Bug" in again.bench.projects && again.bench.code.text.contains("x @ x"))
    }

    @Test fun backAlwaysLeadsHome() {
        open(Route.Tab.Matrix); rule.runOnIdle { s.nav.go(Route.Node("lookup.tfm")); s.nav.go(Route.LabPage("attention")) }; repeat(6) { rule.runOnIdle { s.nav.back() } }; assertEquals(Route.Tab.Now, s.nav.top); tap("Shelf"); shot("shelf"); assertEquals(Route.Tab.Shelf, s.nav.top)
    }

    @Test fun liveLabsLearnWhenAsked() {
        open(Route.LabPage("gridworld")); repeat(3) { tap("One episode") }; see("reward"); rule.mainClock.autoAdvance = false
        fun press(t: String) { rule.onNodeWithText(t).performScrollTo().performClick(); rule.mainClock.advanceTimeBy(100) }
        press("Learn"); rule.mainClock.advanceTimeBy(5000); press("Pause"); rule.mainClock.autoAdvance = true; shot("lab-gridworld")
        assertTrue("the agent learned on", rule.onAllNodesWithContentDescription("Grid world after 3 episodes").fetchSemanticsNodes().isEmpty())
        rule.runOnIdle { s.nav.go(Route.LabPage("gan")) }; rule.waitForIdle(); rule.mainClock.autoAdvance = false
        press("Train"); rule.mainClock.advanceTimeBy(8000); press("Pause"); rule.mainClock.autoAdvance = true; shot("lab-gan")
        assertTrue("the networks trained", rule.onAllNodesWithText("step 0,", substring = true).fetchSemanticsNodes().isEmpty()); see("samples near each hump")
    }

    /** The program behind "Show this as PyTorch" must run for every lab. */
    @Test fun everyLabExportsAProgramThatRuns() {
        open(Route.Tab.Now); val src = LinkedHashMap<String, String>()
        for (id in LABS.keys) { rule.runOnIdle { s.nav.go(Route.LabPage(id)) }; rule.waitForIdle(); rule.onNodeWithText("Show this as PyTorch").performScrollTo().performClick(); rule.waitForIdle(); rule.onNodeWithText("Edit in Bench").performScrollTo().performClick(); rule.waitForIdle(); src["lab_$id.py"] = s.bench.code.text }
        assertEquals(LABS.size, src.values.toSet().size)
        val main = "import runpy, traceback, os\nbad = []\nfor n in ${src.keys.map { "'${it.removeSuffix(".py")}'" }}:\n    print('##', n)\n    try: __import__(n)\n    except BaseException as e: bad.append(n); print('BAD', n, repr(e))\nprint('failing:', bad)\n"
        val out = runBlocking { HostLab().submit(Job.Run(src + ("main.py" to main), "main.py")).toList() }.filterIsInstance<LabEvent.Out>().joinToString("") { it.s }
        File(System.getProperty("shots")!!, "labs.txt").apply { parentFile!!.mkdirs() }.writeText(out); assertTrue(out.takeLast(1500), "failing: []" in out)
    }
}
