package com.lowrank.app

import android.graphics.Bitmap
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import com.lowrank.app.data.*
import com.lowrank.app.lab.*
import com.lowrank.app.mind.*
import com.lowrank.app.mind.Learner.Facet
import com.lowrank.app.ui.Root
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.labs.LABS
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

/** A learner's path through the real interface, with the real Python engine and PyTorch behind it. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xhdpi")
class FlowTest {
    @get:Rule val rule = createAndroidComposeRule<ComponentActivity>()
    private lateinit var s: Services; private var now = 1_800_000_000_000L
    private val content = Content { File(ROOT, "app/src/main/assets/content/$it").readText() }
    private lateinit var store: Store

    @Before fun start() { store = Store(RuntimeEnvironment.getApplication(), null) }
    private fun open(r: Route? = null) { if (r != null) store.set("welcomed", "1"); s = Services(content, store, HostLab()) { now }; rule.setContent { Root(s) }; if (r != null) rule.runOnIdle { s.nav.go(r) }; rule.waitForIdle() }
    private fun shot(n: String) { rule.waitForIdle(); val v = rule.activity.window.decorView; val b = Bitmap.createBitmap(v.width, v.height, Bitmap.Config.ARGB_8888); rule.runOnIdle { v.draw(android.graphics.Canvas(b)) }; val d = File(System.getProperty("shots")!!).apply { mkdirs() }; File(d, "flow-$n.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 90, it) } }
    private fun tap(t: String, sub: Boolean = false) { rule.onAllNodesWithText(t, substring = sub).onFirst().performClick(); rule.waitForIdle() }
    private fun see(t: String, seconds: Int = 40) = rule.waitUntil("text: $t", seconds * 1000L) { rule.onAllNodesWithText(t, substring = true).fetchSemanticsNodes().isNotEmpty() }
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

    @Test fun recallMovesQuestionsAway() {
        store.set("welcomed", "1"); val pre = Learner(content, store) { now }; pre.introduce(content.core.cards[0].node); now += 2 * Fsrs.DAY; val n = pre.due(now).size
        open(Route.Recall); see("$n left"); tap("Show the answer"); shot("recall"); tap("Good"); see("${n - 1} left"); assertEquals(n - 1, s.mind.due().size)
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
        File(System.getProperty("shots")!!, "labs.txt").writeText(out); assertTrue(out.takeLast(1500), "failing: []" in out)
    }
}
