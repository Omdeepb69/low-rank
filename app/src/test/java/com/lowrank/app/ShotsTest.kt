package com.lowrank.app

import android.graphics.Bitmap
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import com.lowrank.app.data.*
import com.lowrank.app.mind.*
import com.lowrank.app.mind.Learner.Facet
import com.lowrank.app.ui.Root
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.labs.LABS
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File
import java.util.Random

/** Renders the real screens. SHOTS chooses the folder, ONLY limits it to names that contain one of the given words. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w411dp-h891dp-xhdpi")
class ShotsTest {
    @get:Rule val rule = createAndroidComposeRule<ComponentActivity>()
    private val content = Content { File(ROOT, "app/src/main/assets/content/$it").readText() }
    private val only = System.getProperty("only").orEmpty().split(',').filter { it.isNotBlank() }

    private fun services(experienced: Boolean): Services {
        val store = Store(RuntimeEnvironment.getApplication(), null); store.set("welcomed", "1"); val start = 1_800_000_000_000L; var now = start
        val s = Services(content, store, HostLab()) { now }
        if (experienced) { val r = Random(3); now -= 70 * Fsrs.DAY
            content.core.nodes.filter { it.land in setOf("py", "math", "nets", "torch", "train", "seq", "tfm") }.dropLast(8).forEach { n -> now += Fsrs.DAY * 9 / 10; s.mind.record(n.id, Facet.Explain, .7 + r.nextDouble() * .3, 1.0); if (r.nextFloat() < .7) s.mind.record(n.id, Facet.Build, if (r.nextFloat() < .3) .2 else .9, 1.5, listOf("shape", "shape", "mask", "sign")[r.nextInt(4)]); s.mind.introduce(n.id); content.cardsOf[n.id].orEmpty().forEach { c -> now += 1; s.mind.grade(c, Fsrs.Grade.entries[1 + r.nextInt(3)]) } }; now = start }
        return s }

    private fun shot(name: String) { rule.waitForIdle(); val v = rule.activity.window.decorView; val b = Bitmap.createBitmap(v.width, v.height, Bitmap.Config.ARGB_8888); rule.runOnIdle { v.draw(android.graphics.Canvas(b)) }; val d = File(System.getProperty("shots")!!).apply { mkdirs() }; File(d, "$name.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 90, it) } }
    private fun want(n: String) = only.isEmpty() || only.any { it in n }

    private fun tour(prefix: String, s: Services, stops: List<Pair<String, Route>>, theme: String = "dark") {
        val go = stops.filter { want("$prefix-${it.first}") }; if (go.isEmpty()) return
        s.theme = theme; rule.setContent { Root(s) }
        for ((n, r) in go) { rule.runOnIdle { s.nav.go(r) }; shot("$prefix-$n") }
    }
    private val tabs = Route.Tab.entries.map { it.name.lowercase() to it as Route }
    private val pages get() = listOf("node" to Route.Node("lookup.tfm"), "session" to Route.Session("soft-lookup"), "problem" to Route.Problem("causal-attention"), "template" to Route.Template("causal-self-attention"), "recall" to Route.Recall, "report" to Route.Report, "settings" to Route.Settings, "welcome" to Route.Welcome)

    @Test fun phone() = tour("dark", services(true), tabs + pages)
    @Test fun light() = tour("light", services(true), tabs + pages, "light")
    @Test fun fresh() = tour("fresh", services(false), tabs)
    @Test fun labs() = tour("lab", services(true), LABS.keys.map { it to Route.LabPage(it) })
    @Test @Config(sdk = [35], qualifiers = "w1100dp-h800dp-land-mdpi") fun tablet() = tour("tablet", services(true), tabs + pages)
    @Test @Config(sdk = [35], qualifiers = "w891dp-h411dp-land-hdpi") fun landscape() = tour("land", services(true), tabs + pages)
    /** The first minutes on the narrowest common phone. */
    @Test @Config(sdk = [35], qualifiers = "w360dp-h640dp-xhdpi", fontScale = 1.15f) fun first() = tour("first", services(false), tabs + pages.filter { it.first in setOf("session", "welcome") } + ("beginner" to Route.Session("first-function")))
    @Test @Config(sdk = [35], qualifiers = "w320dp-h640dp-xhdpi", fontScale = 1.5f) fun smallWithLargeText() = tour("small", services(true), tabs + pages)
}
