package com.lowrank.app.ui

import androidx.activity.compose.BackHandler
import androidx.activity.compose.LocalActivity
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.data.Store
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.screens.*
import kotlinx.coroutines.delay

sealed interface Route {
    enum class Tab(val label: String) : Route { Now("Now"), Matrix("Matrix"), Practice("Practice"), Bench("Bench"), Shelf("Shelf") }
    data class Node(val id: String) : Route
    data class Session(val id: String) : Route
    data class Problem(val id: String) : Route
    data class Template(val id: String) : Route
    data class LabPage(val id: String) : Route
    data object Recall : Route
    data object Report : Route
    data object Settings : Route
    data object Welcome : Route

    /** The tabs are always there, except before there is anything to switch to. */
    val alone get() = this is Welcome
    fun save(): String = when (this) {
        is Tab -> "tab:$name"; is Node -> "node:$id"; is Session -> "session:$id"; is Problem -> "problem:$id"; is Template -> "template:$id"; is LabPage -> "lab:$id"
        Recall -> "recall:"; Report -> "report:"; Settings -> "settings:"; Welcome -> "welcome:"
    }
    companion object {
        fun load(s: String): Route? { val id = s.substringAfter(':'); return when (s.substringBefore(':')) {
            "tab" -> Tab.entries.firstOrNull { it.name == id }; "node" -> Node(id); "session" -> Session(id); "problem" -> Problem(id); "template" -> Template(id)
            "lab" -> LabPage(id); "recall" -> Recall; "report" -> Report; "settings" -> Settings; "welcome" -> Welcome; else -> null } }
    }
}

/** A plain back stack that survives process death. */
class Nav(private val store: Store, exists: (Route) -> Boolean = { true }) {
    val stack = mutableStateListOf<Route>()
    init {
        if (store.get("welcomed").isEmpty()) stack.add(Route.Welcome)
        else store.get("stack").split('\n').mapNotNull(Route::load).filter(exists).ifEmpty { listOf(Route.Tab.Now) }.let(stack::addAll)
    }
    val top get() = stack.last()
    val tab get() = stack.lastOrNull { it is Route.Tab } as? Route.Tab ?: Route.Tab.Now
    private fun keep() = store.set("stack", stack.takeLast(8).joinToString("\n") { it.save() })
    fun go(r: Route) { if (r == top) return; if (r is Route.Tab) { stack.clear(); if (r != Route.Tab.Now) stack.add(Route.Tab.Now) }; stack.add(r); keep() }
    fun swap(r: Route) { stack.removeAt(stack.lastIndex); stack.add(r); keep() }
    fun back() { if (stack.size > 1) stack.removeAt(stack.lastIndex) else if (top != Route.Tab.Now) { stack[0] = Route.Tab.Now }; keep() }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun Root(s: Services) {
    val dark = when (s.theme) { "light" -> false; "system" -> isSystemInDarkTheme(); else -> true }
    val k = if (dark) DarkInk else LightInk
    LocalActivity.current?.let { a -> SideEffect {
        androidx.core.view.WindowCompat.getInsetsController(a.window, a.window.decorView).apply { isAppearanceLightStatusBars = !dark; isAppearanceLightNavigationBars = !dark }
        @Suppress("DEPRECATION") if (android.os.Build.VERSION.SDK_INT < 29) a.window.navigationBarColor = android.graphics.Color.TRANSPARENT   // else white icons on a white bar
    } }
    val board = LocalClipboard.current; val clipboard = remember(board) { PlainClipboard(board) }
    val marked = remember(k) { TextSelectionColors(k.act, k.act.copy(alpha = .34f)) }
    CompositionLocalProvider(LocalInk provides k, LocalServices provides s, LocalClipboard provides clipboard, LocalTextSelectionColors provides marked) {
        Studied(s)
        BackHandler(s.nav.stack.size > 1) { s.nav.back() }
        // safeDrawing includes the system bars and the keyboard, so nothing on any screen can end up behind them.
        BoxWithConstraints(Modifier.fillMaxSize().background(k.ground).windowInsetsPadding(WindowInsets.safeDrawing)) {
            val wide = maxWidth >= 720.dp; val typing = WindowInsets.isImeVisible
            CompositionLocalProvider(LocalWide provides wide) {
                val top = s.nav.top
                if (wide) Row {
                    if (!top.alone) Column(Modifier.width(104.dp).fillMaxHeight().padding(top = 24.dp, start = 20.dp)) { Words(s, true) }
                    Screen(s, Modifier.weight(1f))
                } else Column {
                    Screen(s, Modifier.weight(1f))
                    if (!top.alone && !typing) Column { Rule(); Row(Modifier.fillMaxWidth().height(56.dp), Arrangement.SpaceEvenly, Alignment.CenterVertically) { CapText(1.1f) { Words(s, false) { Modifier.weight(it.label.length + 3f) } } } }
                }
            }
        }
    }
}

val LocalWide = staticCompositionLocalOf { false }

/** For the few places that cannot grow: five words that must share one row, and the labels of the matrix. */
@Composable
fun CapText(max: Float, content: @Composable () -> Unit) {
    val d = androidx.compose.ui.platform.LocalDensity.current
    CompositionLocalProvider(androidx.compose.ui.platform.LocalDensity provides androidx.compose.ui.unit.Density(d.density, minOf(d.fontScale, max)), content = content)
}

@Composable
private fun Words(s: Services, column: Boolean, modifier: (Route.Tab) -> Modifier = { Modifier }) {
    Route.Tab.entries.forEach { t ->
        val on = s.nav.tab == t
        Box(modifier(t).heightIn(min = 48.dp).tap(t.label, Role.Tab) { s.nav.go(t) }.semantics { selected = on }, contentAlignment = if (column) Alignment.CenterStart else Alignment.Center) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Say(t.label, if (on) Type.smallBold.copy(fontWeight = androidx.compose.ui.text.font.FontWeight(800)) else Type.small, if (on) ink.act else ink.muted)
            }
        }
    }
}

@Composable
private fun Screen(s: Services, modifier: Modifier) {
    val holder = rememberSaveableStateHolder()
    AnimatedContent(s.nav.top, modifier, transitionSpec = { fadeIn(tween(140)) togetherWith fadeOut(tween(90)) }, label = "screen") { r ->
        holder.SaveableStateProvider(r.save()) {
            when (r) {
                Route.Tab.Now -> NowScreen()
                Route.Tab.Matrix -> MatrixScreen()
                Route.Tab.Practice -> PracticeScreen()
                Route.Tab.Bench -> BenchScreen()
                Route.Tab.Shelf -> ShelfScreen()
                is Route.Node -> NodeScreen(r.id)
                is Route.Session -> SessionScreen(r.id)
                is Route.Problem -> ProblemScreen(r.id)
                is Route.Template -> TemplateScreen(r.id)
                is Route.LabPage -> LabScreen(r.id)
                Route.Recall -> RecallScreen()
                Route.Report -> ReportScreen()
                Route.Settings -> SettingsScreen()
                Route.Welcome -> WelcomeScreen()
            }
        }
    }
}

/** Counts minutes only while the app is in front of the learner. */
@Composable
private fun Studied(s: Services) {
    val owner = LocalLifecycleOwner.current
    LaunchedEffect(owner) { owner.repeatOnLifecycle(Lifecycle.State.RESUMED) { while (true) { delay(20_000); s.store.addSeconds(System.currentTimeMillis() / 86_400_000L, 20) } } }
}

/** Title row of a pushed page. */
@Composable
fun PageTop(title: String, modifier: Modifier = Modifier, end: @Composable RowScope.() -> Unit = {}) {
    val nav = LocalServices.current.nav
    Row(modifier.fillMaxWidth().heightIn(min = 52.dp).padding(start = 8.dp, end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(48.dp).tap("Back") { nav.back() }, contentAlignment = Alignment.Center) { Say("\u2190", Type.title.copy(fontWeight = androidx.compose.ui.text.font.FontWeight(400))) }
        Say(title, Type.smallBold, ink.muted, Modifier.weight(1f).padding(start = 4.dp, end = 10.dp), 1)
        end()
    }
}

fun Modifier.page(max: Dp = 680.dp) = this.widthIn(max = max).fillMaxWidth().padding(horizontal = 20.dp)
