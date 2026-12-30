package com.lowrank.app

import android.app.Application
import android.content.ComponentCallbacks2
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.*
import com.lowrank.app.data.Content
import com.lowrank.app.data.Store
import com.lowrank.app.lab.*
import com.lowrank.app.mind.Learner
import com.lowrank.app.mind.Planner
import com.lowrank.app.ui.Nav
import com.lowrank.app.ui.Root
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.screens.BenchState

/** Everything the screens need, built once. */
class Services(val content: Content, val store: Store, private val device: Lab, clock: () -> Long = System::currentTimeMillis) {
    val mind = Learner(content, store, clock)
    val planner = Planner(content, mind)
    val nav = Nav(store) { r -> when (r) {   // an update may have removed what was open last time
        is Route.Node -> r.id in content.nodes; is Route.Session -> r.id in content.sessions; is Route.Problem -> r.id in content.problems; is Route.Template -> r.id in content.templates; else -> true } }
    val bench = BenchState(store)
    private val remote = RemoteLab({ store.get("remote.address") }, { store.get("remote.token") })
    var useRemote by mutableStateOf(false)
    /** Tests always run on the phone; only the Bench may use the learner's own computer. */
    val lab: Lab get() = device
    val benchLab: Lab get() = if (useRemote) remote else device
    var theme by mutableStateOf(store.get("theme", "dark"))
    /** What is left of the block the learner started from the Now screen. */
    val queue = mutableStateListOf<Planner.Item>()
}

val LocalServices = staticCompositionLocalOf<Services> { error("no services") }

class LowRankApp : Application() {
    val services by lazy { Services(Content(this), Store(this), DeviceLab(this)) }

    override fun onCreate() {
        super.onCreate()
        ru.noties.jlatexmath.JLatexMathAndroid.init(this)
        java.util.Locale.setDefault(java.util.Locale.Category.FORMAT, java.util.Locale.US)  // numbers double as code
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // Out of sight and idle: give the few hundred megabytes PyTorch holds back to the phone.
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN && isMainProcess()) services.lab.release()
    }

    private fun isMainProcess(): Boolean {
        return ':' !in (if (android.os.Build.VERSION.SDK_INT >= 28) Application.getProcessName() else java.io.File("/proc/self/cmdline").readText().trimEnd('\u0000')).orEmpty()
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        enableEdgeToEdge()
        val services = (application as LowRankApp).services
        setContent { Root(services) }
    }
}
