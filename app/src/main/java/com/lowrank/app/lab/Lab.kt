package com.lowrank.app.lab

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.*
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import java.net.HttpURLConnection
import java.net.URL

interface Lab {
    sealed interface State {
        data object Cold : State
        data object Warming : State
        data class Ready(val torch: String, val python: String, val ms: Long) : State
        data object Busy : State
    }
    val state: State
    fun warm()
    /** Emits events until the job ends. Cancel the collector to stop the job. */
    fun submit(job: Job, seconds: Int = 180): Flow<LabEvent>
    /** Free the memory when the app is out of sight and nothing is running. */
    fun release() {}
}

/** Talks to [LabService]. One job at a time; cancelling kills the process, which is the only sure way to stop Python. */
class DeviceLab(private val context: Context) : Lab {
    override var state: Lab.State by mutableStateOf(Lab.State.Cold); private set
    private var service: Messenger? = null
    private var pid = 0
    private var info: Lab.State.Ready? = null
    private var waiting = ArrayList<() -> Unit>()
    private var jobId = 0
    private var channel: Channel<LabEvent?>? = null
    private val partial = StringBuilder()
    private var warmWatch = false

    private val replies = Messenger(Handler(Looper.getMainLooper()) { m ->
        when (m.what) {
            LabService.PID -> pid = m.arg1
            LabService.EVENT -> if (m.arg1 == jobId) {
                partial.append(m.data.getString("s"))
                if (m.arg2 == 1) {
                    val s = partial.toString(); partial.setLength(0)
                    val e = runCatching { LabEvent.parse(s) }.getOrNull()
                    if (e is LabEvent.Ready) { info = Lab.State.Ready(e.torch, e.python, e.ms); if (channel == null) state = info!! }
                    if (e != null) channel?.trySend(e)
                }
            }
            LabService.END -> if (m.arg1 == jobId) { if (warmWatch) warmWatch = false else channel?.trySend(null) }
        }
        true
    })

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(n: ComponentName, b: IBinder) {
            service = Messenger(b)
            warmWatch = true
            send(LabService.WARM, Bundle())
            waiting.toList().also { waiting.clear() }.forEach { it() }
        }
        override fun onServiceDisconnected(n: ComponentName) { lost("The lab process stopped. Usually the code used more memory than this phone can give: try a smaller batch or model.") }
    }

    private fun lost(msg: String) {
        service = null; pid = 0; info = null; partial.setLength(0); warmWatch = false
        runCatching { context.unbindService(connection) }
        channel?.let { it.trySend(LabEvent.Failure("Stopped", msg, "perf", "", "", 0, emptyList())); it.trySend(null) }
        state = Lab.State.Cold
    }

    private fun send(what: Int, d: Bundle) {
        service?.send(Message.obtain(null, what, jobId, 0).apply { data = d; replyTo = replies })
    }

    private fun connect(then: () -> Unit) {
        if (service != null) return then()
        waiting.add(then)
        if (state == Lab.State.Cold) {
            state = Lab.State.Warming
            context.bindService(Intent(context, LabService::class.java), connection, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT)
        }
    }

    override fun warm() { if (service == null && state == Lab.State.Cold) connect {} }

    override fun submit(job: Job, seconds: Int): Flow<LabEvent> = flow {
        channel?.let { kill() }
        val ch = Channel<LabEvent?>(Channel.UNLIMITED)
        channel = ch
        var clean = false
        try {
            connect {
                jobId++
                partial.setLength(0)
                val d = Bundle()
                when (job) {
                    is Job.Run -> { d.putString("files", org.json.JSONObject(job.files).toString()); d.putString("entry", job.entry); send(LabService.RUN, d) }
                    is Job.Test -> { d.putString("code", job.code); d.putString("tests", job.tests); d.putString("solution", job.solution); send(LabService.TEST, d) }
                    is Job.Trace -> { d.putString("code", job.code); send(LabService.TRACE, d) }
                }
                state = Lab.State.Busy
                warmWatch = false
            }
            val ended = withTimeoutOrNull(seconds * 1000L) { while (true) { val e = ch.receive() ?: break; emit(e) }; true }
            if (ended == null) emit(LabEvent.Failure("TimeLimit", "Stopped after $seconds seconds.", "perf", "Make the problem smaller, or look for a loop that never ends.", "", 0, emptyList()))
            else clean = true
        } finally {
            if (channel === ch) channel = null
            if (clean) { if (state == Lab.State.Busy) state = info ?: Lab.State.Cold } else kill()
        }
    }.flowOn(Dispatchers.Main.immediate)

    private fun kill() {
        val p = pid
        channel = null
        if (service != null) runCatching { context.unbindService(connection) }
        service = null; pid = 0; info = null; partial.setLength(0); waiting.clear(); warmWatch = false
        if (p != 0) Process.killProcess(p)
        state = Lab.State.Cold
    }

    override fun release() { if (channel == null && service != null) kill() }
}

/** Optional: the learner's own computer runs tools/lowrank_server.py. Nothing is sent anywhere else. */
class RemoteLab(private val address: () -> String, private val token: () -> String) : Lab {
    override var state: Lab.State by mutableStateOf(Lab.State.Cold); private set
    override fun warm() {}
    override fun submit(job: Job, seconds: Int): Flow<LabEvent> = flow {
        withContext(Dispatchers.Main) { state = Lab.State.Busy }
        var conn: HttpURLConnection? = null
        val killer = currentCoroutineContext()[kotlinx.coroutines.Job]?.invokeOnCompletion { conn?.disconnect() }
        try {
            val body = org.json.JSONObject()
            when (job) {
                is Job.Run -> body.put("kind", "run").put("files", org.json.JSONObject(job.files)).put("entry", job.entry)
                is Job.Test -> body.put("kind", "test").put("code", job.code).put("tests", job.tests).put("solution", job.solution)
                is Job.Trace -> body.put("kind", "trace").put("code", job.code)
            }
            val base = address().trim().trimEnd('/').let { if ("://" in it) it else "http://$it" }
            conn = (URL("$base/job").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"; doOutput = true; connectTimeout = 6000; readTimeout = maxOf(seconds, 600) * 1000
                setRequestProperty("Authorization", "Bearer " + token()); setRequestProperty("Content-Type", "application/json")
            }
            conn!!.outputStream.use { it.write(body.toString().toByteArray()) }
            if (conn!!.responseCode != 200) throw java.io.IOException(if (conn!!.responseCode == 401) "The token does not match." else "The server answered ${conn!!.responseCode}.")
            conn!!.inputStream.bufferedReader().useLines { lines -> for (l in lines) if (l.isNotBlank()) LabEvent.parse(l)?.let { emit(it) } }
        } catch (e: java.io.IOException) {
            emit(LabEvent.Failure("Remote", e.message ?: "No connection to your computer.", "api", "Check that lowrank_server.py is running and that both devices share a network.", "", 0, emptyList()))
        } finally {
            killer?.dispose(); conn?.disconnect()
            withContext(NonCancellable + Dispatchers.Main) { state = Lab.State.Cold }
        }
    }.flowOn(Dispatchers.IO)
}
