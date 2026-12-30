package com.lowrank.app.lab

import android.app.Service
import android.content.Intent
import android.os.*
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform

/**
 * Hosts Python and PyTorch in a separate process. Learner code can loop for ever, exhaust memory or crash
 * natively without touching the interface: the client kills this process and starts a new one.
 */
class LabService : Service() {
    private val thread = HandlerThread("lab", Process.THREAD_PRIORITY_DEFAULT).apply { start() }
    private lateinit var messenger: Messenger
    private var runner: PyObject? = null

    /** Python calls emit(str) on this object. Long events are cut so they fit through a Binder transaction. */
    class Sink(private val to: Messenger, private val job: Int) {
        @Suppress("unused") fun emit(s: String) {
            var i = 0
            do {
                val end = minOf(s.length, i + CHUNK)
                to.send(Message.obtain(null, EVENT, job, if (end == s.length) 1 else 0).apply { data = Bundle().apply { putString("s", s.substring(i, end)) } })
                i = end
            } while (i < s.length)
        }
    }

    override fun onCreate() {
        super.onCreate()
        messenger = Messenger(Handler(thread.looper) { m -> handle(m); true })
    }

    private fun python(): PyObject = runner ?: run {
        if (!Python.isStarted()) Python.start(AndroidPlatform(applicationContext))
        Python.getInstance().getModule("lowrank.runner").also { runner = it }
    }

    private fun handle(m: Message) {
        val to = m.replyTo ?: return
        val d = m.data
        val sink = Sink(to, m.arg1)
        try {
            val py = python()
            when (m.what) {
                WARM -> { to.send(Message.obtain(null, PID, Process.myPid(), 0)); py.callAttr("warm", sink) }
                RUN -> py.callAttr("run", sink, d.getString("files"), d.getString("entry"))
                TEST -> py.callAttr("test", sink, d.getString("code"), d.getString("tests"), d.getString("solution"))
                TRACE -> py.callAttr("trace", sink, d.getString("code"))
            }
        } catch (e: Throwable) {
            val msg = org.json.JSONObject().put("t", "error").put("type", e.javaClass.simpleName).put("msg", e.message ?: "").put("tag", "logic")
            runCatching { sink.emit(msg.toString()) }
        }
        runCatching { to.send(Message.obtain(null, END, m.arg1, 0)) }
    }

    override fun onBind(i: Intent): IBinder = messenger.binder
    override fun onDestroy() { thread.quit(); super.onDestroy(); Process.killProcess(Process.myPid()) }

    companion object {
        const val WARM = 1; const val RUN = 2; const val TEST = 3; const val TRACE = 4
        const val EVENT = 10; const val END = 11; const val PID = 12
        const val CHUNK = 100_000
    }
}
