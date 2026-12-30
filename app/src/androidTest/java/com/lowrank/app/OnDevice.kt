package com.lowrank.app

import android.app.Instrumentation
import android.os.Bundle
import com.lowrank.app.data.Content
import com.lowrank.app.lab.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext

/**
 * Runs every solution, every lesson program and every template inside the installed app, on the PyTorch that ships with it.
 *
 *     adb shell am instrument -w -e part 0/4 com.lowrank.app.test/com.lowrank.app.OnDevice
 *
 * With `-e file name.py` it runs one program from the app's files folder instead and prints its output.
 */
class OnDevice : Instrumentation() {
    private var part = 0; private var parts = 1; private var only = ""; private var file = ""
    override fun onCreate(a: Bundle?) { super.onCreate(a); a?.getString("part")?.split("/")?.let { part = it[0].toInt(); parts = it[1].toInt() }; only = a?.getString("only") ?: ""; file = a?.getString("file") ?: ""; start() }
    private fun say(s: String) = sendStatus(0, Bundle().apply { putString("line", s) })

    override fun onStart() {
        val c = Content(targetContext); val lab: Lab = DeviceLab(targetContext); val jobs = ArrayList<Pair<String, Job>>(); var bad = 0
        fun run(src: String) = Job.Run(mapOf("main.py" to src), "main.py")
        if (file.isNotEmpty()) {
            val ev = runBlocking { withContext(Dispatchers.Main) { lab.submit(run(java.io.File(targetContext.filesDir, file).readText()), 100).toList() } }
            ev.forEach { when (it) { is LabEvent.Out -> say(it.s); is LabEvent.Failure -> say("${it.type} line ${it.line} ${it.msg}"); is LabEvent.Profile -> it.rows.forEach { r -> say("$r") }; else -> {} } }
            return finish(-1, Bundle())
        }
        c.core.problems.forEach { val p = c.problem(it.id); jobs += "problem ${p.id}" to Job.Test(p.solution, p.tests, p.solution) }
        c.core.sessions.forEach { s -> c.session(s.id).blocks.forEachIndexed { i, b -> if (b.k == "code" && !b.slow) jobs += "${s.id}[$i]" to run(b.src) } }
        c.core.templates.forEach { val t = c.template(it.id); if (t.runs) jobs += "template ${t.id}" to run(t.code + "\n\n" + t.use) }
        // An error in PyTorch must arrive as an error. With the wrong C++ runtime it kills the process instead.
        val mistakes = listOf("torch.ones(2, 3) @ torch.ones(2, 3)" to "shape", "torch.ones(2, 3) + torch.ones(2, 4)" to "shape", "torch.nn.Linear(4, 2)(torch.ones(2, 7))" to "shape", "torch.ones(6).view(4, 2)" to "shape",
            "torch.ones(2, 3, 4) @ torch.ones(2, 3, 4)" to "shape", "torch.ones(3)[5]" to "index", "torch.nn.functional.cross_entropy(torch.ones(2, 3), torch.tensor([1, 7]))" to "index", "torch.ones(2).backward()" to "grad", "torch.tensor(1., dtype=torch.bfloat16) + undefined" to "api")
        if (part == 0 && only.isEmpty()) for ((code, tag) in mistakes) {
            val f = runBlocking { withContext(Dispatchers.Main) { lab.submit(run("import torch\n$code\n"), 60).toList() } }.filterIsInstance<LabEvent.Failure>().firstOrNull()
            if (f?.tag != tag || f.line != 2 || "raised from" in f.msg) { bad++; say("BAD mistake $code: ${f?.type} ${f?.tag} line ${f?.line} ${f?.msg}") }
        }
        val mine = jobs.filterIndexed { i, j -> i % parts == part && only in j.first }; val t0 = System.currentTimeMillis(); val slow = ArrayList<Pair<Long, String>>()
        for ((name, job) in mine) {
            val t = System.currentTimeMillis()
            val ev = runBlocking { withContext(Dispatchers.Main) { lab.submit(job, 60).toList() } }
            val f = ev.filterIsInstance<LabEvent.Failure>().firstOrNull(); val r = ev.filterIsInstance<LabEvent.Tests>().firstOrNull()
            slow += System.currentTimeMillis() - t to name
            if (f != null || job is Job.Test && r?.ok != true) { bad++; say("BAD $name: " + (f?.let { "${it.type} line ${it.line} ${it.msg}" } ?: r?.results?.firstOrNull { !it.ok }?.let { "${it.name}: ${it.msg}" } ?: "no result").take(260)) }
        }
        slow.sortedByDescending { it.first }.take(5).forEach { say("slow ${it.second} ${it.first} ms") }
        say("part $part/$parts: ${mine.size} programs, $bad bad, ${(System.currentTimeMillis() - t0) / 1000} s"); finish(if (bad == 0) -1 else 1, Bundle())
    }
}
