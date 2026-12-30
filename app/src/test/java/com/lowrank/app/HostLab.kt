package com.lowrank.app

import com.lowrank.app.lab.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import org.json.JSONObject
import java.io.File

val ROOT = File(System.getProperty("root") ?: ".")

/** The real engine and the real PyTorch, run on the build machine instead of in the phone's :lab process. */
class HostLab : Lab {
    override val state: Lab.State = Lab.State.Ready("1.8.1", "3.8", 0)
    override fun warm() {}
    override fun submit(job: Job, seconds: Int) = flow {
        val src = File(ROOT, "tools/lowrank_server.py").readText().substringAfter("WORKER = \"\"\"").substringBefore("\"\"\"").replace("\\\\n", "\\n")
        val o = JSONObject()
        when (job) {
            is Job.Run -> o.put("kind", "run").put("files", JSONObject(job.files)).put("entry", job.entry)
            is Job.Test -> o.put("kind", "test").put("code", job.code).put("tests", job.tests).put("solution", job.solution)
            is Job.Trace -> o.put("kind", "trace").put("code", job.code)
        }
        val p = ProcessBuilder(File(ROOT, "tools/.venv38/bin/python").path, "-c", src, File(ROOT, "app/src/main/python").path).redirectError(java.io.File("/dev/null")).start()
        try { p.outputStream.use { it.write(o.toString().toByteArray()) }; p.inputStream.bufferedReader().useLines { lines -> for (l in lines) LabEvent.parse(l)?.let { e -> emit(e) } } } finally { p.destroy() }
    }.flowOn(Dispatchers.IO)
}
