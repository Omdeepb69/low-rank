package com.lowrank.app.lab

import kotlinx.serialization.json.*

/** One tensor, array, module or plain value as the inspector shows it. */
data class Grid(val rows: Int, val cols: Int, val ofRows: Int, val ofCols: Int, val v: FloatArray)
data class ModuleRow(val name: String, val type: String, val depth: Int, val own: Long, val total: Long, val out: List<Int>?)
data class Var(
    val name: String, val kind: String, val type: String, val shape: List<Int>, val dtype: String, val grad: Boolean,
    val fn: String, val stats: List<Pair<String, String>>, val bad: Int, val grid: Grid?, val stride: List<Int>, val contiguous: Boolean,
    val text: String, val modules: List<ModuleRow>, val params: Long,
)
data class TestResult(val name: String, val hidden: Boolean, val ok: Boolean, val tag: String, val msg: String, val line: Int, val advice: String, val ms: Double)
data class TraceStep(val line: Int, val fn: String, val kind: String, val changes: List<Pair<String, String>>)
data class OpCost(val op: String, val us: Double, val n: Int, val share: Double)

sealed interface LabEvent {
    data class Ready(val torch: String, val python: String, val ms: Long) : LabEvent
    data class Out(val s: String, val err: Boolean) : LabEvent
    data class Plot(val x: Float, val y: Map<String, Float>) : LabEvent
    data class Show(val v: Var) : LabEvent
    data class Vars(val v: List<Var>) : LabEvent
    data class Profile(val rows: List<OpCost>) : LabEvent
    data class Failure(val type: String, val msg: String, val tag: String, val advice: String, val file: String, val line: Int, val locals: List<Pair<String, String>>) : LabEvent
    data class Tests(val ok: Boolean, val results: List<TestResult>, val ms: Double) : LabEvent
    data class Trace(val steps: List<TraceStep>, val cut: Boolean) : LabEvent
    data class Done(val ok: Boolean, val ms: Double) : LabEvent

    companion object {
        private fun JsonElement?.str() = (this as? JsonPrimitive)?.contentOrNull ?: ""
        private fun JsonElement?.dbl() = when (val s = str()) { "nan" -> Double.NaN; "inf" -> Double.POSITIVE_INFINITY; "-inf" -> Double.NEGATIVE_INFINITY; else -> s.toDoubleOrNull() ?: 0.0 }
        private fun JsonElement?.int() = dbl().toInt()
        private fun JsonElement?.bool() = str() == "true"
        private fun JsonElement?.arr() = (this as? JsonArray) ?: JsonArray(emptyList())
        private fun JsonElement?.ints() = arr().map { it.int() }
        private fun JsonElement?.pairs() = arr().map { val a = it.arr(); a[0].str() to a[1].str() }

        private fun variable(o: JsonObject): Var {
            val g = o["grid"] as? JsonObject
            return Var(
                name = o["name"].str(), kind = o["kind"].str(), type = o["type"].str(), shape = o["shape"].ints(), dtype = o["dtype"].str(),
                grad = o["grad"].bool(), fn = o["fn"].str(),
                stats = listOf("min", "mean", "max", "std").filter { it in o }.map { it to o[it].str() },
                bad = o["bad"].int(),
                grid = g?.let { val of = it["of"].ints(); Grid(it["rows"].int(), it["cols"].int(), of[0], of[1], FloatArray(it["v"].arr().size) { i -> it["v"].arr()[i].dbl().toFloat() }) },
                stride = o["stride"].ints(), contiguous = o["contig"]?.bool() ?: true, text = o["s"].str(),
                modules = o["rows"].arr().map { r -> r as JsonObject
                    ModuleRow(r["name"].str(), r["type"].str(), r["depth"].int(), r["own"].dbl().toLong(), r["total"].dbl().toLong(), (r["out"] as? JsonArray)?.ints()) },
                params = o["params"].dbl().toLong(),
            )
        }

        fun parse(s: String): LabEvent? {
            val o = Json.parseToJsonElement(s) as JsonObject
            return when (o["t"].str()) {
                "ready" -> Ready(o["torch"].str(), o["python"].str(), o["ms"].dbl().toLong())
                "out" -> Out(o["s"].str(), false)
                "err" -> Out(o["s"].str(), true)
                "plot" -> Plot(o["x"].dbl().toFloat(), (o["y"] as JsonObject).mapValues { it.value.dbl().toFloat() })
                "show" -> Show(variable(o["v"] as JsonObject))
                "vars" -> Vars(o["v"].arr().map { variable(it as JsonObject) })
                "profile" -> Profile(o["rows"].arr().map { it as JsonObject; OpCost(it["op"].str(), it["us"].dbl(), it["n"].int(), it["share"].dbl()) })
                "error" -> {
                    val f = o["frames"].arr().lastOrNull() as? JsonObject
                    Failure(o["type"].str(), o["msg"].str(), o["tag"].str(), o["advice"].str(), f?.get("file").str(), f?.get("line")?.int() ?: 0, o["locals"].pairs())
                }
                "tests" -> Tests(o["ok"].bool(), o["r"].arr().map { it as JsonObject
                    TestResult(it["name"].str(), it["hidden"].bool(), it["ok"].bool(), it["tag"].str(), it["msg"].str(), it["line"]?.int() ?: 0, it["advice"].str(), it["ms"].dbl()) }, o["ms"].dbl())
                "trace" -> Trace(o["steps"].arr().map { it as JsonObject; TraceStep(it["l"].int(), it["f"].str(), it["e"].str(), it["c"].pairs()) }, o["cut"].bool())
                "done" -> Done(o["ok"].bool(), o["ms"].dbl())
                else -> null
            }
        }
    }
}

sealed interface Job {
    data class Run(val files: Map<String, String>, val entry: String) : Job
    data class Test(val code: String, val tests: String, val solution: String) : Job
    data class Trace(val code: String) : Job
}
