package com.lowrank.app.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/**
 * Everything the learner owns. Plain SQLite: a handful of small tables, no code generation.
 * Evidence is append-only, so the learner model can always be recomputed when its rules improve.
 */
class Store(context: Context, name: String? = "lowrank.db") : SQLiteOpenHelper(context, name, null, 1) {
    data class Evidence(val node: String, val facet: String, val score: Double, val weight: Double, val tag: String, val source: String, val at: Long)
    data class CardState(val id: String, val stability: Double, val difficulty: Double, val last: Long, val due: Long, val reps: Int, val lapses: Int)
    data class Work(val problem: String, val code: String, val solved: Long, val attempts: Int, val hints: Int, val revealed: Boolean, val at: Long)
    data class Progress(val session: String, val step: Int, val done: Long, val at: Long, val answers: String)
    data class FileRow(val project: String, val name: String, val code: String, val at: Long)

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE evidence(id INTEGER PRIMARY KEY, node TEXT, facet TEXT, score REAL, weight REAL, tag TEXT, source TEXT, at INTEGER)")
        db.execSQL("CREATE TABLE card(id TEXT PRIMARY KEY, stability REAL, difficulty REAL, last INTEGER, due INTEGER, reps INTEGER, lapses INTEGER)")
        db.execSQL("CREATE TABLE work(problem TEXT PRIMARY KEY, code TEXT, solved INTEGER, attempts INTEGER, hints INTEGER, revealed INTEGER, at INTEGER)")
        db.execSQL("CREATE TABLE progress(session TEXT PRIMARY KEY, step INTEGER, done INTEGER, at INTEGER, answers TEXT)")
        db.execSQL("CREATE TABLE file(project TEXT, name TEXT, code TEXT, at INTEGER, PRIMARY KEY(project, name))")
        db.execSQL("CREATE TABLE claim(node TEXT PRIMARY KEY, at INTEGER)")
        db.execSQL("CREATE TABLE setting(k TEXT PRIMARY KEY, v TEXT)")
        db.execSQL("CREATE TABLE minutes(day INTEGER PRIMARY KEY, seconds INTEGER)")
    }

    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) {}

    private fun put(table: String, vararg v: Pair<String, Any?>) {
        val c = ContentValues()
        v.forEach { (k, x) ->
            when (x) {
                is String -> c.put(k, x); is Long -> c.put(k, x); is Int -> c.put(k, x)
                is Double -> c.put(k, x); is Boolean -> c.put(k, if (x) 1 else 0); null -> c.putNull(k)
            }
        }
        writableDatabase.insertWithOnConflict(table, null, c, SQLiteDatabase.CONFLICT_REPLACE)
    }

    private fun <T> list(sql: String, vararg args: String, row: (android.database.Cursor) -> T): List<T> =
        readableDatabase.rawQuery(sql, args).use { c -> buildList { while (c.moveToNext()) add(row(c)) } }

    fun addEvidence(e: Evidence) = put("evidence", "node" to e.node, "facet" to e.facet, "score" to e.score, "weight" to e.weight, "tag" to e.tag, "source" to e.source, "at" to e.at)
    fun evidence(): List<Evidence> = list("SELECT node,facet,score,weight,tag,source,at FROM evidence ORDER BY at, id") {
        Evidence(it.getString(0), it.getString(1), it.getDouble(2), it.getDouble(3), it.getString(4) ?: "", it.getString(5) ?: "", it.getLong(6))
    }

    fun putCard(c: CardState) = put("card", "id" to c.id, "stability" to c.stability, "difficulty" to c.difficulty, "last" to c.last, "due" to c.due, "reps" to c.reps, "lapses" to c.lapses)
    fun cards(): List<CardState> = list("SELECT id,stability,difficulty,last,due,reps,lapses FROM card") {
        CardState(it.getString(0), it.getDouble(1), it.getDouble(2), it.getLong(3), it.getLong(4), it.getInt(5), it.getInt(6))
    }

    fun putWork(w: Work) = put("work", "problem" to w.problem, "code" to w.code, "solved" to w.solved, "attempts" to w.attempts, "hints" to w.hints, "revealed" to w.revealed, "at" to w.at)
    fun work(): List<Work> = list("SELECT problem,code,solved,attempts,hints,revealed,at FROM work") {
        Work(it.getString(0), it.getString(1), it.getLong(2), it.getInt(3), it.getInt(4), it.getInt(5) != 0, it.getLong(6))
    }

    fun putProgress(p: Progress) = put("progress", "session" to p.session, "step" to p.step, "done" to p.done, "at" to p.at, "answers" to p.answers)
    fun progress(): List<Progress> = list("SELECT session,step,done,at,answers FROM progress") {
        Progress(it.getString(0), it.getInt(1), it.getLong(2), it.getLong(3), it.getString(4) ?: "")
    }

    fun putFile(f: FileRow) = put("file", "project" to f.project, "name" to f.name, "code" to f.code, "at" to f.at)
    fun files(): List<FileRow> = list("SELECT project,name,code,at FROM file ORDER BY project, name") { FileRow(it.getString(0), it.getString(1), it.getString(2), it.getLong(3)) }
    fun deleteFile(project: String, name: String) { writableDatabase.delete("file", "project=? AND name=?", arrayOf(project, name)) }
    fun deleteProject(project: String) { writableDatabase.delete("file", "project=?", arrayOf(project)) }

    fun claim(nodes: Collection<String>, at: Long) = nodes.forEach { put("claim", "node" to it, "at" to at) }
    fun unclaim(node: String) { writableDatabase.delete("claim", "node=?", arrayOf(node)) }
    fun claims(): Set<String> = list("SELECT node FROM claim") { it.getString(0) }.toSet()

    fun set(k: String, v: String) = put("setting", "k" to k, "v" to v)
    fun get(k: String, default: String = ""): String = list("SELECT v FROM setting WHERE k=?", k) { it.getString(0) }.firstOrNull() ?: default

    fun addSeconds(day: Long, s: Int) = put("minutes", "day" to day, "seconds" to (secondsOn(day) + s))
    fun secondsOn(day: Long): Int = list("SELECT seconds FROM minutes WHERE day=?", day.toString()) { it.getInt(0) }.firstOrNull() ?: 0
    fun totalSeconds(): Long = list("SELECT COALESCE(SUM(seconds),0) FROM minutes") { it.getLong(0) }.first()

    fun wipe() = listOf("evidence", "card", "work", "progress", "claim", "minutes").forEach { writableDatabase.delete(it, null, null) }

    /** A readable export the learner can keep, share or import on another device. */
    fun export(): String = buildString {
        append("{")
        listOf("evidence", "card", "work", "progress", "file", "claim", "minutes").forEachIndexed { n, t ->
            if (n > 0) append(",")
            append("\"$t\":[")
            readableDatabase.rawQuery("SELECT * FROM $t", null).use { c ->
                var first = true
                while (c.moveToNext()) {
                    if (!first) append(",")
                    first = false
                    val o = org.json.JSONObject()
                    for (i in 0 until c.columnCount) o.put(c.getColumnName(i), when (c.getType(i)) {
                        android.database.Cursor.FIELD_TYPE_INTEGER -> c.getLong(i)
                        android.database.Cursor.FIELD_TYPE_FLOAT -> c.getDouble(i)
                        android.database.Cursor.FIELD_TYPE_NULL -> org.json.JSONObject.NULL
                        else -> c.getString(i)
                    })
                    append(o.toString())
                }
            }
            append("]")
        }
        append("}")
    }

    fun import(text: String): Int {
        val root = org.json.JSONObject(text)
        var n = 0
        writableDatabase.beginTransaction()
        try {
            for (t in listOf("evidence", "card", "work", "progress", "file", "claim", "minutes")) {
                val rows = root.optJSONArray(t) ?: continue
                for (i in 0 until rows.length()) {
                    val o = rows.getJSONObject(i)
                    put(t, *o.keys().asSequence().map { k -> k to when (val v = o.get(k)) { is Int -> v.toLong(); org.json.JSONObject.NULL -> null; else -> v } }.toList().toTypedArray())
                    n++
                }
            }
            writableDatabase.setTransactionSuccessful()
        } finally { writableDatabase.endTransaction() }
        return n
    }
}
