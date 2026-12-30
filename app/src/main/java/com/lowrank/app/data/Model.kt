package com.lowrank.app.data

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Content models. They mirror what tools/content.py writes, and nothing in the interface hardcodes content. */

@Serializable data class Idea(val id: String, val tex: String, val name: String, val claim: String)
@Serializable data class Land(val id: String, val name: String, val about: String)

@Serializable data class Node(val id: String, val title: String, val gloss: String, val needs: List<String>) {
    val idea get() = id.substringBefore('.')
    val land get() = id.substringAfter('.')
}

@Serializable data class SessionMeta(
    val id: String, val title: String, val teaches: List<String>, val minutes: Int, val hook: String, val kind: String,
    val authors: String = "", val year: Int = 0, val url: String = "", val blocks: Int = 0,
    val labs: List<String> = emptyList(), val problems: List<String> = emptyList(),
) { val isPaper get() = kind == "paper" }

@Serializable data class ProblemMeta(
    val id: String, val title: String, val node: String, val also: List<String>, val stage: String,
    val concept: Int, val code: Int, val minutes: Int, val tags: List<String>, val paper: String = "",
) { val load get() = concept + code }

@Serializable data class TemplateMeta(val id: String, val title: String, val group: String, val node: String, val runs: Boolean, val what: String)
@Serializable data class Card(val id: String, val node: String, val facet: String, val q: String, val a: String, val right: String = "", val wrong: List<String> = emptyList())

@Serializable data class Core(
    val version: Int, val ideas: List<Idea>, val lands: List<Land>, val nodes: List<Node>,
    val sessions: List<SessionMeta>, val problems: List<ProblemMeta>, val templates: List<TemplateMeta>, val cards: List<Card>,
)

@Serializable data class Option(val ok: Boolean, val t: String, val why: String, val tag: String = "concept")
@Serializable data class ShapeRow(val src: String, val dims: List<Int>)

/** One step of a session. `k` says which fields are filled. */
@Serializable data class Block(
    val k: String, val node: String = "", val md: String = "", val q: String = "", val opts: List<Option> = emptyList(),
    val answer: Double = 0.0, val tol: Double = 0.0, val unit: String = "", val why: String = "",
    val title: String = "", val src: String = "", val slow: Boolean = false, val out: String = "",
    val blanks: List<List<String>> = emptyList(), val lines: List<String> = emptyList(), val extra: List<String> = emptyList(),
    val setup: String = "", val rows: kotlinx.serialization.json.JsonArray? = null,
    val fix: String = "", val line: Int = -1, val tag: String = "", val id: String = "", val mission: String = "",
    val model: String = "", val head: List<String> = emptyList(),
) { val passive get() = k == "text" || k == "compare" }

@Serializable data class Session(
    val id: String, val title: String, val teaches: List<String>, val minutes: Int, val hook: String, val kind: String,
    val authors: String = "", val year: Int = 0, val url: String = "", val blocks: List<Block>,
)

@Serializable data class Problem(
    val id: String, val title: String, val node: String, val also: List<String>, val stage: String,
    val concept: Int, val code: Int, val minutes: Int, val tags: List<String>, val paper: String = "",
    val brief: String, val goals: List<String>, val starter: String, val tests: String, val solution: String,
    val hints: List<String>, val why: String, val walkthrough: String, val mistakes: List<String>,
    val faster: String = "", val further: List<String> = emptyList(),
)

@Serializable data class Template(
    val id: String, val title: String, val group: String, val node: String, val runs: Boolean, val needs: String = "",
    val code: String, val use: String = "", val out: String = "", val what: String, val why: String, val how: String,
    val `when`: String, val performance: String, val alternatives: String,
    val params: List<String> = emptyList(), val mistakes: List<String> = emptyList(),
)
