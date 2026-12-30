package com.lowrank.app.data

import android.content.Context
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.decodeFromJsonElement

/** Read-only knowledge base. The index is loaded once; full items are read on demand and kept in a small cache. */
class Content(private val read: (String) -> String) {
    constructor(context: Context) : this({ path ->
        context.assets.open("content/$path").bufferedReader().use { it.readText() }
    })

    private val json = Json { ignoreUnknownKeys = true }
    val core: Core = json.decodeFromString(read("core.json"))

    val ideas = core.ideas.associateBy { it.id }
    val lands = core.lands.associateBy { it.id }
    val nodes = core.nodes.associateBy { it.id }
    /** Position in a study order where every prerequisite comes first. */
    val order: Map<String, Int> = LinkedHashMap<String, Int>().also { o ->
        fun visit(id: String) { if (id !in o) { nodes[id]?.needs?.forEach(::visit); o[id] = o.size } }
        core.nodes.forEach { visit(it.id) }
    }
    val sessions = core.sessions.associateBy { it.id }
    val problems = core.problems.associateBy { it.id }
    val templates = core.templates.associateBy { it.id }
    val cards = core.cards.associateBy { it.id }
    val cardsOf = core.cards.groupBy { it.node }
    val problemsOf = core.problems.groupBy { it.node }
    val templatesOf = core.templates.groupBy { it.node }
    val sessionsOf: Map<String, List<SessionMeta>> = buildMap<String, MutableList<SessionMeta>> {
        core.sessions.forEach { s -> s.teaches.forEach { getOrPut(it) { mutableListOf() }.add(s) } }
    }
    /** Which nodes list this one as a prerequisite. */
    val leadsTo: Map<String, List<String>> = buildMap<String, MutableList<String>> {
        core.nodes.forEach { n -> n.needs.forEach { getOrPut(it) { mutableListOf() }.add(n.id) } }
    }

    private val cache = object : LinkedHashMap<String, Any>(24, .75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Any>?) = size > 24
    }

    @Suppress("UNCHECKED_CAST")
    private fun <T : Any> item(path: String, parse: (String) -> T): T = synchronized(cache) {
        cache.getOrPut(path) { parse(read(path)) } as T
    }

    fun session(id: String): Session = item("session/$id.json") { json.decodeFromString<Session>(it) }
    fun problem(id: String): Problem = item("problem/$id.json") { json.decodeFromString<Problem>(it) }
    fun template(id: String): Template = item("template/$id.json") { json.decodeFromString<Template>(it) }
    fun shapeRows(b: Block): List<ShapeRow> = b.rows?.let { json.decodeFromJsonElement(it) } ?: emptyList()
    fun tableRows(b: Block): List<List<String>> = b.rows?.let { json.decodeFromJsonElement(it) } ?: emptyList()

    /** Every prerequisite of the targets, plus the targets themselves: the shortest complete route. */
    fun closure(targets: Collection<String>): Set<String> {
        val seen = LinkedHashSet<String>()
        fun visit(id: String) { if (seen.add(id)) nodes[id]?.needs?.forEach(::visit) }
        targets.forEach(::visit)
        return seen
    }

    data class Hit(val kind: String, val id: String, val title: String, val line: String, val rank: Int)

    private val index: List<Triple<Hit, String, String>> by lazy {
        buildList {
            fun add(kind: String, id: String, title: String, line: String, extra: String = "") =
                add(Triple(Hit(kind, id, title, line, 0), title.lowercase(), "$id $line $extra".lowercase()))
            core.nodes.forEach { add("node", it.id, it.title, it.gloss, ideas[it.idea]?.name + " " + lands[it.land]?.name) }
            core.sessions.forEach { add(it.kind, it.id, it.title, it.hook, it.authors) }
            core.templates.forEach { add("template", it.id, it.title, it.what, it.group) }
            core.problems.forEach { add("problem", it.id, it.title, nodes[it.node]?.title ?: "", it.tags.joinToString(" ") + " " + it.stage) }
            core.cards.forEach { add("card", it.node, it.q, it.a) }
        }
    }

    fun search(query: String, limit: Int = 60): List<Hit> {
        val terms = query.lowercase().split(Regex("\\s+")).filter { it.isNotBlank() }
        if (terms.isEmpty()) return emptyList()
        return index.mapNotNull { (hit, title, body) ->
            var score = 0
            for (t in terms) score += when {
                title == t -> 60
                title.startsWith(t) -> 40
                title.contains(" $t") -> 30
                title.contains(t) -> 20
                body.contains(t) -> 8
                else -> return@mapNotNull null
            }
            if (hit.kind == "card") score -= 6
            hit.copy(rank = score)
        }.sortedByDescending { it.rank }.take(limit)
    }
}
