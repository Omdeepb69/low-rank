package com.lowrank.app.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.Services
import com.lowrank.app.mind.Learner
import com.lowrank.app.mind.Planner
import com.lowrank.app.ui.LocalWide
import com.lowrank.app.ui.Route
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.page

fun Services.open(i: Planner.Item) = nav.go(routeOf(i))
fun routeOf(i: Planner.Item): Route = when (i.kind) {
    Planner.Kind.Recall, Planner.Kind.Check -> Route.Recall
    Planner.Kind.Learn, Planner.Kind.Paper -> Route.Session(i.id)
    Planner.Kind.Build -> Route.Problem(i.id)
}
/** Leaves a finished item: on to the next one in the block, or home. */
fun Services.advance() {
    queue.removeFirstOrNull()
    val next = queue.firstOrNull()
    if (next != null) nav.swap(routeOf(next)) else nav.go(Route.Tab.Now)
}

@Composable
fun NowScreen() {
    val s = LocalServices.current
    var budget by remember { mutableIntStateOf(s.store.get("budget", "25").toInt()) }
    val plan = remember(s.mind.version, budget) { s.planner.plan(budget) }
    val left = remember(s.mind.version) { s.planner.remaining() }
    Column(Modifier.fillMaxSize()) {
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), horizontalAlignment = if (LocalWide.current) Alignment.Start else Alignment.CenterHorizontally) {
            Column(Modifier.page(760.dp).padding(top = 28.dp, bottom = 28.dp)) {
                Copyable { Say(plan.headline, Type.poster) }
                Spacer(Modifier.height(20.dp))
                Pick(listOf(10, 25, 50, 90), budget, { "$it min" }) { budget = it; s.store.set("budget", "$it") }
                Spacer(Modifier.height(24.dp))
                if (plan.items.isEmpty()) Say("Every node on your route is known and nothing is due. Change the goal in Settings, open a paper from the Shelf, or build something in the Bench.", Type.body, ink.muted)
                else MinuteColumn(s, plan)
                Spacer(Modifier.height(30.dp))
                Residuals(s)
                Spacer(Modifier.height(26.dp)); Rule(); Spacer(Modifier.height(14.dp))
                Copyable { Column { Say("${s.planner.goal().name}: ${left.of - left.nodes} of ${left.of} nodes known", Type.smallBold)
                Say(if (left.minutes > 0) "About ${"%.0f".format(Math.ceil(left.minutes / 60.0))} hours of sessions and their problems remain on the shortest route." else "The route is complete.", Type.small, ink.muted, Modifier.padding(top = 3.dp)) } }
            }
        }
        if (plan.items.isNotEmpty()) Column(Modifier.page(760.dp).padding(vertical = 12.dp)) {
            Act("Start, ${plan.minutes} min", Modifier.fillMaxWidth()) { s.queue.swap(plan.items); s.lab.warm(); s.open(plan.items.first()) }
        }
    }
}

/** The coming minutes drawn to scale: a longer activity is a taller one. */
@Composable
private fun MinuteColumn(s: Services, plan: Planner.Plan) {
    val k = ink; val tm = rememberTextMeasurer(); val per = if (plan.minutes > 60) 5.2.dp else 7.dp
    var at = 0
    Column {
        plan.items.forEach { item ->
            val start = at; at += item.minutes
            val h: Dp = maxOf(per * item.minutes, 84.dp)
            val heat = k.heat(.18f + .82f * s.mind.strength(item.node).toFloat())
            Row(Modifier.fillMaxWidth().heightIn(min = h).height(IntrinsicSize.Min).tap("Open ${item.title}") { s.queue.swap(listOf(item)); s.open(item) }) {
                Canvas(Modifier.width(44.dp).fillMaxHeight()) {
                    val x = size.width - 10.dp.toPx(); val gap = 3.dp.toPx()
                    label(tm, "$start", Offset(0f, 0f), k.muted)
                    for (m in 0 until item.minutes) { val y = size.height * m / item.minutes; drawLine(k.line, Offset(x - (if ((start + m) % 5 == 0) 9 else 5).dp.toPx(), y), Offset(x - 2.dp.toPx(), y), 1f) }
                    drawRect(heat, Offset(x, 0f), Size(6.dp.toPx(), size.height - gap))
                }
                Column(Modifier.weight(1f).padding(start = 10.dp, bottom = 18.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Say(item.kind.label, Type.smallBold, k.act); Say("   ${item.minutes} min", Type.small, k.muted)
                    }
                    Say(item.title, Type.head, modifier = Modifier.padding(top = 2.dp))
                    Say(item.why, Type.small, k.muted, Modifier.padding(top = 4.dp))
                }
                val idea = s.content.ideas[item.node.substringBefore('.')]
                if (idea != null && !item.kind.asks) Box(Modifier.padding(top = 4.dp, start = 8.dp)) { Tex(idea.tex, size = Type.small.fontSize, color = k.muted) }
            }
        }
        Row { Box(Modifier.width(44.dp)) { Say("$at", Type.codeSmall, k.muted) } }
    }
}

@Composable
private fun Residuals(s: Services) {
    val r = remember(s.mind.version) { s.mind.residuals().take(3) }
    if (r.isEmpty()) return
    Say("What still goes wrong", Type.head)
    Spacer(Modifier.height(8.dp))
    r.forEach { x ->
        Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).tap { s.planner.nextProblem(preferTag = x.tag)?.let { s.nav.go(Route.Problem(it.id)) } }, verticalAlignment = Alignment.CenterVertically) {
            Say((Learner.TAGS[x.tag] ?: x.tag).replaceFirstChar { it.uppercase() }, Type.body, modifier = Modifier.weight(1f))
            Say(if (x.count == 1) "once" else "${x.count} times", Type.small, ink.muted)
            Spacer(Modifier.width(14.dp)); Say("Practise", Type.smallBold, ink.act)
        }
        Rule()
    }
}
