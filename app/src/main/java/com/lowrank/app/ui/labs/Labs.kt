package com.lowrank.app.ui.labs

import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.lowrank.app.LocalServices
import com.lowrank.app.data.Block
import com.lowrank.app.ui.kit.*
import com.lowrank.app.ui.screens.RunCode

class LabDef(val id: String, val title: String, val about: String, val group: String, val view: @Composable () -> Unit)

val LABS: Map<String, LabDef> = listOf(
    LabDef("matmul", "Matrix product, step by step", "One row meets one column, and the shared axis vanishes.", "Tensors") { MatmulLab() },
    LabDef("broadcast", "Broadcasting", "Two shapes, aligned from the right.", "Tensors") { BroadcastLab() },
    LabDef("strides", "One memory, many views", "See which cell of memory each index reads.", "Tensors") { StridesLab() },
    LabDef("lowrank", "Low-rank approximation", "Rebuild a matrix from its strongest directions.", "Tensors") { LowRankLab() },
    LabDef("autograd", "Computational graph", "Values flow forwards, gradients flow back.", "Learning") { AutogradLab() },
    LabDef("playground", "Train a network", "A real network learning while you watch.", "Learning") { PlaygroundLab() },
    LabDef("activations", "Activation functions", "A function and the slope it passes back.", "Learning") { ActivationLab() },
    LabDef("losses", "Loss functions", "How hard each loss pulls on a wrong answer.", "Learning") { LossLab() },
    LabDef("optimizers", "Optimiser race", "The same slope, four ways down.", "Learning") { OptimizerLab() },
    LabDef("schedule", "Learning-rate schedules", "Warm up, travel, settle.", "Learning") { ScheduleLab() },
    LabDef("gradflow", "Signal and gradient flow", "Does a deep network whisper, shout or speak normally?", "Learning") { GradFlowLab() },
    LabDef("normaxis", "Which cells share statistics?", "Five normalisations, one difference.", "Learning") { NormLab() },
    LabDef("conv", "Convolution", "Edit the kernel and read the output size.", "Vision and generation") { ConvLab() },
    LabDef("receptive", "Receptive field", "How much of the input one unit can see.", "Vision and generation") { ReceptiveLab() },
    LabDef("latent", "Latent space and the KL weight", "Order against detail in a variational autoencoder.", "Vision and generation") { LatentLab() },
    LabDef("diffusion", "Diffusion", "Destroy data with noise, then walk back.", "Vision and generation") { DiffusionLab() },
    LabDef("gan", "Forger and inspector", "Two networks train against each other, live.", "Vision and generation") { GanLab() },
    LabDef("embedding", "Similarity", "Dot product, cosine and distance disagree.", "Language") { EmbeddingLab() },
    LabDef("bpe", "Byte-pair encoding", "Merge the most frequent pair, again and again.", "Language") { BpeLab() },
    LabDef("attention", "Attention", "Move queries and keys, watch the blend.", "Language") { AttentionLab() },
    LabDef("positions", "Positions", "Sinusoids, rotations and slopes.", "Language") { PositionLab() },
    LabDef("block", "Inside a transformer", "Every shape, parameter and FLOP.", "Language") { BlockLab() },
    LabDef("sampling", "Sampling the next token", "Temperature, top-k and top-p.", "Language") { SamplingLab() },
    LabDef("kvcache", "The KV cache", "What is computed twice, and what it costs to remember.", "Language") { CacheLab() },
    LabDef("gates", "Gates that remember", "Open and close an LSTM by hand.", "Sequences, graphs, actions") { GatesLab() },
    LabDef("graph", "Messages on a graph", "One layer, one step along the links.", "Sequences, graphs, actions") { GraphLab() },
    LabDef("gridworld", "Reward that arrives late", "An agent finds its way, and the news travels back.", "Sequences, graphs, actions") { GridLab() },
    LabDef("floats", "Floating-point bits", "Flip a bit, see the number and its neighbours.", "Hardware") { FloatLab() },
    LabDef("quant", "Quantisation", "Round the weights and look at the error.", "Hardware") { QuantLab() },
    LabDef("memory", "Training memory", "Where the gigabytes go.", "Hardware") { MemoryLab() },
    LabDef("roofline", "Roofline", "Is the chip waiting for math or for memory?", "Hardware") { RooflineLab() },
    LabDef("parallel", "Splitting a model over GPUs", "Memory saved against data moved.", "Hardware") { ParallelLab() },
).associateBy { it.id }

/** The current state of a lab as code that runs. */
@Composable
fun LabCode(src: String) {
    val s = LocalServices.current; var open by remember { mutableStateOf(false) }
    Spacer(Modifier.height(18.dp)); Rule()
    if (!open) Link("Show this as PyTorch") { open = true } else { Spacer(Modifier.height(14.dp)); key(src) { RunCode(Block(k = "code", title = "The same thing in PyTorch", src = src.trimIndent()), s) } }
}

@Composable fun Note(s: String) = RichLine(s, Type.voice, modifier = Modifier.padding(vertical = 8.dp))
@Composable fun Gap(h: Int = 12) = Spacer(Modifier.height(h.dp))
/** Two controls side by side. */
@Composable fun Pair2(a: @Composable (Modifier) -> Unit, b: @Composable (Modifier) -> Unit) = Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) { a(Modifier.weight(1f)); b(Modifier.weight(1f)) }
fun int(v: Float) = Math.round(v)
