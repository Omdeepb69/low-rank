=== cards mix.math
? [derive] `A` is $(B, T, C)$ and `W` is $(C, D)$. Shape of `A @ W`, and which axis was summed?
= $(B, T, D)$. The shared axis $C$ was summed and vanished.
? [explain] In `einsum('btc,bsc->bts')`, how can you tell which letters are summed?
= The ones missing after the arrow. Here only `c`.
? [build] Trace of `A @ B` without forming the product?
= `(A * B.T).sum()` or `einsum('mn,nm->', A, B)`. It costs $mn$ instead of $m^2n$.

=== cards lookup.tfm
? [explain] Why are attention scores divided by the square root of the key size?
= A dot product of $C$ unit-variance terms has variance $C$. Unscaled, softmax saturates and gradients vanish.
? [fix] A model masks attention by zeroing weights *after* the softmax. What is wrong?
= Rows no longer sum to 1, and future positions already influenced the normaliser. Set scores to $-\infty$ before the softmax.
? [derive] Query length $T$, key length $S$, width $C$. Shapes of the scores and the output?
= Scores $(T, S)$. Output $(T, C)$.

=== cards rank.llm
? [derive] LoRA with rank $r$ on a $d\times d$ weight. How many trained numbers?
= $2rd$ instead of $d^2$.
? [explain] Why does LoRA start with $B = 0$ but $A$ random?
= The model starts unchanged, and a nonzero $A$ lets $B$ receive a gradient. If both were zero, nothing would move.
