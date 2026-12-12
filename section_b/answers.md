# Section B - answers to the questions

Model given: hidden size d = 1536, 28 layers, 12 query heads, 2 key/value heads, head size 128,
MLP size 8,960, LoRA r = 8, alpha = 16, applied to q, k, v, o, gate, up and down projections (no biases).

## Q1. Trainable LoRA parameters per layer and in total

A LoRA adapter on a linear layer with `in` inputs and `out` outputs adds two matrices:
A with shape r x in and B with shape out x r. So it adds **r x (in + out)** parameters.

First the shapes of the seven projections:

- Query: 12 heads x 128 = 1536 outputs. q_proj is 1536 -> 1536.
- Key and value use only 2 heads (grouped-query attention): 2 x 128 = 256 outputs. k_proj and v_proj are 1536 -> 256.
- o_proj takes the 12 x 128 = 1536 attention outputs back to the hidden size: 1536 -> 1536.
- MLP: gate_proj and up_proj are 1536 -> 8960, down_proj is 8960 -> 1536.

| Module | in | out | r x (in + out) | Parameters |
|---|---|---|---|---|
| q_proj | 1536 | 1536 | 8 x 3072 | 24,576 |
| k_proj | 1536 | 256 | 8 x 1792 | 14,336 |
| v_proj | 1536 | 256 | 8 x 1792 | 14,336 |
| o_proj | 1536 | 1536 | 8 x 3072 | 24,576 |
| gate_proj | 1536 | 8960 | 8 x 10496 | 83,968 |
| up_proj | 1536 | 8960 | 8 x 10496 | 83,968 |
| down_proj | 8960 | 1536 | 8 x 10496 | 83,968 |

Attention part: 24,576 + 14,336 + 14,336 + 24,576 = 77,824
MLP part: 3 x 83,968 = 251,904

**Per layer: 77,824 + 251,904 = 329,728 parameters.**

**Total: 329,728 x 28 = 9,232,384 parameters (about 9.23 million).**

Check in code: `tests/test_scratch.py::test_parameter_count_matches_answers_md` builds these seven layers
with my `LoRALinear` and counts the trainable parameters; it gives the same numbers.

For comparison, the frozen weights of these seven matrices in one layer are
2 x 1536 x 1536 + 2 x 1536 x 256 + 3 x 1536 x 8960 = 46,792,704, so LoRA trains about 0.7% of them.

## Q2. LoRA scaling factor and rsLoRA factor

- LoRA: alpha / r = 16 / 8 = **2**
- rsLoRA: alpha / sqrt(r) = 16 / sqrt(8) = 16 / 2.828 = **5.657**

The update is `scale x B A`. With alpha / r the scale shrinks like 1/r, so at large ranks the update and its
gradients become small and extra rank stops helping. rsLoRA divides by sqrt(r) instead, which keeps the size
of the update stable as r grows. At r = 8 the rsLoRA update is 2.83 times larger than the LoRA one for the same alpha.

## Q3. Why divide attention scores by sqrt(d_k)? Standard deviation of q.k at this head size

The score is a dot product q.k = sum over i of q_i k_i, with d_k = 128 terms.
If the entries are independent with mean 0 and variance 1, each product q_i k_i has mean 0 and
variance E[q_i^2] E[k_i^2] = 1 x 1 = 1. The sum of 128 independent terms has variance 128.

**Standard deviation of q.k = sqrt(128) = 11.31.** After dividing by sqrt(d_k) = 11.31 it is 1.

Why this matters: the scores go into a softmax. If they have a spread of about 11, the largest score usually
beats the rest by several units, the softmax puts almost all weight on one position (it saturates), and the
gradient through the softmax is close to zero. The spread would also grow with the head size, so the same
model would behave differently for different d_k. Dividing by sqrt(d_k) keeps the scores at unit variance
whatever the head size, so at the start of training attention is spread out and gradients flow.

## Q4. QLoRA: what is 4-bit, what is 16-bit; NF4 and double quantization

**Stored in 4-bit:** the frozen weights of the pretrained base model, that is the weight matrices of its
linear layers (attention and MLP projections). They are never updated. (Embeddings, norm layers and the
LM head are normally left in 16-bit.)

**Trained in 16-bit:** only the LoRA adapter matrices A and B (bf16, or fp16 on a T4). In the forward pass a
4-bit weight block is de-quantized on the fly to the 16-bit compute type, multiplied with the input, and the
adapter output is added. Gradients flow through the de-quantized weights to the adapters, but only the
adapters change.

**NF4 (4-bit NormalFloat):** a 4-bit data type with 16 levels that are not evenly spaced. Pretrained weights
are roughly normally distributed around zero, so the 16 levels are placed at quantiles of a standard normal
distribution, rescaled to [-1, 1]; each level then covers about the same number of weights. Weights are quantized
in blocks of 64: each block is divided by its largest absolute value (the quantization constant) and every
weight is replaced by the index of the nearest level. This loses less than uniform 4-bit integers, which
waste levels on the rare large values.

**Double quantization:** the quantization constants themselves take space: one 32-bit number per 64 weights
is 32 / 64 = 0.5 extra bits per weight. Double quantization quantizes these constants too, to 8-bit, in
groups of 256 with one 32-bit constant per group. The overhead becomes 8 / 64 + 32 / (64 x 256) = 0.127 bits per
weight, a saving of about 0.37 bits per weight (roughly 0.3 GB on a 7B model), with no measurable loss of quality.
