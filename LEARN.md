# Learning Plan: Character-Level GPT in Pryst

Self-guided implementation plan. Baseline (Milestones 1–2) is done and committed at
`f75bc7f`. Everything below is yours to write.

**Rules for this plan**

- Implement in order. Each step has a **stop gate**: do not start the next step until
  the gate passes. Skipping gates is how you end up debugging a 10-layer bug instead of
  a 1-layer bug.
- Every backward pass gets a numerical gradient check **before** it is used in training.
- Gradient checks must cover at least one entry whose true gradient is **non-zero**.
  (The original XOR check only tested `w1[0,0]`, whose gradient is exactly zero because
  input column 0 is all zeros — it passed no matter what the backward code did.)

---

## 0. Environment facts (already verified)

Do not re-derive these; they were tested in this repo.

| Fact | Detail |
| --- | --- |
| Module resolution | `import matrix` resolves relative to the **importing file's folder**, not CWD. `../` in an import is a parse error. That is why `tests/matrix.pryst` and `tests/layers.pryst` are symlinks to the root modules. Any new root module a test imports needs a matching symlink in `tests/`. |
| Struct copy semantics | Value semantics. `var b = a` then mutating `b.data[0]` does **not** change `a`. Safe for finite-difference perturbation by copying a parameter and editing one entry. |
| Run | `pryst run <file>.pryst --release`. Release mode matters; debug is slow. |
| `Float` | Behaves as f64 (XOR loss printed ~1e-31 precision). |
| Range index type | `for i in 0..n` yields `UInt`. Function params typed `Int` reject it — type mismatch error. Pick one and convert explicitly. |
| Returning `Result` | A function declared `-> Result[T]` must end in `Ok(expr)`; a bare `expr` of type `T` is a type error. |
| `?` operator | Unwraps `Result` inside a function returning `Result`. `a.add(b)?` is `Matrix`, not `Result[Matrix]` — passing it to a function expecting `Result[Matrix]` is a type error. |
| `Matrix.get` | Returns `Result[Float]`, not `Result[Matrix]`. |
| Broadcasting | `add` / `sub` broadcast only a **1-row** matrix. `mul` is exact-shape only. |

Baseline API you can rely on:

- `matrix.Matrix` — `from_rows`, `get`, `matmul`, `zeros`, `transpose`, `add`, `sub`,
  `mul`, `scale`, `relu`
- `layers` — `random_matrix(rows, cols, scale)`, `he_matrix`, `xavier_matrix`,
  `relu_backward(pre_act, grad)`, `sum_rows(m)`
- Tests: `tests/matrix_test.pryst` (primitive coverage), `tests/xor.pryst` (trains a
  `2 -> 8 -> 1` MLP, gradient-checks every entry of `w1`, `b1`, `w2`, `b2`)

---

## 1. Text pipeline

**Goal:** turn a `.txt` file into integer token sequences and back.

**Learn**

- What a character-level vocabulary is, and why vocab order does not matter as long as
  encode/decode agree.
- Autoregressive framing: input is `tokens[i .. i+T]`, target is `tokens[i+1 .. i+T+1]`.
  The model predicts the *next* char at every position simultaneously.
- Why you need a train/val split: loss on training text always goes down; val loss tells
  you whether it generalized or memorized.
- Sampling a batch = picking random start offsets, not shuffling the text.

**Get the data** — Tiny Shakespeare (~1.1 MB) is not in the repo. Download it first:

```sh
mkdir -p data && curl -o data/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

**Implement** — new `text.pryst`

```text
read_file(path) -> String
build_vocab(text) -> (Map[String, UInt], Vec[String])   # stoi / itos
encode(text, stoi) -> Vec[UInt]
decode(tokens, itos) -> String
split(tokens, ratio) -> (train, val)
batch(tokens, T, count) -> Vec of (x: Vec[UInt], y: Vec[UInt])
```

- `T = 32` (context length), `count = 16` (sequences per optimizer step).
- Keep `x` and `y` as separate copies; do not alias into the source vector.
- Sample start offsets only within the train split, and only where `start + T + 1`
  is in range.

**Verify** (new `tests/text_test.pryst`)

- Encode then decode a known string → identical output.
- Vocab size matches unique-character count; Tiny Shakespeare ≈ 65.
- `y[t] == x[t+1]` for every `t` in every sampled batch.
- No batch start index falls inside the val range.
- Same `seed_rng` value → same batch sequence.

**Pitfalls**

- Forgetting newline in the vocab, so generated text never has line breaks.
- Splitting by shuffling: adjacent characters are correlated; a contiguous split is
  the honest one.
- Off-by-one in the target window, silently training the model to copy its input.

**Stop gate:** roundtrip and shift tests pass.

---

## 2. Softmax and cross-entropy

**Goal:** the loss function, with a stable forward and a correct gradient.

**Learn**

- Why softmax needs the max-subtraction trick: `exp` overflows for large logits, and the
  shift cancels out of the ratio, so it changes nothing mathematically.
- Log-sum-exp as the direct route to loss: never compute `ln(p)` after a softmax that
  may contain exact zeros.
- Why the gradient of cross-entropy w.r.t. logits is simply `p - one_hot`. It is the
  cleanest gradient in the whole model — get it right once and reuse it everywhere.
- Loss normalization: mean over `T` positions. Fix this convention now, because every
  learning rate later depends on it.

**Implement** — add to `layers.pryst`

```text
softmax_rows(m) -> Matrix            # row-wise, max-subtracted
logsumexp_rows(m) -> Vec[Float]      # one value per row
cross_entropy(logits, targets) -> Float
cross_entropy_grad(logits, targets) -> Matrix
```

Forward, per row:

```text
m      = max_j logits[j]
e_j    = exp(logits[j] - m)
Z      = sum_j e_j
lse    = m + ln(Z)
p_j    = e_j / Z
loss_t = lse - logits[target]
loss   = mean_t(loss_t)
```

Backward:

```text
dlogits[t][j] = (p[t][j] - (j == target[t] ? 1 : 0)) / T
```

Note the `/ T` is inside the gradient, matching the mean in the loss.

**Verify**

- Softmax rows sum to 1 within `1e-9`.
- Huge logits (`1e30`) and very negative logits do not produce `inf` / `NaN`.
- Loss of uniform logits equals `ln(V)` within `1e-9`.
- Finite-difference check of `cross_entropy_grad` on every entry of a small random
  logits matrix, at least one target being a non-trivial index.
- Hand-check one row: `dlogits` sums to 0 (mass is conserved).

**Pitfalls**

- Computing loss as `-ln(p[target])` after normalizing — loses precision and breaks on
  exact zeros.
- Forgetting `/ T`, so gradients scale with context length.
- Subtracting the max but then forgetting to add it back into `lse`.

**Stop gate:** all checks above pass. Initial loss on real data ≈ `ln(V)` ≈ 4.17 for
`V = 65`.

---

## 3. Milestone 3: bigram model

**Goal:** first model that reads text, learns, and writes text. A bigram predicts the
next character from the current character only — a Markov chain over the vocabulary.

**Learn**

- A bigram model is a single `W [V, V]` table: row `c` holds logits for the next
  character given current character `c`. This is the baseline every later model must
  beat.
- Forward = **gather** rows. Backward = **scatter-add** rows. Repeated tokens mean the
  same row receives gradient from several positions; they must be *added*, never
  overwritten.
- Sampling loop: probabilities → cumulative sum → one `rand()` draw → first index where
  the cumulative sum passes the draw.
- Expected numbers: uniform init gives loss ≈ `ln(V)`; a trained char bigram on Tiny
  Shakespeare lands around 2.4–2.6. If loss stays at 4.17, nothing is learning.

**Implement**

```text
forward(W, tokens) -> logits [T, V]        # logits[t] = W[tokens[t]]
backward(W, tokens, dlogits) -> dW [V, V]  # dW[tokens[t]] += dlogits[t]
sgd_step(W, dW, lr)                        # W -= lr * dW
sample(W, seed_token, n) -> Vec[UInt]
```

Training loop shape:

```text
zero grad accumulators
repeat 16 times:
    (x, y) = one sampled sequence
    logits = forward(W, x)
    loss  += cross_entropy(logits, y)
    dW    += backward(W, x, cross_entropy_grad(logits, y))
dW /= 16
W -= lr * dW
every N steps: eval on a fixed val batch, print loss, print a sample
```

Use plain SGD here. Adam comes later; you want the simplest possible optimizer while
you are still validating the loss and gradient plumbing.

**Verify** — new `tests/bigram.pryst`

- Full-model gradient check: perturb single entries of `W` (including entries whose
  gradient is non-zero) and compare against `dW`.
- Loss at step 0 ≈ `ln(V)`.
- Overfit a ~200-char string until loss approaches its bigram conditional entropy. This
  proves the pipeline end to end. It will **not** reach zero, because the same character
  has different successors (the first 200 chars of Tiny Shakespeare bottom out at
  ≈ 1.33). Compute the floor from pair counts:
  `-sum_(a,b) count(a,b) * ln(count(a,b) / count(a)) / num_pairs`, where `count(a)`
  counts `a` as the first character of a pair.
- After real training: val loss ≤ ~2.6, and not much worse than train loss.
- Generated text shows plausible character frequencies, spaces, and name-like shapes.
  It will still be gibberish — that is success for this milestone.

**Pitfalls**

- Scatter-assign instead of scatter-add in backward (silently wrong; gradient check
  catches it).
- Accumulated gradients never zeroed, so loss explodes after a few steps.
- Learning rate too low: each row of `W` only gets a small share of the averaged
  gradient, so the bigram needs `10`–`50`. At `0.1`, loss is still ≈ 3.4 after 2000
  steps. This large value is for the bigram only; do not carry it over to the GPT.
- Eval that samples *fresh random* val batches each time, making losses incomparable.
  Use a fixed batch.

**Measure speed now** — before building the GPT, time `matmul` at the sizes you will
use (`[32, 32] x [32, 128]` and `[32, 128] x [128, 32]`) and one fake train step (16
sequences, each doing a forward and backward's worth of `matmul`s for 2 layers). Use
this to judge whether the sizing ladder in step 7 is feasible. If it is far too slow,
optimize `matmul` now and re-run `tests/matrix_test.pryst`.

**Stop gate:** bigram trains, val loss ≤ ~2.6, samples print, throughput recorded.
Commit.

---

## 4. Reusable gradient-check harness

**Goal:** stop copy-pasting finite-difference code for every new layer.

**Learn**

- Central difference `(f(w+ε) - f(w-ε)) / (2ε)` is second-order accurate; `ε = 1e-5`
  is a good default for f64. One-sided differences are half as accurate.
- Absolute tolerance is fine for tiny models; for bigger gradients use relative error
  `|a - n| / max(|a|, |n|, 1e-8)`.
- A good harness perturbs one flat entry of one parameter at a time and reports the
  worst case, so a single bad entry is not hidden by an average.

**Implement** — new `tests/gradcheck.pryst` (or a helper in a shared test module)

```text
check_param(loss_fn, param, analytical, indices) -> max relative error
```

`loss_fn` is whatever closure-free shape the language allows — likely a function taking
all params plus a `param_id` selector, as `tests/xor.pryst` already does.

**Verify**

- Deliberately break a gradient (multiply one by 2) and confirm the harness reports a
  large error. A harness that never fails is worthless.

**Stop gate:** harness catches an intentionally wrong gradient.

---

## 5. GPT building blocks

One block at a time. Each needs forward, backward, a shape contract, and a gradient
check. Write them as free functions in `layers.pryst` (or split into `attention.pryst`
/ `norm.pryst` if it gets crowded).

To gradient-check a block on its own you need a scalar loss. Use `L = sum(out * R)`
(elementwise), where `R` is a fixed random matrix shaped like `out`; then `dout = R`.
Do not use plain `sum(out)`: it gives LayerNorm near-zero input gradients, so the check
proves little.

### 5a. Linear layer

```text
Y  = X W + b        X[M,K]  W[K,N]  b[1,N]  Y[M,N]
dX = dY Wᵀ
dW = Xᵀ dY
db = sum_rows(dY)
```

Bias gradient must be summed over rows — `layers.sum_rows` already does this. Gradient
check `dX`, `dW`, `db` separately.

### 5b. LayerNorm (per row, learnable `gamma`, `beta` of shape `[1, D]`)

```text
mu    = mean(x)
var   = mean((x - mu)²)
xhat  = (x - mu) / sqrt(var + eps)      eps = 1e-5
y     = gamma * xhat + beta
```

Backward, per row, given `dy`:

```text
dgamma += sum(dy * xhat)
dbeta  += sum(dy)
dxhat   = dy * gamma
dx      = (1 / sqrt(var + eps)) * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
```

The two `mean(...)` terms are the part people forget; without them gradients are wrong
in a way that still trains, just badly. Cache `xhat` and `inv_std` from forward.
Gradient check `dx`, `dgamma`, `dbeta`.

### 5c. Embedding lookup

```text
forward:  out[t] = table[token[t]]
backward: dtable[token[t]] += dout[t]      # scatter-ADD
```

Token embedding table `[V, D]`, position embedding table `[T, D]`. Position ids are
`0..len-1`. Scatter-add again — a repeated character must accumulate.

### 5d. Causal self-attention (single head)

Shapes: `X [T, D]`, all projections (`Wq`, `Wk`, `Wv`, `Wo`) `[D, D]`, scores and
probs `[T, T]`.

```text
Q = X Wq + bq
K = X Wk + bk
V = X Wv + bv
S = (Q Kᵀ) / sqrt(D)
S[row][col] = -1e9   for col > row        # causal mask, BEFORE softmax
P = softmax_rows(S)
H = P V
O = H Wo + bo                              # output projection
```

Backward given `dO`:

```text
dWo = Hᵀ dO
dbo = sum_rows(dO)
dH = dO Woᵀ
dV = Pᵀ dH
dP = dH Vᵀ
dS = softmax_backward(P, dP)              # see below
dS = dS / sqrt(D)
dQ = dS K
dK = dSᵀ Q
then backprop dQ, dK, dV through their linear layers
```

Row-wise softmax backward:

```text
dS[i][j] = P[i][j] * (dP[i][j] - sum_k P[i][k] * dP[i][k])
```

Cache `Q`, `K`, `V`, `P`, `H` from forward. Tests beyond gradient checking:

- **Causal leak test** — change the token at position `t`, assert every output row
  before `t` is bit-identical. This is the single most important attention test.
- Row sums of `P` are 1, and `P[row][col] == 0` (≈0) for `col > row`.
- Each row of `H` (before `Wo`) is a weighted average of value rows, so every entry
  stays between the min and max of its column in `V`.

### 5e. Feed-forward network and residual

```text
h    = relu(X W1 + b1)      W1 [D, 4D]
out  = h W2 + b2            W2 [4D, D]
```

Residual: `X_out = X + sublayer(X)`. Backward of a residual add sends the incoming
gradient to **both** branches; add them where they rejoin. This is the other place
people silently drop a gradient.

**Stop gate:** every block above gradient-checks clean, causal test passes.

---

## 6. Assemble the GPT

**Goal:** one model struct, one forward, one backward, one gradient struct.

**Learn**

- Pre-LN ordering: normalize *before* the sublayer, add the sublayer output back to the
  un-normalized stream. `X = X + Attn(LN(X))`, then `X = X + FFN(LN(X))`. This is what
  makes deep transformers trainable without a warmup schedule.
- Why a cache struct is mandatory: backward needs forward intermediates (`xhat`,
  `inv_std`, `P`, ReLU pre-activations). Recomputing them is correct but doubles work.
- Parameter init: small embeddings, He for ReLU inputs, Xavier for attention/output
  projections, zeros for biases. `layers.he_matrix` / `layers.xavier_matrix` exist.
- A final LayerNorm before the output head is standard and stabilizes training.

**Implement** — new `model.pryst`

The model input is `X[t] = token_emb[token[t]] + pos_emb[t]`. In backward, the gradient
of `X` goes unchanged to **both** embedding tables.

```text
struct Config:  V, T, D, num_layers, ffn_dim
struct Params:  token_emb, pos_emb,
                per layer: ln1_g, ln1_b, Wq,bq, Wk,bk, Wv,bv, Wo,bo, ln2_g, ln2_b, W1,b1, W2,b2,
                final ln gamma/beta, head W, head b
struct Cache:   indices, per-layer xhat/inv_std/Q/K/V/P/relu pre-act, ...
struct Grads:   same fields as Params
forward(params, config, tokens) -> (logits [T, V], cache)
backward(params, config, cache, dlogits) -> Grads
```

Keep it strictly 2D `(Time, Dim)` — no batch dimension. Sequences are processed one at a
time and gradients accumulate.

**Verify** — new `tests/gpt_gradcheck.pryst` and `tests/gpt_overfit.pryst`

- Full-model gradient check on a **tiny** config: `V=6, T=4, D=4, num_layers=1`. Sample
  entries from every parameter group (token emb rows actually used, pos emb, LN
  gamma/beta, Q/K/V/O, FFN, head). At least one non-zero gradient per group.
- Initial loss ≈ `ln(V)`.
- **Overfit one fixed batch of 16 sequences to near-zero loss.** A small residual is
  fine: sequences with identical prefixes can have different next characters. If loss
  stalls well above that, do not tune anything — go back and re-check the block that the
  gradient check implicates.

**Pitfalls**

- Residual gradient dropped on one branch: model trains slowly, never overfits.
- Position embeddings not offset when context is cropped.
- Cache fields captured before the op that changes them (stale activations).
- Sharing one cache buffer across layers.
- Learning-rate scale mismatched to loss normalization (see step 2).

**Stop gate:** tiny-model gradient check clean **and** single-batch overfit works.

---

## 7. Training loop and optimizer

**Goal:** make it actually learn from the dataset.

**Learn**

- Adam: per-parameter first and second moment estimates with bias correction, so early
  steps are not tiny. Standard values `beta1=0.9`, `beta2=0.999`, `eps=1e-8`,
  `lr=1e-3`.
- Gradient accumulation: sum gradients over 16 sequences, then divide by 16, then take
  one optimizer step. Mathematically identical to a batch of 16.
- Gradient clipping (global L2 norm, e.g. `1.0`) as cheap insurance against a bad step
  blowing up the weights.
- Why you eval on a *fixed* batch and log tokens/sec: loss curves are meaningless if the
  eval set changes, and throughput tells you whether the plan's sizes are even feasible
  in Pryst.

**Implement** — new `train.pryst`

```text
adam_step(params, grads, state, step, lr, betas, eps)
global_grad_norm(grads) -> Float
train_step(params, grads_accum, config, batch) -> loss
evaluate(params, config, fixed_val_batch) -> mean loss
```

Adam update:

```text
m = b1*m + (1-b1)*g
v = b2*v + (1-b2)*g*g
mhat = m / (1 - b1^step)
vhat = v / (1 - b2^step)
param -= lr * mhat / (sqrt(vhat) + eps)
```

Use SGD first to overfit one batch (simplest possible signal), then switch to Adam for
real training.

**Verify**

- The first Adam step has size ≈ `lr` for every entry with a non-zero gradient,
  whatever the gradient's magnitude.
- Adam reduces the loss on a quadratic bowl to near zero.
- Training loss decreases steadily; val loss decreases and then flattens.
- Loss does not go `NaN`. If it does: lower LR, clip gradients, re-check LayerNorm and
  softmax stability.
- Printed throughput is enough to finish a run in reasonable time.

**Pitfalls**

- Bias correction omitted: first ~10 steps barely move.
- Adam state reset every step, or shared across parameters.
- Accumulated grads not divided by 16 (effective LR 16× too high).
- Optimizer updating a parameter with the wrong shape due to broadcasting.

**Sizing ladder** — climb only when the previous rung trains:

1. `T=8,  D=16, layers=1` — debug rung
2. `T=16, D=32, layers=1`
3. `T=32, D=32, layers=2` — spec size
4. `T=32, D=64, layers=2` — if throughput allows

Only optimize `matmul` (`matrix.pryst:41`, naive `push`-based triple loop) once
throughput is measured (step 3) and shows it is needed. Loop order `i-k-j` with in-place
accumulation is usually the first win.

**Stop gate:** val loss beats the bigram baseline from step 3.

---

## 8. Inference and generation

**Goal:** turn logits into text.

**Learn**

- Sampling vs. greedy (`argmax`). Greedy is deterministic and repetitive; sampling with
  temperature gives variety.
- Temperature: divide logits by `temp` before softmax. `temp < 1` sharpens, `temp > 1`
  flattens, `temp -> 0` approaches greedy.
- Context cropping: keep only the last `T` tokens, and reset position ids to `0..len-1`.

**Implement** — in `train.pryst` or a new `generate.pryst`

```text
generate(params, config, prompt_tokens, n, temp) -> Vec[UInt]
```

```text
for each new token:
    ctx  = last min(len, T) tokens
    logits, _ = forward(params, config, ctx)
    last = logits row len(ctx)-1
    probs = softmax_rows(last / temp)
    u = rand()
    pick first index where cumulative sum >= u
    append, print_inline
```

**Verify**

- Greedy generation is reproducible run to run.
- Same seed + same temp → identical output.
- With `temp` very small, output equals greedy output.
- A prompt longer than `T` does not crash and produces sane text.
- Probabilities sum to 1 before sampling (a wrong cumulative sum biases generation
  toward index 0).

**Pitfalls**

- Taking logits from the wrong row (always use the last position of the *cropped*
  context).
- Sampling with `>=` vs `>` on the cumulative sum, skewing toward the first token.
- Never printing a trailing newline after `print_inline`.

**Stop gate:** generated text shows word-like structure, punctuation, and line breaks.

---

## 9. Milestone acceptance

All of these, together, are "done":

- [ ] `tests/matrix_test.pryst` and `tests/xor.pryst` still pass unchanged
- [ ] Bigram trains; val loss well below `ln(V)`
- [ ] Every GPT block has its own gradient check
- [ ] Full-model gradient check passes on a tiny config
- [ ] Single-batch overfit reaches near-zero loss
- [ ] Full training run: val loss beats the bigram baseline
- [ ] Causal leak test passes
- [ ] Generation is reproducible under a fixed seed

## 10. After the MVP (do not start early)

In rough value order: multi-head attention (reshape `[T, D]` into `[T, H, D/H]`),
checkpoint save/load, weight tying between token embedding and output head, AdamW
decoupled weight decay, dropout, longer context, BPE tokenizer.

---

## Debugging ladder

When something does not learn, walk down in this order. Each rung isolates a smaller
system than the one above it.

1. Is loss `NaN`? → softmax / LayerNorm stability, LR too high.
2. Is initial loss ≈ `ln(V)`? If not, logits are wrong at step 0 (init scale, bias
   broadcasting, wrong head shape).
3. Can it overfit **one** batch? If no, backward is wrong somewhere.
4. Do per-block gradient checks pass? Find the first block that fails.
5. Is train loss falling but val loss rising? → overfitting; smaller model or more data.
6. Is nothing moving at all? → LR, gradient accumulation normalization, grads not
   applied, params aliased.
