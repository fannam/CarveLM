# Pruners

This package contains the structural transformation side of the library. It is shared by `carve_lm.llm.pruners` and
`carve_lm.vlm.components.language.pruners`; both register the same pruners under these names:

- `width`
- `width.group`
- `width.channel`
- `component`
- `depth.block`
- `depth.layer`

This document focuses on the selection rules and tensor rewrites that the current implementation applies.

## Notation

- `L`: number of decoder layers.
- `H_q`: number of query heads.
- `H_kv`: number of key/value heads.
- `q = H_q / H_kv`: query heads per KV group.
- `d_h`: head dimension.
- `D = H_q d_h`: hidden size.
- `D_ff`: MLP intermediate size.
- `TopK(s, k)`: indices of the `k` largest scores in `s`, then sorted in ascending index order before slicing.
- `r`: pruning ratio.
- `m`: `min_keep_per_layer`.

## Width Pruner (`width`)

Implemented by `WidthPruner` in `width.py`.

### Generic keep rule

For any per-layer score vector `s_l`, the kept index set is

`K_l = TopK(s_l, k)`

The pruner always keeps the largest scores and physically slices weights to the kept indices.

### Query-head pruning

Target head count `H_q'` must satisfy

- `H_q' < H_q`
- `H_q' >= H_kv`
- `H_q' mod H_kv = 0`

For each kept head `h in K_l`, define its row block

`R(h) = {h d_h, ..., (h + 1) d_h - 1}`

Then the rewritten projections are

- `W_q' = W_q[R(K_l), :]`
- `b_q' = b_q[R(K_l)]` if a bias exists
- `W_o' = W_o[:, R(K_l)]`
- `b_o' = b_o`

Only `q_proj` and `o_proj` are sliced because query-head pruning preserves the original KV heads.

### Attention-group pruning

Target KV-group count `G'` must satisfy `0 < G' < H_kv`.

Let `K_l = TopK(s_l, G')` be the kept KV groups. Each kept group expands to:

- KV rows:
  `R_kv(g) = {g d_h, ..., (g + 1) d_h - 1}`
- Query-head rows:
  `R_q(g) = union_{h = g q}^{(g + 1) q - 1} {h d_h, ..., (h + 1) d_h - 1}`

The rewritten projections are

- `W_q' = W_q[R_q(K_l), :]`
- `W_k' = W_k[R_kv(K_l), :]`
- `W_v' = W_v[R_kv(K_l), :]`
- `W_o' = W_o[:, R_q(K_l)]`

`group_importance` comes from `estimate_attention_groups()` (one score per KV group per layer).

### MLP-neuron pruning

Target width `D_ff'` must satisfy `0 < D_ff' < D_ff`.

With `K_l = TopK(s_l, D_ff')`, the rewritten matrices are

- `W_gate' = W_gate[K_l, :]`
- `W_up' = W_up[K_l, :]`
- `W_down' = W_down[:, K_l]`

Biases are sliced on output rows where they exist.

### Embedding-channel pruning

Target hidden size `D'` must satisfy `0 < D' < D`.

If the user passes a mapping of per-module channel scores, the code first collapses them into a single global
score vector with

`s_global(c) = sum_m s_m(c)`

Then `C = TopK(s_global, D')` is used to slice every tensor coupled to the residual channel:

- embedding columns,
- LM-head columns,
- norm weights and biases,
- attention input / output channels,
- MLP input / output channels.

This shrinks the model hidden size directly.

## Width-Group Pruner (`width.group`)

Implemented by `WidthGroupPruner` in `facade.py`.

This family works on discovered pruning groups instead of raw score tensors.

### Discovery: atomic groups

`discover_blockwise()` creates two kinds of groups.

### Attention group

For layer `l` and KV group `g`, one atomic attention group contains:

- all query rows attached to KV group `g`,
- the matching `k_proj` rows,
- the matching `v_proj` rows,
- the matching `o_proj` input columns.

Its exact row sets are

- `R_q(l, g) = union_{h = g q}^{(g + 1) q - 1} {h d_h, ..., (h + 1) d_h - 1}`
- `R_kv(l, g) = {g d_h, ..., (g + 1) d_h - 1}`

### MLP group

For layer `l` and neuron `i`, one atomic MLP group contains:

- row `i` of `gate_proj`,
- row `i` of `up_proj`,
- column `i` of `down_proj`.

### Selection with `WidthGroupConfig`

Let `C` be the candidate groups and `n_{f,l}` the number of groups in family `f` and layer `l`.

The nominal prune count is

`p_nominal = floor(r |C|)`

The hard upper bound imposed by `min_keep_per_layer = m` is

`p_max = sum_{f,l} max(0, n_{f,l} - m)`

So the actual target is

`p = min(p_nominal, p_max)`

The pruning plan is built greedily by iterating groups in ascending score order and pruning a group only if its
family-layer bucket still has more than `m` survivors left.

`scope` decides which units share one candidate set `C` (each with its own `r`):

- `scope = "family"` (default): all attention groups in `attention_layers`, and separately all MLP groups in
  `mlp_layers`, ranked across layers;
- `scope = "global"`: attention and MLP groups in one set (one `r`);
- `scope = "layer"`: every `(family, layer)` bucket on its own, so each layer loses `floor(r n_{f,l})` units.

`pruning_ratio` may be `{"attention": r_a, "mlp": r_m}` (not with `"global"`); a missing family uses `r = 0`.
In every scope the per-layer minimum-keep constraint holds for each `(family, layer)` bucket.

### Explicit selection

`WidthGroupPruner.select_groups(keep=...)` / `select_groups(prune=...)` skips all of the above and keeps exactly
the given groups; it only checks that the ids exist and every layer keeps at least one attention group and one MLP
neuron. `width.channel` and `depth.layer` accept the same call (depth: layer indices or `layer.<i>` ids).

### Execution

For each layer:

- kept attention groups are converted back into kept query rows and kept KV rows,
- `q_proj`, `k_proj`, `v_proj`, and `o_proj` are sliced,
- attention metadata is patched to the new head counts,
- `gate_proj`, `up_proj`, and `down_proj` are sliced for kept MLP neurons.

If a layer keeps all groups of one family, that family is left unchanged.

## Width-Channel Pruner (`width.channel`)

Implemented by `WidthChannelPruner` in `facade.py`.

This family removes channels of the **residual stream** (the hidden / embedding dimension `D`) across the entire
model. Attention heads, `head_dim` and rotary position embeddings are untouched, so it is valid for every RoPE
decoder (Llama, Mistral, Qwen2/3, and the language model of Qwen-VL), including models whose `head_dim` is not
`D / H_q`.

### Discovery: one group per hidden channel

`discover_channelwise()` creates one group `channel.hidden<i>` per residual index `i in {0, ..., D - 1}`. It
touches:

- embedding / LM-head column `i`,
- coordinate `i` of the final norm and of every layer's input / post-attention norm,
- input column `i` of `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`,
- output row `i` of `o_proj` and `down_proj`.

### Selection with `WidthChannelConfig`

The code first computes the unrounded hidden size target

`D_raw = max(1, D - floor(D r))`

Then it rounds this down to a multiple of `rho = round_to if round_to is not None else H_q`:

`D_keep = D_raw - (D_raw mod rho)` (or `rho` if that is non-positive),

and keeps the `D_keep` highest-scoring channels. `select_groups(keep=...)` keeps an arbitrary set instead.

### Execution

With `R_keep` the kept residual indices, embeddings / LM head keep columns `R_keep`, norms keep coordinates
`R_keep`, `q/k/v/gate/up_proj` keep input columns `R_keep`, and `o_proj` / `down_proj` keep output rows `R_keep`.
On multimodal models the vision mergers' output rows are cut to `R_keep` as well, so image features
still line up with the language embeddings. `hidden_size` becomes `|R_keep|`; `head_dim` is written to the config explicitly so models whose config derives it
from `hidden_size / num_heads` reload with the original head width.

> **Estimator note.** On SmolLM2-135M, removing 5% of hidden channels raised perplexity 9.4 → ~1700 with
> `magnitude.channel` scores, ~35 with random ones and 18.4 with activation scores
> (`ActivationEstimator.estimate_embedding_channels`, summed over norm sites, passed to `select`). A few residual
> channels carry very large activations that weight norms do not reveal.

### Vision towers (`vlm.components.vision`, `width.channel`)

Hugging Face vision attention ties its inner width to the hidden size (`qkv: dim -> 3 dim`,
`head_dim = hidden_size / num_heads`), so vision hidden-channel pruning must shrink each head. With 2D RoPE (Qwen
vision towers) a head's first half is split into row and column frequencies (`d_h / 4` each, one shared table) and
`rotate_half` pairs channel `c` with `c + d_h / 2`. The prunable unit is therefore one **rotary frequency** `f`:
channels `(f, f + d_h/4, f + d_h/2, f + 3 d_h/4)` of every head. After pruning, the rotary table keeps exactly
the kept frequencies, so every remaining channel rotates by its original angle; the learned position embedding
(Qwen3-VL) and the patch embedding width are sliced/updated too. Explicit `keep_channel_indices` that split a
frequency group raise an error. Towers without RoPE keep one channel per unit.

## Component Pruner (`component`)

Implemented by `ComponentPruner` in `pruner_base.py`.

This pruner does not delete decoder layers. It replaces selected attention modules and selected MLP modules with
identity modules.

For attention scores `s_attn` and prune count `p_attn`, the kept set is

`K_attn = TopK(s_attn, L - p_attn)`

The pruned set is `P_attn = {0, ..., L - 1} \ K_attn`.

The same rule is applied independently to MLP scores and `p_mlp`.

For each `l in P_attn`, the attention submodule is replaced by adapter-made identity attention.
For each `l in P_mlp`, the MLP submodule is replaced by adapter-made identity MLP.

Because layers remain in place, this is component removal, not depth reduction.

## Depth-Block Pruner (`depth.block`)

Implemented by `DepthBlockPruner` in `pruner_base.py`.

This pruner removes whole decoder layers by deleting contiguous blocks.

### Input score layout

For block size `b`, the expected score array has length

`N_blocks = L - b + 1`

where entry `s_i` corresponds to interval

`I_i = [i, i + b - 1]`

### Non-overlapping block selection

The implementation sorts start indices by ascending score and greedily selects a start `i` if

`I_i cap I_j = empty`

for every previously selected block `j`.

This continues until `num_block_to_prune` blocks are chosen. Therefore the optimizer is:

- score-minimizing,
- greedy,
- interval-disjoint.

After selection, all layers in the chosen intervals are deleted from the layer list in reverse order. The kept layers
are then renumbered (`layer_idx`, used for KV-cache slots) and per-layer config lists such as `layer_types` are
remapped to the kept indices.

## Depth-Layer Pruner (`depth.layer`)

Implemented by `DepthLayerPruner` in `facade.py`. It keeps `L' = target_num_layers` decoder layers.

With `keep_strategy = "importance"` (the default), `select(layer_scores)` / `run(layer_scores)` take one score per
layer `s` (higher = more important, e.g. `similarity.block` or `perplexity.block` with `block_size=1`) and keep

`K = TopK(s, L')`

in their original order. With `keep_strategy = "prefix"` it keeps the first layers:

`K = {0, 1, ..., L' - 1}`

The pruned set is `P = {0, ..., L - 1} \ K`. The layer list is replaced by `[layers[i] for i in K]`, the kept layers
are renumbered as for `depth.block`, and `num_hidden_layers` is patched accordingly.

This is a true depth reduction because the decoder stack becomes shorter.

## Plans And Results

`width.group`, `width.channel`, and `depth.layer` return a `PruningResult` containing:

- the rewritten model,
- the `DiscoveryContext`,
- the selected `PruningPlan`,
- a manifest.

The mathematical part of the plan is always the same:

- discover the atomic units,
- assign one scalar score per unit,
- select the keep / prune set under family-specific constraints,
- slice tensors or remove modules accordingly.
