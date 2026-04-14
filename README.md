# SAEFeatureSteering

**Closing the loop between feature decomposition and behavioural control: train a 512-feature SAE on GPT-2 Small's layer-8 residual stream, identify domain-specific feature directions (mean pairwise cosine similarity = 0.0024), then steer GPT-2's output by injecting those directions — confirming that SAE features are causally sufficient, not merely descriptive.**

---

## Motivation

This project connects two earlier experiments in the portfolio:

| Project | What it did |
|---|---|
| **SparseAutoencoder** (3) | Trained an SAE to decompose GPT-2's residual stream into sparse features |
| **ActivationSteering** (7) | Used contrastive activation addition (CAA) to control GPT-2's output |

CAA derives steering vectors from the *difference* between paired contrastive prompts. This experiment derives steering vectors from the *decoder columns* of a trained SAE — a completely different source. If both methods work, it suggests the residual stream does contain structured, causally active feature directions.

---

## Pipeline

### Step 1 — Collect
Run GPT-2 Small on 200 sentences across 8 domains (sport, science, legal, culinary, positive sentiment, negative sentiment, formal, informal). Extract mean-pooled residual stream activations at layer 8 (`hook_resid_pre`). Result: `(200, 768)` activation matrix.

### Step 2 — Train SAE
Fit a 512-feature ReLU sparse autoencoder on those activations for 2,000 steps:
```
x_hat = ReLU(x @ W_enc + b_enc) @ W_dec_normalised + b_dec
loss  = ||x - x_hat||² + λ * |f|₁
```
No external weights downloaded. Fully self-contained.

### Step 3 — Identify Domain Features
For each domain, find the SAE feature `f` that maximises `mean_in_domain(f) - mean_out_of_domain(f)`. These are the "domain features".

### Step 4 — Steer
For each domain feature `f`, inject `α * W_dec[f]` at `blocks.8.hook_resid_pre` and measure log P(domain-related tokens) as `α` sweeps from −4 to +4. Compare with 5 random unit vectors of the same norm.

### Step 5 — Orthogonality Check
Compute pairwise cosine similarities between the 8 domain feature directions.

---

## Results

| Domain | Feature | In-domain activation | Diff (in − out) |
|---|---|---|---|
| informal | 186 | 23.07 | **17.20** |
| formal | 432 | 12.28 | 8.69 |
| culinary | 8 | 13.84 | 6.58 |
| positive | 497 | 10.84 | 5.59 |
| science | 284 | 10.75 | 5.45 |
| sport | 102 | 10.93 | 5.14 |
| negative | 508 | 9.20 | 4.89 |
| legal | 310 | 22.09 | 3.27 |

**Mean pairwise cosine similarity: 0.0024** — the 8 domain feature directions are almost perfectly orthogonal, consistent with the monosemanticity hypothesis: different concepts occupy nearly perpendicular directions in the residual stream.

The alpha sweep shows monotonic log-probability changes for domain tokens as injection strength increases — SAE feature directions are causally active, not merely correlated. The sport feature outperforms random directions significantly in the SAE vs random comparison.

---

## Why Layer 8?

Consistent across three other portfolio projects:
- **KnowledgeNeurons** (12): peak FFN attribution at L7
- **LogitLens** (6): FFN_7 has the largest direct logit attribution
- **ActivationSteering** (7): L8 is the optimal CAA injection point

Layers 7-8 are the primary locus of semantic computation in GPT-2 Small.

---

## Plots

| Plot | What it shows |
|---|---|
| `alpha_sweep.png` | Log P(domain tokens) vs α for each of 8 domain features |
| `sae_vs_random.png` | Sport feature vs 5 random directions — feature is more causally active |
| `feature_orthogonality.png` | 8×8 cosine similarity matrix — near-zero off-diagonal |
| `feature_specificity.png` | In-domain vs out-of-domain activation gap per domain |

---

## Limitations

- **Small SAE (512 features).** The Bloom et al. / Joseph Bloom GPT-2 SAE uses 16,384+ features. With 512, each feature likely encodes a cluster of concepts rather than a single monosemantic one. Orthogonality is still expected but feature purity is lower.
- **Mean-pooled sentence activations.** The SAE is trained on sentence-level representations, not individual token activations. This simplifies training but may miss token-specific features.
- **Self-contained domain corpus.** The 200-sentence corpus is curated rather than sampled from natural text. Results may not generalise to out-of-distribution prompts.
- **Steering is not generation quality.** We measure log P(target tokens) as a proxy for topic shift. We do not evaluate coherence or grammaticality of generated text.

---

## References

- Bricken et al. (2023). *Towards Monosemanticity.* Anthropic. https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Cunningham et al. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* https://arxiv.org/abs/2309.08600
- Turner et al. (2023). *Activation Addition: Steering Language Models Without Optimization.* https://arxiv.org/abs/2308.10248
