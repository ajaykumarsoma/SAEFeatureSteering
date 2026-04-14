"""
SAE Feature Steering — Closing the Loop Between Decomposition and Control
=========================================================================
Projects 3 (SparseAutoencoder) and 7 (ActivationSteering) each deal with
feature representation and behaviour control separately. This experiment
unifies them: train a compact SAE on GPT-2 Small's layer-8 residual stream,
identify interpretable feature directions by their top-activating tokens,
then use those directions as steering vectors and measure the causal effect.

The key question: are SAE feature directions CAUSALLY sufficient for steering,
or are they merely descriptive? If monosemanticity holds, then adding
alpha * W_dec[feature] to the residual stream at layer 8 should specifically
shift GPT-2's output toward the concept that feature encodes.

Pipeline:
  1. COLLECT: run GPT-2 Small on 200 diverse sentences across 8 domains
     (sport, science, legal, culinary, positive/negative sentiment, formal,
     informal) and collect layer-8 resid_pre activations: shape (N, 768).
  2. TRAIN: fit a 512-feature ReLU SAE (L1 sparsity loss) on those activations
     for 2000 steps. No external weights or downloads required.
  3. IDENTIFY: for each SAE feature, find its top-5 most-activating text
     snippets. Manually confirm which features correlate with which domain.
  4. STEER: for 4 confirmed domain features, inject alpha * W_dec[feature]
     at GPT-2's layer-8 hook_resid_pre and measure token probability shifts.
  5. COMPARE: measure steerability of SAE features vs random unit vectors
     of the same norm — confirms SAE directions are meaningfully structured.

Why layer 8?
  Consistent with KnowledgeNeurons (project 12, peak attribution at L7)
  and LogitLens (project 6, FFN_7 dominant DLA), layers 7-8 are the
  primary locus of semantic computation in GPT-2 Small.

Hardware: CPU only (~3 minutes total).
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer

DEVICE      = "cpu"
SEED        = 42
torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

HOOK_LAYER  = 8       # layer-8 resid_pre (consistent with other projects)
N_FEATURES  = 512     # SAE dictionary size
SAE_STEPS   = 2000
SAE_LR      = 2e-4
L1_COEF     = 1e-3
ALPHAS      = [-4, -2, 0, 2, 4]
GEN_TOKENS  = 25

# ── Domain corpus ─────────────────────────────────────────────────────────────
# 25 sentences per domain, 8 domains = 200 sentences total.
# Curated for clear domain signal, diverse syntax, and no overlap.
CORPUS = {
  "sport": [
    "The athlete trained relentlessly for the upcoming championship.",
    "A record-breaking sprint secured the gold medal for the team.",
    "The referee blew the whistle to signal the end of the match.",
    "The goalkeeper made an incredible save in the final minute.",
    "Fans celebrated the stunning victory late into the night.",
    "The marathon runner collapsed but recovered before the finish line.",
    "A powerful serve gave the tennis player a decisive advantage.",
    "The basketball team rallied from twenty points down to win.",
    "The cyclist climbed the mountain stage with extraordinary stamina.",
    "Scouts identified several promising young talents at the tournament.",
    "The swimming team broke four national records in a single day.",
    "A last-minute penalty gave the home side all three points.",
    "The boxing match ended abruptly in the third round.",
    "Crowds cheered as the sprinter crossed the finish line first.",
    "The coach demanded greater intensity during training sessions.",
    "The rugby team dominated the scrum throughout the entire game.",
    "An unexpected injury forced the star player to withdraw.",
    "The kayaker navigated the rapids with remarkable precision.",
    "The ski jump set a new distance record at the winter games.",
    "The football manager announced changes to the starting lineup.",
    "The horse raced ahead of the field in the final furlong.",
    "Ticket sales for the grand final exceeded all expectations.",
    "The decathlete performed consistently well across all ten events.",
    "The yacht crew battled strong winds throughout the offshore race.",
    "A silver medal was awarded after the photo finish review.",
  ],
  "science": [
    "Researchers published their findings in a peer-reviewed journal.",
    "The clinical trial demonstrated statistically significant results.",
    "A new enzyme was synthesised in the laboratory overnight.",
    "The telescope captured unprecedented images of distant galaxies.",
    "Scientists measured a sharp increase in atmospheric methane levels.",
    "The vaccine candidate showed strong immunogenicity in early trials.",
    "A collaboration between universities produced a breakthrough model.",
    "The particle accelerator detected a previously unknown decay pathway.",
    "Genomic sequencing revealed unexpected mutations in the sample.",
    "The algorithm accurately predicted protein folding structures.",
    "Marine biologists catalogued three new species in a single expedition.",
    "The quantum computer outperformed classical processors on the task.",
    "Laboratory conditions were carefully controlled to eliminate bias.",
    "A controlled experiment confirmed the proposed causal mechanism.",
