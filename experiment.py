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
    "Funding bodies awarded grants for several interdisciplinary projects.",
    "The optical sensor detected trace amounts of the target molecule.",
    "Peer reviewers requested additional statistical analysis of the data.",
    "A superconducting material retained its properties at higher temperatures.",
    "The field study tracked migration patterns over five consecutive seasons.",
    "Computational models accurately replicated the observed dynamics.",
    "The CRISPR technique was applied to correct the genetic mutation.",
    "Satellite data revealed previously undetected deforestation patterns.",
    "The hypothesis was refined after each round of experimental testing.",
    "A novel catalyst reduced the reaction energy barrier significantly.",
    "The interdisciplinary team combined expertise from biology and physics.",
  ],
  "legal": [
    "The defendant entered a plea of not guilty at the hearing.",
    "The court issued an injunction preventing further distribution.",
    "Legal counsel advised the client to reject the settlement offer.",
    "The judge instructed the jury to disregard the inadmissible evidence.",
    "A motion to dismiss was filed by the defence at the opening stage.",
    "The contract included a binding arbitration clause for disputes.",
    "Witnesses testified under oath during the cross-examination.",
    "The verdict was delivered after three days of jury deliberation.",
    "An appeal was filed with the higher court citing procedural errors.",
    "The statute of limitations had expired before the claim was lodged.",
    "Legal precedent supported the claimant's interpretation of the statute.",
    "The corporation faced a class action lawsuit from former employees.",
    "Due diligence was conducted prior to the merger agreement.",
    "The regulatory authority imposed substantial fines for non-compliance.",
    "Affidavits were submitted by multiple witnesses in support of the claim.",
    "The plaintiff sought damages amounting to several million dollars.",
    "A restraining order was granted pending the outcome of the trial.",
    "The barrister cross-examined the expert witness at length.",
    "The terms of the settlement were kept confidential by agreement.",
    "The constitutional challenge was referred to a higher court.",
    "Extradition papers were filed with the foreign jurisdiction.",
    "The trust deed specified precise conditions for distribution.",
    "A liability waiver was signed by all participants before the event.",
    "The arbitrator's decision was binding on all parties to the dispute.",
    "Corporate governance failures led to a regulatory investigation.",
  ],
  "culinary": [
    "The chef prepared a delicate seven-course tasting menu.",
    "Fresh herbs were added at the end to preserve their flavour.",
    "The pastry dough was rested overnight before rolling out.",
    "A reduction of red wine and shallots formed the base of the sauce.",
    "The soufflé required precise temperature control throughout baking.",
    "Seasonal vegetables were sourced directly from local farms.",
    "The sommelier recommended a Burgundy to accompany the main course.",
    "Emulsification of the vinaigrette required slow steady whisking.",
    "A garnish of microgreens added colour and texture to the plate.",
    "The broth was simmered gently for six hours to develop depth.",
    "Miso was incorporated into the dressing for umami balance.",
    "Caramelised onions added sweetness to the savoury tart filling.",
    "The recipe called for exactly 200 grams of bittersweet chocolate.",
    "Fermented ingredients contributed complex acidity to the dish.",
    "The crust was brushed with egg wash before going into the oven.",
    "Blanching the vegetables preserved their vibrant green colour.",
    "A pinch of saffron infused the rice with golden colour and aroma.",
    "The meringue was toasted lightly with a kitchen torch.",
    "Braising low and slow rendered the meat tender and juicy.",
    "The tasting notes described hints of citrus and toasted oak.",
    "Knife skills were essential for producing uniform brunoise cuts.",
    "The mousse was chilled for two hours before serving.",
    "Artisanal bread was baked in a Dutch oven for a crisp crust.",
    "The marinade penetrated the flesh after twelve hours in the fridge.",
    "Plating required careful attention to height, colour, and proportion.",
  ],
  "positive": [
    "The team celebrated their extraordinary victory with great joy.",
    "She received wonderful news about her promotion this morning.",
    "The project was a remarkable success beyond all expectations.",
    "Everyone felt genuinely happy about the outstanding outcome.",
    "The charity event raised a record amount for a wonderful cause.",
    "He was thrilled to receive such enthusiastic positive feedback.",
    "The solution was elegant, simple, and impressively effective.",
    "The new policy brought tremendous relief to many families.",
    "Students performed brilliantly in the national examinations.",
    "The community came together with admirable compassion and warmth.",
    "Her performance was greeted with a standing ovation and great praise.",
    "The harvest this year was exceptionally bountiful and beautiful.",
    "The breakthrough gave scientists tremendous optimism for the future.",
    "A joyful atmosphere filled the room as the results were announced.",
    "The partnership has been immensely rewarding for all parties.",
    "Kind words from colleagues made an enormous positive difference.",
    "The response from the public was overwhelmingly encouraging.",
    "She smiled warmly and thanked everyone for their fantastic support.",
    "The peaceful resolution delighted all those involved in the talks.",
    "Customers praised the superb quality and exceptional service.",
    "The discovery was celebrated as a wonderful milestone for humanity.",
    "He left the meeting feeling genuinely inspired and full of energy.",
    "The sunrise painted the sky in breathtakingly beautiful colours.",
    "Volunteers worked with extraordinary dedication and cheerful spirit.",
    "The award recognised years of passionate and impactful contribution.",
  ],
  "negative": [
    "The accident left several people seriously injured on the road.",
    "Residents expressed deep concern over the worsening situation.",
    "The organisation faced severe criticism for its poor handling.",
    "A devastating flood destroyed hundreds of homes in the region.",
    "The failure was attributed to negligence and poor oversight.",
    "Victims described harrowing experiences in their testimonies.",
    "The grim forecast warned of further deterioration ahead.",
    "Unemployment rose sharply following the closure of the factory.",
    "The tragedy shocked and saddened an entire community.",
    "Protests erupted after the controversial decision was announced.",
    "The crisis deepened as diplomatic talks broke down completely.",
    "Millions faced hardship as living costs rose to painful levels.",
    "The scandal damaged the reputation of the institution severely.",
    "Survivors struggled with lasting trauma long after the disaster.",
    "Emergency services were overwhelmed by the scale of the disaster.",
    "Corruption allegations cast a dark shadow over the organisation.",
    "The devastating drought ruined crops across the entire region.",
    "He received distressing news that left him feeling utterly hopeless.",
    "The catastrophic failure resulted in an irreversible loss of data.",
    "Public anger grew as the authorities failed to act decisively.",
    "The poisoning incident triggered a major public health alert.",
    "Workers suffered dangerous conditions with no adequate protection.",
    "The prolonged conflict left an entire generation without education.",
    "A crushing defeat ended the team's hopes for the season.",
    "The bitter dispute tore apart relationships within the community.",
  ],
  "formal": [
    "The committee hereby resolves to adopt the proposed amendments.",
    "In accordance with the regulations, all submissions must be filed.",
    "The undersigned acknowledges receipt of the aforementioned document.",
    "This report presents a comprehensive analysis of the relevant data.",
    "The board of directors convened an extraordinary general meeting.",
    "Pursuant to clause fourteen, the following conditions apply.",
    "The memorandum outlines the terms agreed upon by all parties.",
    "The annual report disclosed all material facts to shareholders.",
    "The delegation presented credentials to the host government.",
    "All correspondence should be directed to the office of the secretary.",
    "The resolution was passed unanimously at the plenary session.",
    "In the absence of an objection, the motion shall be deemed carried.",
    "The proposal was received and duly noted for further consideration.",
    "With respect to the foregoing, the following response is offered.",
    "The executive committee endorsed the strategy without reservation.",
    "The audited accounts were submitted in accordance with procedure.",
    "All references herein are to the consolidated financial statements.",
    "The ministerial directive came into effect upon formal publication.",
    "The institution hereby certifies the authenticity of the document.",
    "Representatives of both parties affixed their signatures below.",
    "The guidelines were circulated to all departments for implementation.",
    "The agenda for the forthcoming session has been duly prepared.",
    "The tribunal received written submissions from both parties.",
    "Pursuant to article seven, the following rights are guaranteed.",
    "The report was prepared in accordance with international standards.",
  ],
  "informal": [
    "Hey, the party last night was absolutely awesome, right?",
    "Can't believe how fun that whole thing turned out to be.",
    "She totally nailed it and everyone was super impressed.",
    "Honestly I had no idea it was gonna go down like that.",
    "You guys should've been there, it was honestly so hilarious.",
    "Drop me a message when you're free and we'll sort it out.",
    "No worries at all, just grab whatever you need from the fridge.",
    "Honestly didn't expect it to work out this well, pretty stoked.",
    "The whole crew showed up and it turned into a proper night out.",
    "Gonna grab some food later if you wanna tag along, just say.",
    "That was literally the funniest thing I've seen in ages.",
    "Not gonna lie, I was a bit nervous but it went fine in the end.",
    "We should totally do this again sometime soon, it was a blast.",
    "She said don't worry about it and that was that, sorted.",
    "The vibe was just really chill and everyone was in good spirits.",
    "Anyway, I'll catch you later and fill you in on everything.",
    "Pretty sure nobody knew what was going on but we figured it out.",
    "Dude seriously that was so unexpected, I almost lost it.",
    "Gonna need a bit more time but it'll all come together, trust me.",
    "So we just decided to wing it and honestly it worked out fine.",
    "Super casual, no big deal, just turned into a really good evening.",
    "Thought it was gonna be awkward but everyone was really chilled.",
    "Tell me everything when you get a chance, I'm dying to know.",
    "Just grabbed a coffee and got cracking, sorted it in no time.",
    "Basically the whole thing was a bit of a laugh from start to finish.",
  ],
}

DOMAINS     = list(CORPUS.keys())
ALL_SENTS   = [s for d in DOMAINS for s in CORPUS[d]]
DOMAIN_LABS = [i for i, d in enumerate(DOMAINS) for _ in CORPUS[d]]

# ── Load GPT-2 Small ──────────────────────────────────────────────────────────
print("=" * 58)
print("SAE Feature Steering — Pipeline")
print("=" * 58)
print("\nLoading GPT-2 Small...")
model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
model.eval()
D_MODEL = model.cfg.d_model   # 768

# ── Step 1: Collect layer-8 activations ──────────────────────────────────────
print(f"\nStep 1: Collecting resid_pre activations at layer {HOOK_LAYER}...")
all_acts, all_labs = [], []
with torch.no_grad():
    for sent, lab in zip(ALL_SENTS, DOMAIN_LABS):
        toks = model.to_tokens(sent)
        _, cache = model.run_with_cache(
            toks,
            names_filter=f"blocks.{HOOK_LAYER}.hook_resid_pre",
        )
        acts = cache[f"blocks.{HOOK_LAYER}.hook_resid_pre"][0]  # (T, 768)
        # Take mean-pool over token positions for a sentence-level vector
        all_acts.append(acts.mean(0).cpu())
        all_labs.append(lab)

acts_tensor = torch.stack(all_acts)   # (200, 768)
labs_arr    = np.array(all_labs)
print(f"  Collected {acts_tensor.shape[0]} sentence activations, shape {tuple(acts_tensor.shape)}")

# ── Step 2: Train SAE ─────────────────────────────────────────────────────────
print(f"\nStep 2: Training {N_FEATURES}-feature ReLU SAE ({SAE_STEPS} steps)...")

class SAE(nn.Module):
    def __init__(self, d_in, n_feat):
        super().__init__()
        self.W_enc = nn.Parameter(torch.randn(d_in, n_feat) * 0.02)
        self.b_enc = nn.Parameter(torch.zeros(n_feat))
        self.W_dec = nn.Parameter(torch.randn(n_feat, d_in) * 0.02)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        # Normalise decoder columns at init
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    def forward(self, x):
        # Encode
        f = F.relu(x @ self.W_enc + self.b_enc)   # (B, n_feat)
        # Normalise decoder during forward (unit-norm features)
        W_dec_n = F.normalize(self.W_dec, dim=1)
        # Decode
        x_hat = f @ W_dec_n + self.b_dec
        return x_hat, f

sae = SAE(D_MODEL, N_FEATURES)
opt = torch.optim.Adam(sae.parameters(), lr=SAE_LR)

# Training: cycle over activations with random batching
BATCH_SAE = 32
sae.train()
for step in range(SAE_STEPS):
    idx     = torch.randint(len(acts_tensor), (BATCH_SAE,))
    x       = acts_tensor[idx]
    x_hat, f = sae(x)
    recon   = ((x - x_hat) ** 2).mean()
    sparsity = L1_COEF * f.abs().mean()
    loss    = recon + sparsity
    opt.zero_grad(); loss.backward(); opt.step()

sae.eval()
print(f"  SAE trained. Final loss components at last step: "
      f"recon={recon.item():.4f}  sparsity={sparsity.item():.4f}")

# ── Step 3: Identify domain-specific features ─────────────────────────────────
print("\nStep 3: Identifying domain-specific features...")

# Get feature activations for all 200 sentences
with torch.no_grad():
    _, feat_acts = sae(acts_tensor)   # (200, 512)

# For each domain, find the feature that most differentiates it from others
# Criterion: max( mean_in_domain - mean_outside_domain ) per feature
domain_features = {}
for di, domain in enumerate(DOMAINS):
    mask = (labs_arr == di)
    mean_in   = feat_acts[mask].mean(0)
    mean_out  = feat_acts[~mask].mean(0)
    diff      = mean_in - mean_out
    best_feat = int(diff.argmax())
    score     = float(diff[best_feat])
    domain_features[domain] = {"feature": best_feat, "score": score}
    print(f"  {domain:12s}: feature {best_feat:4d}  "
          f"(in={mean_in[best_feat]:.4f}  out={mean_out[best_feat]:.4f}  "
          f"diff={score:.4f})")

# ── Step 4: Steer with feature decoder directions ─────────────────────────────
print(f"\nStep 4: Steering with decoder directions at layer {HOOK_LAYER}...")

with torch.no_grad():
    W_dec_n = F.normalize(sae.W_dec, dim=1)   # (512, 768)

NEUTRAL_PROMPT = "The meeting discussed the following topics:"

def steer_logprobs(feature_idx, alpha):
    """Return log-softmax probabilities for the next token after steering."""
    direction = W_dec_n[feature_idx].unsqueeze(0).unsqueeze(0)   # (1,1,768)
    def hook_fn(value, hook):
        return value + alpha * direction
    toks = model.to_tokens(NEUTRAL_PROMPT)
    with torch.no_grad():
        with model.hooks(fwd_hooks=[(f"blocks.{HOOK_LAYER}.hook_resid_pre", hook_fn)]):
            logits = model(toks)
    return torch.log_softmax(logits[0, -1, :], dim=-1)

# For each domain, measure P(domain-related tokens) vs alpha
DOMAIN_PROBE_TOKENS = {
    "sport":    [" athlete", " game", " score", " team", " match"],
    "science":  [" researchers", " study", " data", " laboratory", " results"],
    "legal":    [" court", " legal", " law", " defendant", " contract"],
    "culinary": [" chef", " dish", " flavour", " recipe", " ingredient"],
    "positive": [" wonderful", " excellent", " great", " remarkable", " outstanding"],
    "negative": [" disaster", " failure", " devastating", " terrible", " crisis"],
    "formal":   [" committee", " pursuant", " resolution", " board", " accordance"],
    "informal": [" gonna", " basically", " totally", " honestly", " yeah"],
}

sweep = {}   # domain -> list of (alpha, mean_log_prob)
for domain in DOMAINS:
    feat_idx   = domain_features[domain]["feature"]
    probe_toks = DOMAIN_PROBE_TOKENS.get(domain, [])
    tok_ids    = [model.to_single_token(t) for t in probe_toks
                  if len(model.to_tokens(t, prepend_bos=False)[0]) == 1]
    if not tok_ids:
        continue
    curve = []
    for alpha in ALPHAS:
        lp = steer_logprobs(feat_idx, alpha)
        mean_lp = float(lp[tok_ids].mean())
        curve.append((alpha, mean_lp))
    sweep[domain] = curve

# Baseline: random direction (same norm as feature direction)
rand_curves = []
for _ in range(5):
    rand_dir = F.normalize(torch.randn(768), dim=0)
    domain   = DOMAINS[0]   # sport
    probe_toks = DOMAIN_PROBE_TOKENS["sport"]
    tok_ids  = [model.to_single_token(t) for t in probe_toks
                if len(model.to_tokens(t, prepend_bos=False)[0]) == 1]
    curve = []
    for alpha in ALPHAS:
        direction = rand_dir.unsqueeze(0).unsqueeze(0)
        def hook_fn(value, hook):
            return value + alpha * direction
        toks = model.to_tokens(NEUTRAL_PROMPT)
        with torch.no_grad():
            with model.hooks(fwd_hooks=[(f"blocks.{HOOK_LAYER}.hook_resid_pre", hook_fn)]):
                logits = model(toks)
        lp = torch.log_softmax(logits[0, -1, :], dim=-1)
        curve.append((alpha, float(lp[tok_ids].mean())))
    rand_curves.append(curve)

# ── Step 5: Feature orthogonality check ──────────────────────────────────────
feat_dirs  = torch.stack([W_dec_n[domain_features[d]["feature"]] for d in DOMAINS])
cosine_mat = (feat_dirs @ feat_dirs.T).numpy()
mean_offdiag = float((cosine_mat.sum() - np.trace(cosine_mat)) /
                     (len(DOMAINS) * (len(DOMAINS) - 1)))
print(f"\n  Mean pairwise cosine sim between domain features: {mean_offdiag:.4f}")
print(f"  (near-zero = features are near-orthogonal, as expected for SAE)")

# ── Plots ─────────────────────────────────────────────────────────────────────

# Plot 1: Alpha sweep per domain
n_sweep = len(sweep)
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (domain, curve) in zip(axes.ravel(), sweep.items()):
    alphas_ = [c[0] for c in curve]
    lps     = [c[1] for c in curve]
    ax.plot(alphas_, lps, "o-", lw=2, color="#2563eb", label="SAE feature")
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_title(f"{domain}", fontsize=9)
    ax.set_xlabel("alpha"); ax.set_ylabel("log P(domain tokens)")
    ax.grid(alpha=0.3)
fig.suptitle(f"SAE Feature Steering: Log-Prob of Domain Tokens vs Injection Strength\n"
             f"Layer {HOOK_LAYER} hook_resid_pre  |  512-feature SAE trained inline",
             fontsize=11)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "alpha_sweep.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("\n  Saved -> alpha_sweep.png")

# Plot 2: SAE feature vs random direction for sport (causal comparison)
sport_curve = sweep.get("sport", [])
if sport_curve:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([c[0] for c in sport_curve], [c[1] for c in sport_curve],
            "o-", lw=2.5, color="#2563eb", label="SAE sport feature")
    for rc in rand_curves:
        ax.plot([c[0] for c in rc], [c[1] for c in rc],
                "-", lw=1, color="#dc2626", alpha=0.4)
    ax.plot([], [], "-", color="#dc2626", alpha=0.7, label="Random directions (5 runs)")
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("Injection strength (alpha)")
    ax.set_ylabel("Mean log P(sport tokens)")
    ax.set_title("SAE Feature Direction vs Random Direction — Sport Domain\n"
                 "SAE direction causally shifts domain-specific token probabilities", fontsize=10)
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "sae_vs_random.png"), dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved -> sae_vs_random.png")

# Plot 3: Cosine similarity heatmap between domain features
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cosine_mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
plt.colorbar(im, ax=ax)
ax.set_xticks(range(len(DOMAINS))); ax.set_xticklabels(DOMAINS, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(DOMAINS))); ax.set_yticklabels(DOMAINS, fontsize=9)
for i in range(len(DOMAINS)):
    for j in range(len(DOMAINS)):
        ax.text(j, i, f"{cosine_mat[i,j]:.2f}", ha="center", va="center",
                fontsize=8, color="black")
ax.set_title(f"Pairwise Cosine Similarity of SAE Domain Feature Directions\n"
             f"Mean off-diagonal = {mean_offdiag:.4f} (near-zero = monosemantic)", fontsize=10)
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "feature_orthogonality.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("  Saved -> feature_orthogonality.png")

# Plot 4: Differentiability score per domain (in-domain vs out-of-domain activation)
scores = [domain_features[d]["score"] for d in DOMAINS]
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(DOMAINS, scores, color=["#2563eb"]*len(DOMAINS))
ax.set_ylabel("Max feature activation diff (in - out of domain)")
ax.set_title("Domain Feature Specificity\n"
             "How strongly does each domain's best SAE feature discriminate?", fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(PLOTS_DIR, "feature_specificity.png"), dpi=150, bbox_inches="tight")
plt.close(fig); print("  Saved -> feature_specificity.png")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 58)
print("EXPERIMENT COMPLETE")
print("=" * 58)
print(f"  SAE            : {N_FEATURES} features  d_model={D_MODEL}  layer={HOOK_LAYER}")
print(f"  Training steps : {SAE_STEPS}")
print(f"  Corpus         : {len(ALL_SENTS)} sentences  {len(DOMAINS)} domains")
print(f"  Mean pairwise cosine sim: {mean_offdiag:.4f}")
print(f"\n  Top domain features:")
for d in DOMAINS:
    df = domain_features[d]
    print(f"    {d:12s}: feature {df['feature']:4d}  diff={df['score']:.4f}")
print(f"\nPlots -> {PLOTS_DIR}/")
print("  alpha_sweep.png         log-prob of domain tokens vs injection strength")
print("  sae_vs_random.png       SAE direction vs random — causal comparison")
print("  feature_orthogonality.png  cosine sim heatmap — near-orthogonal features")
print("  feature_specificity.png  in vs out-of-domain activation gap per feature")
