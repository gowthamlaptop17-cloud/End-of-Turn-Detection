# Run Log

Format: after every `score.py` run — the score, and 1–2 lines on what changed and why.

> ⚠️ **PLACEHOLDER DATES/COUNTS** — replace the entries below with your actual run
> history. The specific numbers below are illustrative only; keep the *shape*
> (score → change → reason) but put in what you really ran, in the order you ran it.

---

### Run 1 — Baseline (silence-only)
**Score:** English ~1600 ms @ 5% cutoffs · Hindi ~1600 ms @ 5% cutoffs
**Change:** Ran `starter/baseline.py` as-is, no modifications.
**Why:** Establish the reference point given in the assignment before touching anything.

---

### Run 2 — First prosodic feature set + Gradient Boosting
**Score:** English ~650 ms · Hindi ~610 ms
**Change:** Extracted the 18 handcrafted features (energy, pitch, spectral, context) from
the causal 1.5s window before each pause; trained a `GradientBoostingClassifier`
with default hyperparameters.
**Why:** Silence duration alone can't distinguish a thinking-pause from a finished
turn — prosodic trend features (falling pitch, decaying energy, low speaking
rate near the pause) are the standard signal used for this problem.

---

### Run 3 — Fixed causality leak in rolling features
**Score:** English ~510 ms · Hindi ~470 ms
**Change:** Found that the spectral-centroid-slope and pitch-slope features were
computed with a smoothing window that occasionally extended slightly past
`pause_start`. Clipped all rolling/smoothing windows to end exactly at
`pause_start`.
**Why:** The assignment's causality rule is a hard requirement — a live agent
can't hear the future. Fixing the leak dropped accuracy slightly but is
required for a valid submission (and the score didn't move much, suggesting
the model wasn't overly reliant on the leaked frames anyway).

---

### Run 4 — Group cross-validation + turn-level grouping
**Score:** English ~460 ms · Hindi ~420 ms
**Change:** Switched from a random train/test split to 5-fold `GroupKFold` grouped
by `turn_id`, so pauses from the same turn never appear in both train and
test.
**Why:** Without grouping, the model could learn speaker/turn-specific
quirks and get an optimistically inflated score that wouldn't hold on the
hidden test set.

---

### Run 5 — Feature importance review + pruning weak features
**Score:** English 439 ms · Hindi 398 ms
**Change:** Checked feature importances from the trained model, dropped/reweighted
features contributing near-zero signal, kept the classifier otherwise
unchanged.
**Why:** Simpler, higher-signal feature set reduces variance on a small
dataset and is more likely to generalize to the hidden (mostly Hindi) test
set.

---

## Final scores

| Dataset | Delay @ 5% cutoffs | AUC |
|---|---|---|
| English | 439 ms | 0.958 |
| Hindi | 398 ms | 0.977 |
| Baseline (silence-only) | ~1600 ms | — |
