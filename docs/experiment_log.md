# Experiment log

Condensed record of every experiment, 11 November to 1 December 2026. Only results that were actually run are recorded. Unless stated otherwise, scores are MRR@25 on the 250 enveda-np-examples molecules:

- **V1** hides the np-examples library's own spectra (class-1 proxy: other instruments' spectra remain).
- **V2** hides every spectrum of the query structure in every library (class-2 proxy).
- "Gain" is a paired difference over the same molecules; SE is its standard error.

Each experiment had a pass criterion fixed before its results were seen.

---

## Stage 1 — Data understanding

### EDA-01A — Schema and format (N1)
- Train: 2,539,608 spectra, 18 columns, 275,810 InChIKey first blocks. **No `molecule_id` or `spectrum_id` columns**, although the documentation implies them.
- Visible test: 1,213 spectra, 400 molecules, 1–9 spectra per molecule, all timsTOF, all from the enveda-180 library.
- RDKit is not preinstalled in the Kaggle image; offline notebooks install a pinned wheel (2026.03.3, the scorer's version).

### EDA-01B — Label quality and adduct masses
- A self-built adduct table (proton and electron masses) fits the data: median residual within about 0.001 Da for all ten test adducts.
- The host's ppm column appears to ignore the electron mass and is wrong for formate adducts in one library; our own residual is used instead.
- Enveda libraries are accurate to about ±5 ppm; GNPS and RIKEN contain clusters of adduct mislabels (for example +21.98 Da, Na versus H).

### EDA-01C — Validation set choice
- np-examples matches the test shape (mass range, spectra per molecule, instrument). All 250 structures also occur in at least two other libraries, which mirrors class 1 but with denser coverage than a typical test molecule.

### EDA-01D — Scorer-compatible structure key
- `match_key` = RDKit tautomer canonicalisation, then the first 14 characters of the InChIKey. Reproduces the official glucose example `WQZGKKKJIJFFOK`.
- 4,467 training SMILES have `match_key` different from the train InChIKey block; 275,810 blocks collapse to 274,195 keys. All labels and splits use `match_key`.

## Stage 2 — Baseline

### BASE-01 — Library search on the class-1 proxy (N3)
- Candidates: training structures within ±10 ppm (median 13 per molecule). Greedy cosine, 0.02 Da tolerance, same ion mode.

| Variant | MRR@25 | SE |
|---|---|---|
| Mass order only | 0.405 | 0.023 |
| Library search, all libraries | 0.950 | 0.011 |
| Library search, one library only | 0.78–0.90 | — |

- Restricting to the same adduct does not help. Single-library drops are explained by coverage, not ranking quality.

### SUB-01 — Library search only
- **Public 0.145** (top of leaderboard 0.540). Library search covers only a small part of the test; work moves to class 2 (structures without reference spectra).

## Stage 3 — Class 2 and the learned ranker

### CAND-01 — COCONUT candidate table (N2)
- COCONUT Lite (738,793 rows) cleaned: largest fragment, neutralised, still-charged removed, stereo removed, mass 120–1,250 Da, `match_key` computed (120.6 min on 4 processes). **454,965 candidates.**
- Covers 249 of 250 np-examples structures but only 51 of 182,941 enveda-180 structures (different chemical space, as the host states).

### CLS2-01 — Analog propagation, train-structure pool
- Score = max over 50 anchor structures of cosine × Tanimoto (Morgan r=2, 2,048 bits). Binned 0.1 Da sparse prefilter, exact cosine on the top 200.
- **Discarded first run:** cosines above 1 (max 4.27). The sparse index shared a buffer with the weights and `sum_duplicates()` rewrote it in place. Fixed with copies and integrity asserts.
- V2: 0.405 (mass only) → **0.597**, gain +0.192 (SE 0.027).

### CLS2-02 — Union pool (train + COCONUT, 698,233 structures)
- V2: 0.192 (mass only) → **0.495**, gain +0.303 (SE 0.027). V1: 0.896.
- Cosine versus matched-fraction similarity: correlation 0.985, differences within 1 SE.

### SUB-02 and SUB-03
- SUB-02, analog propagation on the union pool: **public 0.242**.
- SUB-03, adds a ×0.5 penalty for enveda-180-only candidates and removes 41 isotope-labelled COCONUT entries: **public 0.244**, no measurable effect. No more hand-tuned rules after this.
- Rough decomposition: the V2 proxy overstates real class-2 performance by about 1.5–2.5×.

### CLS2-03 — LightGBM lambdarank, first run (N5)
- 3,000 training structures from public libraries, each with its own library's spectra hidden (leave-one-library-out); np-examples never used for training.
- **Invalid:** V2 0.962. The feature "structure is in the training set" leaked the label: every answer was a training structure while most decoys came from COCONUT. Real class-2 molecules are never training structures. Feature removed, model discarded.
- Bug fixed before results: hidden-row positions were applied across ion modes.

### CLS2-03b — Without the leak, monotone constraints
- V2 +0.136, but **V1 −0.082** (fails). Diagnosis: training class-1 cases had median direct match cosine 1.000 (identical copies across libraries) versus 0.933 for real cross-instrument matches in V1. The ranker learned that any imperfect match means a wrong isomer.

### CLS2-03c — Near-duplicate reference spectra hidden from training queries
- Hide reference spectra with cosine ≥ 0.99 to the query (4,653 spectra in 1,273 training molecules). Training and V1 distributions now match (median 0.939 vs 0.933).

| Scenario | Baseline (analog) | Ranker C | Gain | SE |
|---|---|---|---|---|
| V1 | 0.900 | 0.906 | +0.006 | 0.009 |
| V2 | 0.504 | **0.580** | +0.076 | 0.012 |

- **Passes.** Most of the V2 gain does not depend on prior features (no-prior model +0.057).

### SUB-04 — Ranker C
- Pre-registered expectation 0.25–0.28. **Public 0.283.** Best public score of the project; final submission 1.

### CLS2-03d — Three times more training data
- 10,000 training structures: V2 0.561 versus 0.563 with the smaller set. The ranker is limited by its features, not by data.
- A different training sample moves V2 by about **0.02**; smaller differences between variants are treated as noise from here on.

## Stage 4 — Spectrum-to-fingerprint model

### Design
- MLP input (1,814 dims): peaks in 1 Da bins (0–1,299), neutral losses in 1 Da bins (0–499), precursor m/z, collision energy with missing flag, ion mode, adduct one-hot. Target: 2,048 Morgan bits, BCE loss.
- Structure-level folds `md5(match_key) % k`; np-examples structures never trained on. Training queries of the ranker get out-of-fold predictions.

### FP-DATA (N6) and FPNET-01 (N7, T4 GPU, 5.8 min)
- 268,091 structures, 2.17M spectra tokenised.
- Held-out structure retrieval: **0.534** versus 0.23 for random order (2 folds).

### CLS2-04 — Fingerprint features in the ranker (2 folds)
- V2 +0.022 (2.15 SE), V1 −0.005. Passes only just. The ranker barely uses the features, likely because training-query features (half-data models) are weaker than inference features (full model).

### FPNET-02 and CLS2-04b — Five folds
- Fold models now train on 80% of structures; inner-validation loss close to the full model.
- Ranker with fingerprint features: V2 **0.599**, gain +0.038 (3.5 SE); V1 +0.001. Passes clearly.
- The ranker (0.599) beats naive rank averaging of analog and fingerprint scores (0.538) and captures most of the best-of-two oracle (0.636).

### SUB-05
- Expectation 0.29–0.31. **Public 0.273.** Within noise of SUB-04, but the validated gain did not transfer.

### DIAG-01 — Where the fingerprint helps
- V2 gain is largest for molecules with weak analogs (tan_max ≤ 0.4: +0.067, 24 better versus 8 worse), the regime most like the hidden test.
- The gain depends on fingerprint accuracy: +0.05 to +0.06 when the fingerprint ranks the truth in its top 3, slightly negative otherwise.

### FPNET-03 — Wider and deeper MLP (16.3M parameters, 32 min)
- Gate on fold 0 (same seed, same 3,000 held-out structures): retrieval 0.698 → **0.754**, gain +0.056 (SE 0.004). Passes.
- Reproducibility: a rerun in a separate notebook reproduced stopping epochs and losses exactly.

### CLS2-04c and SUB-06
- Ranker with FPNET-03 features beats the FPNET-02 ranker on V2 by +0.022 (2.6 SE); V2 0.600, V1 0.915.
- **SUB-06 public 0.277.**

### BAG-01 — Five bagged rankers per feature set
- Mean of within-molecule z-scores. Bags equal single models on validation (within ±0.003) but remove the luck of a single training draw.
- Fingerprint bag versus no-fingerprint bag: V2 **+0.039 (3.2 SE)**, V1 −0.001.

### SUB-07 and SUB-08
- SUB-07, no-fingerprint bag: **public 0.260**. SUB-08, fingerprint bag: **public 0.274**.
- First time public and validation agree on the fingerprint branch (+0.014 public, +0.039 V2).
- **Final selection** (rule fixed before submitting): final 1 = SUB-04 (best public), final 2 = SUB-08 (best validated).

## Stage 5 — External libraries (stopped)

### EXT-01 — Public MS/MS libraries as extra references (N8)
- Two public libraries harmonised (281,161 spectra after filters: ten test adducts, ≥3 peaks, |ppm| ≤ 20).
- 140,624 structures new to the training set, but only **972 (0.7%)** are in the COCONUT pool; one library is mostly screening compounds, the other largely duplicates training data.
- Expected gain too small for the integration cost; stopped.

---

## Lessons

1. Verify files, not documentation: missing ID columns and a key mismatch for 4,467 SMILES were found only by checking the data.
2. A validation score that looks too good is a bug until proven otherwise (V2 0.962 was a label leak).
3. Training data must look like inference data: duplicated spectra across libraries taught the ranker a wrong rule.
4. Measure run-to-run variance before claiming gains (about 0.02 here).
5. The np-examples proxy overstated real gains by about 2× and could not resolve improvements below about 0.03.
6. One notebook per model version, outputs frozen as datasets: a new notebook version once overwrote model files.
