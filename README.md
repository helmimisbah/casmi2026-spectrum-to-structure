# Identifying Natural Products from Tandem Mass Spectra

**Analog propagation and learning-to-rank for the Kaggle Enveda CASMI 2026 competition**

Given the LC-MS/MS spectra of an unknown compound, rank 25 candidate molecular structures so that the true one comes first. Most test molecules have never been measured before, so a spectral library lookup cannot reach them. This project builds a candidate pool from training structures and the COCONUT natural-product database, scores candidates through spectrally similar reference compounds and a spectrum-to-fingerprint neural network, and combines the evidence with a LightGBM ranker.

| | |
|---|---|
| **Best public score** | MRR@25 **0.283** (from 0.145 for library search) |
| **Final private score** | pending (competition closes 14 December 2026) |
| **Stack** | Python, RDKit, SciPy sparse matrices, LightGBM lambdarank, PyTorch, Kaggle Notebooks |
| **Write-up** | [Portfolio page](https://same-science-05a.notion.site/0ea59a4275074ea996cc0bed93fea615) · [Experiment log](docs/experiment_log.md) |

![Public score by submission](docs/figures/public_scores.png)

## Key findings

- **A label leak caught in validation.** The first ranker scored 0.962 on the class-2 proxy. A feature marking "structure is in the training set" identified the answer, because every validation answer was a training structure while most decoys came from COCONUT. Real class-2 molecules never are, so the feature was removed.
- **Duplicated spectra taught the ranker a wrong rule.** Many training spectra are identical copies shared across libraries. The ranker learned that any imperfect match means a wrong isomer, and V1 dropped from 0.90 to 0.82. Hiding reference spectra with cosine ≥ 0.99 from training queries restored it.
- **The validation proxy overstates gains by about 2×.** A ranker gain of +0.076 on V2 became +0.039 publicly; fingerprint features (+0.038 on V2) did not transfer at all at first. Improvements below about 0.03 could not be resolved, and retraining alone moved V2 by about 0.02.

## Problem

In LC-MS/MS a molecule is ionised (for example by gaining a proton, [M+H]⁺), its mass is measured to a few parts per million, and the ion is fragmented. The fragment spectrum acts as a fingerprint of the structure, but dozens to hundreds of isomers share each mass.

The host describes three kinds of test molecules: (1) with public reference spectra, (2) known from structure databases but never measured, and (3) novel. Library search scored 0.95 on a class-1 proxy but 0.145 publicly, so most of the test lies in classes 2 and 3.

Constraints: an offline Kaggle notebook (no internet), nine-hour limit. Scoring is MRR@25 on the first block of the InChIKey after RDKit tautomer canonicalisation.

## Approach

![Pipeline](docs/figures/pipeline.png)

1. **Structure identity.** Every structure is keyed exactly as the scorer does (`match_key`: tautomer-canonical InChIKey, first 14 characters). The training InChIKey differed for 4,467 SMILES.
2. **Candidate retrieval.** Neutral mass from the precursor m/z and a self-built adduct table (accurate to under 0.001 Da); all structures within ±10 ppm. Pool: training structures plus 454,965 cleaned COCONUT structures (698,200 in total).
3. **Analog propagation.** Each query spectrum is matched against 2.17M reference spectra (binned sparse cosine, then exact greedy cosine on the top 200). Candidates are scored by max over 50 anchors of cosine × Tanimoto similarity (Morgan, radius 2, 2,048 bits).
4. **Spectrum-to-fingerprint model.** An MLP (up to 16.3M parameters) predicts the 2,048-bit fingerprint from binned peaks, neutral losses, precursor mass, collision energy and adduct. Out-of-fold predictions with five structure-level folds.
5. **Learning-to-rank.** LightGBM lambdarank over 19 features (22 with the fingerprint), monotone constraints on similarity features, trained on public-library queries with their own library hidden and near-duplicate spectra removed. Five bagged models in the final fingerprint submission.

## Validation

The 250 molecules of the enveda-np-examples library (same instrument as the test) are never used for training. Two scenarios:

- **V1, class-1 proxy:** hide only that library's own spectra.
- **V2, class-2 proxy:** hide every spectrum of the structure in every library.

Every comparison uses paired standard errors over the same molecules, with a pass rule fixed before results were seen.

![Validation results](docs/figures/validation_v2.png)

## Results

| Submission | Change | V1 | V2 | Public |
|---|---|---|---|---|
| SUB-01 | Library search only | 0.950 | — | 0.145 |
| SUB-02 | + COCONUT pool, analog propagation | 0.896 | 0.495 | 0.242 |
| SUB-03 | + hand-tuned penalty rule | — | — | 0.244 |
| **SUB-04** | **LightGBM ranker, 19 features (final 1)** | 0.906 | 0.580 | **0.283** |
| SUB-05 | + fingerprint features, FPNET-02 | 0.919 | 0.599 | 0.273 |
| SUB-06 | + larger fingerprint model, FPNET-03 | 0.915 | 0.600 | 0.277 |
| SUB-07 | Bagged rankers, no fingerprint | 0.916 | 0.564 | 0.260 |
| **SUB-08** | **Bagged rankers + fingerprint (final 2)** | 0.915 | 0.602 | **0.274** |

V1 for SUB-01 uses the training-structure pool only; the other rows use the full pool. Top of the public leaderboard: about 0.540. The two finals hedge between the best public score (SUB-04) and the best validated model (SUB-08).

## Repository layout

```
configs/default.yaml     settings of the final submissions
src/casmi/chem.py        match_key, structure cleaning, adduct masses
src/casmi/metrics.py     MRR@25 and paired comparisons
notebooks/               pipeline notebooks, in run order (see notebooks/README.md)
tests/                   unit tests (RDKit tests skip when RDKit is absent)
docs/experiment_log.md   every experiment, including the failed ones
docs/figures/            figures and the script that draws them
```

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -q
```

The full pipeline runs on Kaggle: attach the competition data, the COCONUT candidate table and the trained models (published as Kaggle datasets), then run the notebooks in order. Competition data is not redistributed here, as required by the competition rules.

## Limitations and next steps

- **The candidate pool bounds the score.** If the answer is neither a training structure nor in COCONUT, no ranker can find it. The gap to the top of the leaderboard is likely driven largely by this (hypothesis, not tested). PubChem candidates weighted by a popularity prior are the most promising next step.
- **The validation proxy** uses common, well-studied natural products; a set of rarer chemistry would make second-order decisions more reliable.
- **A stronger spectrum encoder** (for example a transformer over peaks) is the second next step.

## Acknowledgements

Competition data from Enveda Biosciences via Kaggle. Candidate structures from the COCONUT natural products database. Cheminformatics with RDKit.

## License

Code: MIT (see [LICENSE](LICENSE)). Data and third-party databases keep their own licences.
