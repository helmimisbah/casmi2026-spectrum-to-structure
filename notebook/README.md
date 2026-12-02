# Notebooks

Run in this order on Kaggle. Each notebook's outputs are frozen as a Kaggle dataset and attached as input to the next.

| Notebook | Purpose | Hardware | Main outputs |
|---|---|---|---|
| `01_eda.ipynb` | Schema checks, label quality, adduct table, scorer-compatible keys for all training structures | CPU | `train_structure_keys.parquet` |
| `02_candidates_coconut.ipynb` | Clean COCONUT into a mass-indexed candidate table | CPU | `coconut_candidates.parquet` |
| `03_fingerprint_data.ipynb` | Tokenise spectra and fingerprints, assign structure folds | CPU | `fp_tokens.npz`, `fp_bits.npy`, `fp_structures.parquet` |
| `04_train_fpnet.ipynb` | Train FPNET-03 fold models and the full model | GPU (T4) | `fpnet3_k5_not{0..4}.pt`, `fpnet3_full.pt` |
| `05_train_ranker.ipynb` | Build training queries and features, train and bag LightGBM rankers, validate on V1/V2 | CPU | `ranker_c_priors.txt`, `ranker_bag_{nofp,fp3}_{0..4}.txt` |
| `06_submission.ipynb` | Offline inference: candidates, analog search, fingerprint features, ranking, `submission.csv` | CPU | `submission.csv` |
