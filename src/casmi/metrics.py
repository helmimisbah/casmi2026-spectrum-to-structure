"""Ranking metrics: MRR@k and paired comparison of two methods."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def reciprocal_rank(ranked_keys: Sequence[str], true_key: str, k: int = 25) -> float:
    """1/rank of the first occurrence of the true key in the first k entries, else 0.

    Keys are compared as given; convert SMILES with ``chem.match_key`` first.
    Submissions in this project are deduplicated by key before scoring.
    """
    for rank, key in enumerate(list(ranked_keys)[:k], start=1):
        if key == true_key:
            return 1.0 / rank
    return 0.0


def mrr_at_k(rankings: Sequence[Sequence[str]], truths: Sequence[str], k: int = 25) -> float:
    """Mean reciprocal rank over molecules."""
    if len(rankings) != len(truths):
        raise ValueError("rankings and truths must have the same length")
    if not truths:
        raise ValueError("no molecules to score")
    return float(np.mean([reciprocal_rank(r, t, k) for r, t in zip(rankings, truths)]))


def mean_and_se(values: Sequence[float]) -> tuple[float, float]:
    """Mean and its standard error (sample standard deviation / sqrt(n))."""
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        raise ValueError("need at least two values")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))


def paired_gain(rr_new: Sequence[float], rr_base: Sequence[float]) -> dict:
    """Paired comparison of per-molecule reciprocal ranks of two methods.

    Returns the mean gain, its standard error, the gain in SE units, and how
    many molecules got better or worse. Both inputs must be aligned by molecule.
    """
    a = np.asarray(rr_new, dtype=float)
    b = np.asarray(rr_base, dtype=float)
    if a.shape != b.shape:
        raise ValueError("inputs must be aligned by molecule")
    gain, se = mean_and_se(a - b)
    return {
        "gain": gain,
        "se": se,
        "z": gain / se if se > 0 else float("inf") if gain else 0.0,
        "better": int((a > b).sum()),
        "worse": int((a < b).sum()),
    }
