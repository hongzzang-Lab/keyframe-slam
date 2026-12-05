"""Descriptor matching: mutual nearest neighbours on cosine similarity.

SLAM-MER uses FAISS for the nearest-neighbour search. FAISS is used here when it
is installed; otherwise a plain matrix product does the same job (fine for a
few thousand candidates).
"""
from __future__ import annotations

import numpy as np

try:  # optional
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


def _l2n(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def mutual_nn(desc_q: np.ndarray, desc_db: np.ndarray, min_sim: float = 0.7):
    """Return (idx_q, idx_db) of mutual nearest neighbours with similarity >= min_sim."""
    if len(desc_q) == 0 or len(desc_db) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    q, d = _l2n(desc_q), _l2n(desc_db)
    if faiss is not None and len(d) > 5000:
        index = faiss.IndexFlatIP(d.shape[1])
        index.add(d)
        sim_q, nn_q = index.search(q, 1)
        sim_q, nn_q = sim_q[:, 0], nn_q[:, 0]
        index_q = faiss.IndexFlatIP(q.shape[1])
        index_q.add(q)
        _, nn_d = index_q.search(d[nn_q], 1)
        back = nn_d[:, 0]
    else:
        S = q @ d.T
        nn_q = S.argmax(1)
        sim_q = S[np.arange(len(q)), nn_q]
        back = S[:, nn_q].argmax(0)
    ok = (back == np.arange(len(q))) & (sim_q >= min_sim)
    return np.where(ok)[0], nn_q[ok]
