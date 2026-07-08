"""Checkpoint loading helpers for figure scripts.

The v2 training pipeline saves a single `last_joint.pt` (or `best_joint.pt`)
containing every tensor needed for visualization. This module wraps the
key extractions so each figure script can stay focused on plotting.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class FigureBundle:
    """Everything a figure script may need, unified across datasets."""
    name: str
    args: Dict
    vocab: List[str]
    label_names: List[str]
    used_label_dim: int
    no_distortion_label_id: int

    alpha: np.ndarray                  # [T, K, E]
    beta_event: np.ndarray             # [T, K, V] -- alpha-only beta
    beta_final: np.ndarray             # [T, K, V] -- alpha + theta-weighted residual beta
    final_topic: np.ndarray            # [T, K, E] -- alpha + residual
    final_residual: np.ndarray         # [T, K, E]

    stance: np.ndarray                 # [T, K, R]
    stance_jump_prior: np.ndarray      # [T, K]
    stance_jump_posterior: np.ndarray  # [T, K]

    cog_channel: np.ndarray            # [C, R], unit-normalized
    cognition_basis: Optional[np.ndarray]   # [E, R], unit-normalized columns, or None

    label_dist: Optional[np.ndarray]   # [T, K, C] or None
    label_driver: Optional[np.ndarray] # [T, K] or None
    expr_driver: Optional[np.ndarray]  # [T, K] or None
    obs_count: Optional[np.ndarray]    # [T, K] or None
    beta_data: Optional[np.ndarray]    # [T, K, V] or None

    hard_label_ids: np.ndarray         # [N]

    @property
    def T(self) -> int:
        return int(self.alpha.shape[0])

    @property
    def K(self) -> int:
        return int(self.alpha.shape[1])

    @property
    def E(self) -> int:
        return int(self.alpha.shape[2])

    @property
    def C(self) -> int:
        return int(self.used_label_dim)

    @property
    def R(self) -> int:
        return int(self.cog_channel.shape[1])


def _np(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _normalize_columns(B: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(B, axis=0, keepdims=True)
    return B / np.clip(n, eps, None)


def load_bundle(ckpt_path: str, name: Optional[str] = None) -> FigureBundle:
    """Load a v2 checkpoint into a FigureBundle.

    The checkpoint must contain the keys written by `train_ndftm.py::main`."""
    payload = torch.load(ckpt_path, map_location="cpu")
    args = dict(payload.get("args", {}))
    if name is None:
        name = os.path.basename(os.path.dirname(ckpt_path)) or os.path.basename(ckpt_path)

    alpha = _np(payload["alpha"]).astype(np.float32)
    beta_event = _np(payload["beta_event"]).astype(np.float32)
    beta_final = _np(payload.get("beta_final", payload["beta"])).astype(np.float32)
    final_topic = _np(payload["final_topic"]).astype(np.float32)
    final_residual = _np(payload["final_residual"]).astype(np.float32)

    stance = _np(payload["stance"]).astype(np.float32)
    stance_jump_prior = _np(payload["stance_jump_prior"]).astype(np.float32)
    stance_jump_posterior = _np(payload["stance_jump_posterior"]).astype(np.float32)

    cog_channel = _np(payload["cog_channel"]).astype(np.float32)
    sd = payload.get("state_dict", {})
    if "cognition_basis_raw" in sd:
        basis_raw = _np(sd["cognition_basis_raw"]).astype(np.float32)
    else:
        basis_raw = None
    cognition_basis = _normalize_columns(basis_raw) if basis_raw is not None else None

    label_dist = _np(payload.get("label_dist"))
    label_driver = _np(payload.get("label_driver"))
    expr_driver = _np(payload.get("expr_driver"))
    obs_count = _np(payload.get("obs_count"))
    beta_data = _np(payload.get("beta_data"))
    hard_label_ids = _np(payload.get("hard_label_ids"))

    vocab = list(payload.get("vocab", []))
    label_names = list(payload.get("label_names", []))
    used_label_dim = int(payload.get("used_label_dim", len(label_names)))
    no_distortion_label_id = int(args.get("no_distortion_label_id", 0))

    return FigureBundle(
        name=str(name),
        args=args,
        vocab=vocab,
        label_names=label_names,
        used_label_dim=used_label_dim,
        no_distortion_label_id=no_distortion_label_id,
        alpha=alpha.astype(np.float32),
        beta_event=beta_event.astype(np.float32),
        beta_final=beta_final.astype(np.float32),
        final_topic=final_topic.astype(np.float32),
        final_residual=final_residual.astype(np.float32),
        stance=stance.astype(np.float32),
        stance_jump_prior=stance_jump_prior.astype(np.float32),
        stance_jump_posterior=stance_jump_posterior.astype(np.float32),
        cog_channel=cog_channel.astype(np.float32),
        cognition_basis=cognition_basis.astype(np.float32) if cognition_basis is not None else None,
        label_dist=label_dist.astype(np.float32) if label_dist is not None else None,
        label_driver=label_driver.astype(np.float32) if label_driver is not None else None,
        expr_driver=expr_driver.astype(np.float32) if expr_driver is not None else None,
        obs_count=obs_count.astype(np.float32) if obs_count is not None else None,
        beta_data=beta_data.astype(np.float32) if beta_data is not None else None,
        hard_label_ids=hard_label_ids.astype(np.int64) if hard_label_ids is not None else np.zeros(0, dtype=np.int64),
    )


def topk_words(beta_row: np.ndarray, vocab: Sequence[str], k: int) -> List[str]:
    idx = np.argsort(-beta_row)[:k]
    return [vocab[i] if i < len(vocab) else f"<{i}>" for i in idx]


def topk_indices(beta_row: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-beta_row)[:k]


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    return 0.5 * ((p * (np.log(p) - np.log(m))).sum(-1) + (q * (np.log(q) - np.log(m))).sum(-1))


def jaccard_topk(a_idx: np.ndarray, b_idx: np.ndarray) -> float:
    sa = set(a_idx.tolist())
    sb = set(b_idx.tolist())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def cognition_strength_per_topic(stance: np.ndarray, cog_channel: np.ndarray) -> np.ndarray:
    """Compute |<stance_{t,k,:}, u_c>| averaged over t, returning [K, C]."""
    # stance: [T, K, R]; cog_channel: [C, R]
    # inner product per (t, k, c): einsum
    inner = np.einsum("tkr,cr->tkc", stance, cog_channel)  # [T, K, C]
    strength = np.mean(np.abs(inner), axis=0)  # [K, C]
    return strength
