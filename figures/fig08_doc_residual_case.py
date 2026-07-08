"""Fig 8 -- Document-level residual case study.

Picks one cognitively active topic and shows several representative cognitions
(normal + the top-spread distortion classes). For each cognition we reconstruct
the document-level beta_d analytically from the checkpoint, assuming a
hypothetical document whose u_d is a one-hot on that cognition channel:

   r_{t,k} = B (s_{t,k} \\odot u_c)
   logit_{t,k,v} = logit_scale * (alpha_{t,k} + r_{t,k}) . rho_v
   beta_{t,k}    = softmax_v(logit_{t,k,v})

This makes the residual head's effect directly visible: holding alpha_{t,k} and
s_{t,k} fixed, the only thing that varies across columns is u_c.

Inputs:  --ckpt ckpt.pt  --out fig08.pdf
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import jaccard_topk, js_divergence, load_bundle, topk_indices  # noqa: E402
from figselect import norm01_by_quantile  # noqa: E402
from figstyle import (  # noqa: E402
    DBL_WIDTH,
    PALETTE,
    apply,
    enable_cjk,
    save,
)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def load_rho_and_scale(ckpt_path: str) -> Tuple[np.ndarray, float, float]:
    """Return (rho, residual_scale, logit_scale)."""
    payload = torch.load(ckpt_path, map_location="cpu")
    sd = payload.get("state_dict", {})
    if "rho" not in sd:
        raise RuntimeError("state_dict.rho missing in checkpoint; cannot reconstruct beta.")
    rho = sd["rho"].detach().cpu().numpy().astype(np.float32)
    args = dict(payload.get("args", {}))
    residual_scale = float(args.get("residual_scale", 1.0))
    logit_scale_max = float(args.get("logit_scale_max", 10.0))
    # Recover logit_scale = logit_scale_max * sigmoid(logit_scale_raw).
    if "logit_scale_raw" in sd:
        raw = float(sd["logit_scale_raw"].detach().cpu().item())
        logit_scale = logit_scale_max / (1.0 + np.exp(-raw))
    else:
        logit_scale = float(args.get("logit_scale_init", 1.0))
    return rho, residual_scale, float(logit_scale)


def beta_for_cognition(
    bundle, rho: np.ndarray, residual_scale: float, logit_scale: float,
    t: int, k: int, label_id: int,
) -> np.ndarray:
    alpha_k = bundle.alpha[t, k]                         # [E]
    stance_k = bundle.stance[t, k]                       # [R]
    u_c = bundle.cog_channel[label_id]                   # [R]
    interaction = stance_k * u_c                         # [R]
    if bundle.cognition_basis is None:
        residual = np.zeros_like(alpha_k)
    else:
        residual = bundle.cognition_basis @ interaction  # [E]
    residual = residual * float(residual_scale)
    h = alpha_k + residual                               # [E]
    logits = logit_scale * (h @ rho.T)                   # [V]
    beta_full = softmax(logits, axis=-1)
    return beta_full


def _topword_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - jaccard_topk(np.asarray(a, dtype=int), np.asarray(b, dtype=int))


def _mean_pairwise_topword_distance(top_lists: List[np.ndarray]) -> float:
    if len(top_lists) < 2:
        return 0.0
    vals = []
    for i in range(len(top_lists)):
        for j in range(i + 1, len(top_lists)):
            vals.append(_topword_distance(top_lists[i], top_lists[j]))
    return float(np.mean(vals)) if vals else 0.0


def _unique_topword_share(top_lists: List[np.ndarray]) -> float:
    if not top_lists:
        return 0.0
    shares = []
    sets = [set(np.asarray(x, dtype=int).tolist()) for x in top_lists]
    for i, s in enumerate(sets):
        others = set().union(*(sets[:i] + sets[i + 1:])) if len(sets) > 1 else set()
        shares.append(len(s - others) / max(1, len(s)))
    return float(np.mean(shares))


def choose_topic_and_classes(
    bundle,
    rho: np.ndarray,
    residual_scale: float,
    logit_scale: float,
    t: int,
    top_n: int,
    n_classes: int = 3,
):
    """Pick a topic/classes whose residual word distributions overlap least."""
    inner = np.einsum("tkr,cr->tkc", bundle.stance, bundle.cog_channel)  # [T, K, C]
    strength = np.mean(np.abs(inner), axis=0)                            # [K, C]
    K, C = strength.shape
    normal_id = int(bundle.no_distortion_label_id)
    if not (0 <= normal_id < C):
        normal_id = 0
    non_normal = [c for c in range(C) if c != normal_id]
    if not non_normal:
        raise RuntimeError("Only one cognition class found; nothing to contrast.")

    n_pick = min(int(n_classes), len(non_normal))
    strength_scale = float(np.quantile(strength[:, non_normal][strength[:, non_normal] > 0], 0.95)) \
        if np.any(strength[:, non_normal] > 0) else 1.0
    strength_scale = max(strength_scale, 1e-8)
    best = None
    for k in range(K):
        normal_beta = beta_for_cognition(bundle, rho, residual_scale, logit_scale, t, k, normal_id)
        normal_top = topk_indices(normal_beta, top_n)
        class_rows: List[Dict] = []
        for c in non_normal:
            b = beta_for_cognition(bundle, rho, residual_scale, logit_scale, t, k, c)
            top = topk_indices(b, top_n)
            js = float(js_divergence(b[None, :], normal_beta[None, :])[0])
            top_vals = b[top]
            top_peak = float(top_vals[0]) if top_vals.size else 0.0
            top_mass = float(top_vals.sum()) if top_vals.size else 0.0
            if top_vals.size > 1 and top_mass > 1e-12:
                p = top_vals / top_mass
                entropy = float(-(p * np.log(np.clip(p, 1e-12, None))).sum() / np.log(top_vals.size))
                shape = np.clip(1.0 - abs(entropy - 0.72) / 0.72, 0.0, 1.0)
            else:
                shape = 0.0
            class_rows.append({
                "c": int(c),
                "beta": b,
                "top": top,
                "dist_normal": _topword_distance(top, normal_top),
                "js": js,
                "strength": min(1.0, float(strength[k, c]) / strength_scale),
                "mass": min(1.0, top_mass / max(0.05, 0.004 * top_n)),
                "peak": min(1.0, top_peak / 0.02),
                "shape": np.clip(shape, 0.0, 1.0),
            })

        js_norm = norm01_by_quantile(np.asarray([r["js"] for r in class_rows], dtype=np.float64))
        for r, jsn in zip(class_rows, js_norm):
            r["js_norm"] = float(jsn)

        chosen: List[Dict] = []
        remaining = list(class_rows)
        while remaining and len(chosen) < n_pick:
            cand_best = None
            for ri, r in enumerate(remaining):
                if chosen:
                    dist_selected = float(np.mean([_topword_distance(r["top"], q["top"]) for q in chosen]))
                else:
                    dist_selected = float(r["dist_normal"])
                value = (
                    0.26 * float(r["strength"])
                    + 0.19 * float(r["js_norm"])
                    + 0.16 * float(r["dist_normal"])
                    + 0.17 * dist_selected
                    + 0.12 * float(r["mass"])
                    + 0.05 * float(r["peak"])
                    + 0.05 * float(r["shape"])
                )
                cand = (value, float(r["dist_normal"]), float(r["strength"]), -int(r["c"]), -ri, ri)
                if cand_best is None or cand > cand_best:
                    cand_best = cand
            chosen_row = remaining.pop(int(cand_best[-1]))
            chosen.append(chosen_row)

        chosen_tops = [r["top"] for r in chosen]
        pair_div = _mean_pairwise_topword_distance(chosen_tops)
        unique_share = _unique_topword_share(chosen_tops)
        normal_div = float(np.mean([r["dist_normal"] for r in chosen])) if chosen else 0.0
        act = float(np.mean([r["strength"] for r in chosen])) if chosen else 0.0
        mass = float(np.mean([r["mass"] for r in chosen])) if chosen else 0.0
        min_peak = float(np.min([r["peak"] for r in chosen])) if chosen else 0.0
        shape = float(np.mean([r["shape"] for r in chosen])) if chosen else 0.0
        topic_score = (
            0.38 * pair_div
            + 0.18 * unique_share
            + 0.13 * normal_div
            + 0.10 * act
            + 0.09 * mass
            + 0.05 * min_peak
            + 0.07 * shape
        )
        cand = (topic_score, pair_div, unique_share, act, -k, k, chosen)
        if best is None or cand > best:
            best = cand

    if best is None:
        raise RuntimeError("Could not find a document-residual case.")
    k = int(best[-2])
    chosen = best[-1]
    return k, [normal_id] + [int(r["c"]) for r in chosen]


def compact_pattern_word_order(
    betas: List[np.ndarray],
    vocab: List[str],
    top_n: int,
    words_per_class: int = 2,
    max_words: int = 16,
) -> List[Tuple[int, str, int]]:
    """Pick a compact set of class-specific words for pattern comparison."""
    top_lists = [topk_indices(b, top_n) for b in betas]
    choices: List[Dict[str, float]] = []
    seen = set()

    for owner, top in enumerate(top_lists):
        ranked = []
        for rank, word_id in enumerate(top):
            word_id = int(word_id)
            vals = np.asarray([b[word_id] for b in betas], dtype=np.float64)
            own = float(vals[owner])
            other = float(np.max(np.delete(vals, owner))) if len(vals) > 1 else 0.0
            lift = np.log((own + 1e-12) / (other + 1e-12))
            rank_score = 1.0 - rank / max(1, top_n - 1)
            mass_score = min(1.0, own / 0.02)
            score = 0.48 * rank_score + 0.32 * np.clip(lift / 2.0, -1.0, 1.0) + 0.20 * mass_score
            ranked.append((float(score), float(lift), -rank, word_id))

        added = 0
        for score, lift, neg_rank, word_id in sorted(ranked, reverse=True):
            if word_id in seen:
                continue
            seen.add(word_id)
            choices.append({
                "id": int(word_id),
                "owner": int(owner),
                "score": float(score),
                "rank": float(-neg_rank),
            })
            added += 1
            if added >= words_per_class:
                break

    if len(choices) > max_words:
        keep_ids = set()
        for owner in range(len(betas)):
            owner_choices = [c for c in choices if int(c["owner"]) == owner]
            if owner_choices and len(keep_ids) < max_words:
                keep_ids.add(int(max(owner_choices, key=lambda c: c["score"])["id"]))
        for c in sorted(choices, key=lambda c: c["score"], reverse=True):
            if len(keep_ids) >= max_words:
                break
            keep_ids.add(int(c["id"]))
        choices = [c for c in choices if int(c["id"]) in keep_ids]

    choices.sort(key=lambda c: (int(c["owner"]), float(c["rank"]), -float(c["score"])))
    return [
        (int(c["id"]), vocab[int(c["id"])] if int(c["id"]) < len(vocab) else f"<{int(c['id'])}>", int(c["owner"]))
        for c in choices
    ]


def main(ckpt: str, out: str, top_n: int = 12, t_index: int = -1, n_classes: int = 3) -> None:
    apply()
    enable_cjk()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    rho, residual_scale, logit_scale = load_rho_and_scale(ckpt)
    T = bundle.T
    t = int(t_index if t_index >= 0 else T - 1)

    k, label_ids = choose_topic_and_classes(
        bundle, rho, residual_scale, logit_scale, t, top_n=top_n, n_classes=n_classes,
    )
    cls_names = []
    for c in label_ids:
        nm = bundle.label_names[c] if c < len(bundle.label_names) else f"class_{c}"
        cls_names.append(nm)

    betas = [
        beta_for_cognition(bundle, rho, residual_scale, logit_scale, t, k, c)
        for c in label_ids
    ]

    word_order = compact_pattern_word_order(
        betas, bundle.vocab, top_n, words_per_class=2, max_words=16,
    )
    if not word_order:
        raise RuntimeError("Empty union of top words; aborting.")
    word_ids = [i for i, _, _ in word_order]
    word_labels = [w for _, w, _ in word_order]
    n_cls = len(label_ids)
    raw = np.asarray([[b[i] for b in betas] for i in word_ids], dtype=np.float64)
    rel = raw / np.clip(raw.max(axis=0, keepdims=True), 1e-12, None)

    ys = np.arange(len(word_order))
    fig_h = max(3.0, 0.20 * len(word_order) + 1.0)
    fig, axes = plt.subplots(
        1, n_cls, figsize=(DBL_WIDTH, fig_h), sharey=True, squeeze=False,
        gridspec_kw={"wspace": 0.08},
    )
    axes = axes[0]

    for ci, (ax, c, nm) in enumerate(zip(axes, label_ids, cls_names)):
        vals = rel[:, ci]
        base_color = PALETTE["base1"] if c == bundle.no_distortion_label_id else PALETTE["ours"]
        ax.barh(ys, vals, color=base_color, alpha=0.88, edgecolor="white", linewidth=0.4)
        ax.set_xlim(0.0, 1.05)
        ax.invert_yaxis()
        ax.set_title(nm, fontsize=7)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.tick_params(axis="x", labelsize=5)
        ax.grid(True, axis="x", color="#E5E5E5", linestyle="--", linewidth=0.35)
        ax.set_axisbelow(True)
        if ci == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels(word_labels, fontsize=6.4)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_xlabel(r"rel. $\beta_d$", fontsize=6, labelpad=1)

    fig.suptitle(
        rf"Topic #{k} at $t={t}$: per-cognition document word distribution",
        fontsize=8.5, y=0.99,
    )
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.12, top=0.88, wspace=0.08)
    save(fig, out)
    print(f"[fig08] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_n", type=int, default=12)
    ap.add_argument("--t_index", type=int, default=-1, help="time step; default last")
    ap.add_argument("--n_classes", type=int, default=8, help="non-normal classes to include")
    args = ap.parse_args()
    main(args.ckpt, args.out, top_n=args.top_n, t_index=args.t_index, n_classes=args.n_classes)
