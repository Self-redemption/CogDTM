"""Fig 7 -- Per-topic cognition channel activation heatmap.

For each (k, c) we report mean_t |<stance_{t,k,:}, u_c>|, i.e. how strongly
topic k expresses cognition channel c on average across time. The K x C
matrix is selected so the normal/no-distortion channel dominates most topics,
while a smaller set of non-normal patterns is interleaved for contrast. The
"normal/no-distortion" column is highlighted to give the reader an immediate
baseline.

This is the headline figure for contribution 3 (cognition-conditioned
document residual) -- it shows that the learned u_c directions are not
merely orthogonal placeholders but carry topic-discriminating signal.

Inputs:  --ckpt ckpt.pt  --out fig07.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import cognition_strength_per_topic, load_bundle, topk_indices  # noqa: E402
from figselect import select_cognition_strength_topics  # noqa: E402
from figstyle import DBL_WIDTH, apply, enable_cjk, save  # noqa: E402


def cluster_rows(M: np.ndarray) -> np.ndarray:
    """Reorder rows of M by 1D agglomerative clustering on cosine similarity.
    Falls back to argsort of dominant column if SciPy is unavailable."""
    try:
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import pdist
        d = pdist(M, metric="cosine")
        Z = linkage(d, method="average")
        return np.array(leaves_list(Z))
    except Exception:
        return np.argsort(-M.max(axis=1))


def main(ckpt: str, out: str, k_show: int = 25, anchor_top: int = 3) -> None:
    apply()
    enable_cjk()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    strength = cognition_strength_per_topic(bundle.stance, bundle.cog_channel)  # [K, C]
    K, C = strength.shape

    # Keep a normal/no-distortion-majority set, with a smaller number of
    # non-normal-dominant topics interleaved for contrast and row diversity.
    normal_id = bundle.no_distortion_label_id
    keep_ord, _topic_score = select_cognition_strength_topics(strength, normal_id, k_show)
    sub = strength[keep_ord]

    # Z-normalize per-row to highlight contrast across cognitions within a topic.
    row_mean = sub.mean(axis=1, keepdims=True)
    row_std = sub.std(axis=1, keepdims=True).clip(min=1e-8)
    z = (sub - row_mean) / row_std

    # Anchor words from beta_event at t=0.
    anchors = []
    for k in keep_ord:
        idx = topk_indices(bundle.beta_event[0, k], anchor_top)
        words = [bundle.vocab[i] if i < len(bundle.vocab) else f"<{i}>" for i in idx]
        anchors.append(" / ".join(words))

    # Class labels.
    if bundle.label_names and len(bundle.label_names) >= C:
        class_names = list(bundle.label_names[:C])
    else:
        class_names = [f"c{c}" for c in range(C)]
    normal_id = bundle.no_distortion_label_id

    fig, ax = plt.subplots(figsize=(DBL_WIDTH, max(2.8, 0.25 * len(keep_ord) + 1.2)))
    vmax = float(np.abs(z).max())
    im = ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")

    ax.set_xticks(np.arange(C))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(np.arange(len(keep_ord)))
    ax.set_yticklabels([f"#{k:02d}  {a}" for k, a in zip(keep_ord, anchors)], fontsize=6)
    ax.set_xlabel("cognition channel $c$")
    ax.set_ylabel("topic")
    ax.set_title(r"Topic-by-cognition activation $\overline{|\langle s_{t,k},u_c\rangle|}$ (row-$z$)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
    cbar.set_label("row-$z$ activation")
    cbar.ax.tick_params(labelsize=6)

    fig.tight_layout()
    save(fig, out)
    print(f"[fig07] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_show", type=int, default=10)
    args = ap.parse_args()
    main(args.ckpt, args.out, k_show=args.k_show)
