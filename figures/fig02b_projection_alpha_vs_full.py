"""Fig 2b -- PCA projection of event backbone vs. final topic.

Two side-by-side panels, both using the SAME PCA basis fit on the union of
{alpha_{t,k}, final_topic_{t,k}}. Sharing the projection lets the reader
directly compare the geometry of the two latent structures.

Panel A: alpha only -- one point per (t, k), colored by topic k, sized by t.
         Topics that move smoothly along time form thin "filaments" if the
         event backbone is well-behaved.

Panel B: alpha + theta-weighted residual (final_topic) -- same points, plus an
         arrow from each alpha point to its corresponding final_topic point.
         Arrow length is the stance-induced offset; arrow concentration on
         a subset of topics demonstrates that the stance head fires on
         cognitively active topics rather than uniformly perturbing all of them.

Inputs:  --ckpt path/to/last_joint.pt  --out fig02b_projection.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import load_bundle  # noqa: E402
from figstyle import (  # noqa: E402
    CATEGORICAL,
    DBL_WIDTH,
    PALETTE,
    annotate_corner,
    apply,
    save,
)


def fit_pca_2d(X: np.ndarray):
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:2]                              # [2, E]
    explained = (S[:2] ** 2) / float((S ** 2).sum())
    return mu, components, explained


def project(X: np.ndarray, mu: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (X - mu) @ components.T                   # [N, 2]


def topic_colors(K: int) -> np.ndarray:
    if K <= len(CATEGORICAL):
        return np.array([CATEGORICAL[k] for k in range(K)])
    import matplotlib.cm as cm
    return cm.get_cmap("turbo")(np.linspace(0.05, 0.95, K))


def select_topics(stance: np.ndarray, K_show: int) -> np.ndarray:
    """Pick the topics with the largest stance activity, plus a few quiet ones,
    so the figure shows both active and inactive cases."""
    K = stance.shape[1]
    if K <= K_show:
        return np.arange(K)
    activity = np.linalg.norm(stance, axis=-1).mean(axis=0)   # [K]
    order = np.argsort(-activity)
    active = order[: K_show - 2].tolist()
    quiet = order[-2:].tolist()
    return np.array(sorted(active + quiet))


def main(ckpt: str, out: str, k_show: int = 12) -> None:
    apply()
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    bundle = load_bundle(ckpt)
    T, K, E = bundle.alpha.shape

    keep = select_topics(bundle.stance, k_show)
    alpha = bundle.alpha[:, keep]                    # [T, K', E]
    final = bundle.final_topic[:, keep]              # [T, K', E]
    flat = np.concatenate([alpha.reshape(-1, E), final.reshape(-1, E)], axis=0)

    mu, comps, explained = fit_pca_2d(flat)
    alpha2 = project(alpha.reshape(-1, E), mu, comps).reshape(T, len(keep), 2)
    final2 = project(final.reshape(-1, E), mu, comps).reshape(T, len(keep), 2)

    colors = topic_colors(len(keep))
    size_min, size_max = 4.0, 38.0
    if T > 1:
        sizes = size_min + (size_max - size_min) * (np.arange(T) / (T - 1))
    else:
        sizes = np.array([size_max])

    fig, axes = plt.subplots(
        1, 2, figsize=(DBL_WIDTH, 3.0), sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.03},
    )
    titles = [
        rf"(a) Event backbone $\alpha_{{t,k}}$",
        rf"(b) Event $+$ stance residual $\alpha_{{t,k}}+r_{{t,k}}$",
    ]
    for panel_idx, (ax, pts) in enumerate(zip(axes, [alpha2, final2])):
        for ki, _ in enumerate(keep):
            traj = pts[:, ki]
            ax.plot(traj[:, 0], traj[:, 1], "-", color=colors[ki], lw=0.5, alpha=0.55)
            ax.scatter(traj[:, 0], traj[:, 1], s=sizes, c=[colors[ki]] * T,
                       edgecolors="white", linewidths=0.3, zorder=3)
        if panel_idx == 1:
            # Overlay residual arrows.
            for ki, _ in enumerate(keep):
                for t in range(T):
                    p0 = alpha2[t, ki]
                    p1 = final2[t, ki]
                    diff = p1 - p0
                    if np.linalg.norm(diff) < 1e-3:
                        continue
                    arrow = FancyArrowPatch(
                        p0, p1,
                        arrowstyle="-|>", mutation_scale=4.5,
                        color=PALETTE["dark"], lw=0.35, alpha=0.55, zorder=2,
                    )
                    ax.add_patch(arrow)
        ax.set_xlabel(f"PC1 ({100 * explained[0]:.1f}%)")
        if panel_idx == 0:
            ax.set_ylabel(f"PC2 ({100 * explained[1]:.1f}%)")
        ax.set_title(titles[panel_idx])
        ax.set_aspect("equal", adjustable="box")

    annotate_corner(axes[0],
                    f"$K' = {len(keep)}$ shown\n$T = {T}$, point size $\\propto$ time",
                    corner="upper left")
    annotate_corner(axes[1],
                    "arrows: $\\alpha_{t,k}\\to\\alpha_{t,k}+r_{t,k}$",
                    corner="upper left")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.90, wspace=0.03)
    save(fig, out)
    print(f"[fig02b] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_show", type=int, default=50)
    args = ap.parse_args()
    main(args.ckpt, args.out, k_show=args.k_show)
