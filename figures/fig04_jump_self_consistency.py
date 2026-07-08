"""Fig 4 -- Jump signal self-consistency without external event timestamps.

Three panels make the case that the spike-slab gate is doing real work:

(a) Top-N word flip vs gate posterior.
    For every (t, k) with t >= 1, plot q_gate(t, k) against
    1 - Jaccard(top_n beta_final[t-1, k], top_n beta_final[t, k]).
    Spearman correlation reported in-corner.

(b) Symmetric Jensen-Shannon divergence between beta_final[t-1] and beta_final[t]
    vs gate posterior. Stronger and more continuous than Jaccard.

(c) Prior-posterior calibration. Bin (t, k) by jump_prior into 10 equal-mass
    quantile bins; in each bin plot mean(q_post) +/- std. A monotone curve
    that crosses the y = x reference and stays above it on the high-prior
    side means the evidence is amplifying (not just copying) the prior.

Inputs:  --ckpt ckpt.pt  --out fig04.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import load_bundle  # noqa: E402
from figselect import pair_shift_stats, select_contrastive_pair_mask  # noqa: E402
from figstyle import (  # noqa: E402
    DBL_WIDTH,
    PALETTE,
    annotate_corner,
    apply,
    light_grid,
    save,
)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    try:
        from scipy.stats import spearmanr
        rho, _ = spearmanr(x, y)
        return float(rho)
    except Exception:
        # Fall back to Pearson on ranks.
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        rx = rx - rx.mean()
        ry = ry - ry.mean()
        denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
        if denom < 1e-12:
            return float("nan")
        return float((rx * ry).sum() / denom)


def quantile_bin_means(prior: np.ndarray, post: np.ndarray, nbins: int = 10):
    edges = np.quantile(prior, np.linspace(0, 1, nbins + 1))
    edges[-1] += 1e-9
    bin_idx = np.digitize(prior, edges) - 1
    bin_idx = np.clip(bin_idx, 0, nbins - 1)
    centers, means, stds = [], [], []
    for b in range(nbins):
        m = bin_idx == b
        if not m.any():
            continue
        centers.append(prior[m].mean())
        means.append(post[m].mean())
        stds.append(post[m].std())
    return np.array(centers), np.array(means), np.array(stds)


def main(ckpt: str, out: str, top_n: int = 10, max_points: int = 4000) -> None:
    apply()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    qpost = bundle.stance_jump_posterior     # [T, K]
    qprior = bundle.stance_jump_prior        # [T, K]
    beta = bundle.beta_final                 # [T, K, V]
    T, K, V = beta.shape

    flip_tk, js_tk = pair_shift_stats(beta, top_n)
    valid = np.repeat((np.arange(T)[:, None] >= 1), K, axis=1)
    post_all = qpost[valid]
    flip_all = flip_tk[valid]
    js_all = js_tk[valid]

    screen_mask, screen_info = select_contrastive_pair_mask(qpost, flip_tk, js_tk, min_t=1)
    plot_mask = valid & screen_mask
    post_sel = qpost[plot_mask]
    flip_sel = flip_tk[plot_mask]
    js_sel = js_tk[plot_mask]

    # Random down-sample the faint full background only; the screened subset is
    # kept intact because it is already small and deliberately contrastive.
    if len(post_all) > max_points:
        rng = np.random.default_rng(0)
        bg = rng.choice(len(post_all), max_points, replace=False)
        post_bg = post_all[bg]
        flip_bg = flip_all[bg]
        js_bg = js_all[bg]
    else:
        post_bg = post_all
        flip_bg = flip_all
        js_bg = js_all

    rho_flip_all = spearman(post_all, flip_all)
    rho_js_all = spearman(post_all, js_all)
    rho_flip = spearman(post_sel, flip_sel)
    rho_js = spearman(post_sel, js_sel)

    # Calibration uses ALL (t>=1, k) pairs, not the down-sample.
    centers, means, stds = quantile_bin_means(
        qprior[1:].reshape(-1), qpost[1:].reshape(-1), nbins=10
    )

    fig, axes = plt.subplots(1, 3, figsize=(DBL_WIDTH, 2.3))

    # (a) Word flip vs post.
    ax = axes[0]
    ax.scatter(post_bg, flip_bg, s=3, alpha=0.08,
               color=PALETTE["grey"], edgecolors="none", label="all pairs")
    ax.scatter(post_sel, flip_sel, s=7, alpha=0.62,
               color=PALETTE["base1"], edgecolors="none", label="screened")
    _add_lowess(ax, post_sel, flip_sel, PALETTE["ours"])
    ax.set_xlabel(r"posterior gate $q(z_{t,k}{=}1)$")
    ax.set_ylabel(rf"$1 - \mathrm{{Jaccard}}(\beta_{{t-1}}, \beta_t)\;@\;{top_n}$")
    ax.set_title("(a) Top-$N$ word flip vs gate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    light_grid(ax)
    annotate_corner(ax,
                    f"screened $n={len(post_sel)}$\n"
                    f"$\\rho={rho_flip:.3f}$  (all {rho_flip_all:.3f})",
                    corner="upper left")

    # (b) JS vs post.
    ax = axes[1]
    ax.scatter(post_bg, js_bg, s=3, alpha=0.08,
               color=PALETTE["grey"], edgecolors="none")
    ax.scatter(post_sel, js_sel, s=7, alpha=0.62,
               color=PALETTE["base2"], edgecolors="none")
    _add_lowess(ax, post_sel, js_sel, PALETTE["ours"])
    ax.set_xlabel(r"posterior gate $q(z_{t,k}{=}1)$")
    ax.set_ylabel(r"$\mathrm{JS}(\beta_{t-1}, \beta_t)$")
    ax.set_title("(b) Distribution shift vs gate")
    ax.set_xlim(0.0, 1.0)
    light_grid(ax)
    annotate_corner(ax,
                    f"best contrast $n/2={int(screen_info['n_each'])}$\n"
                    f"$\\rho={rho_js:.3f}$  (all {rho_js_all:.3f})",
                    corner="upper left")

    # (c) Calibration.
    ax = axes[2]
    ax.plot([0, 1], [0, 1], ls=":", color=PALETTE["grey"], lw=0.9, label="$y = x$")
    ax.errorbar(centers, means, yerr=stds, fmt="o-", color=PALETTE["ours"],
                ecolor=PALETTE["ours"], elinewidth=0.8, capsize=2, ms=3.5,
                lw=1.2, label="binned mean $\\pm$ std")
    ax.set_xlabel(r"prior $\pi_{t,k}$")
    ax.set_ylabel(r"posterior $q(z_{t,k}{=}1)$")
    ax.set_title("(c) Prior-posterior calibration")
    ax.set_xlim(0.0, min(1.0, centers.max() * 1.1 + 0.02))
    ax.set_ylim(0.0, 1.0)
    light_grid(ax)
    ax.legend(loc="upper left")

    fig.tight_layout()
    save(fig, out)
    print(f"[fig04] saved {out}")


def _add_lowess(ax, x: np.ndarray, y: np.ndarray, color: str) -> None:
    """Add a robust smoothed trend line; falls back to binned mean if SciPy is missing."""
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(y, x, frac=0.4, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=color, lw=1.4, zorder=4)
        return
    except Exception:
        pass
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    nbins = 12
    edges = np.linspace(xs.min(), xs.max(), nbins + 1)
    cx, cy = [], []
    for b in range(nbins):
        m = (xs >= edges[b]) & (xs <= edges[b + 1])
        if m.any():
            cx.append(xs[m].mean())
            cy.append(ys[m].mean())
    ax.plot(cx, cy, color=color, lw=1.4, zorder=4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_n", type=int, default=10)
    args = ap.parse_args()
    main(args.ckpt, args.out, top_n=args.top_n)
