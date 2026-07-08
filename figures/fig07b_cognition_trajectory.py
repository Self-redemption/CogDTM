"""Fig 7b -- Time trajectory of cognition channels for one selected topic.

The topic is chosen automatically by a fixed score: strong non-normal
cognition activity, meaningful time variation, and semantic jump evidence.
Rows are cognition channels; columns are time steps.

Inputs: --ckpt ckpt.pt --out fig07b.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import load_bundle  # noqa: E402
from figselect import (  # noqa: E402
    cognition_activation,
    pair_shift_stats,
    select_cognition_trajectory_topic,
    semantic_shift_score,
)
from figstyle import DBL_WIDTH, PALETTE, apply, enable_cjk, save  # noqa: E402


def row_zscore(M: np.ndarray) -> np.ndarray:
    mu = M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True)
    return (M - mu) / np.clip(sd, 1e-8, None)


def robust_row_zscore(M: np.ndarray) -> np.ndarray:
    center = np.median(M, axis=1, keepdims=True)
    q25 = np.quantile(M, 0.25, axis=1, keepdims=True)
    q75 = np.quantile(M, 0.75, axis=1, keepdims=True)
    scale = np.clip((q75 - q25) / 1.349, 1e-8, None)
    return (M - center) / scale


def jump_contrast_heatmap(act: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Blend activation level and time derivative so abrupt changes stand out."""
    level = robust_row_zscore(act.T)
    delta = np.zeros_like(level)
    if act.shape[0] > 1:
        delta[:, 1:] = np.diff(act, axis=0).T
    delta_z = robust_row_zscore(delta)
    pulse = norm_for_line(q)
    z = 0.62 * level + 0.38 * delta_z + 0.22 * delta_z * pulse[None, :]
    return np.clip(z, -3.0, 3.0)


def smooth_line(x: np.ndarray, window: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 3:
        return x
    width = min(int(window), x.size if x.size % 2 == 1 else x.size - 1)
    width = max(3, width)
    half = width // 2
    ramp = np.arange(1, half + 2, dtype=np.float64)
    kernel = np.concatenate([ramp, ramp[-2::-1]])
    kernel /= kernel.sum()
    padded = np.pad(x, (half, half), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main(ckpt: str, out: str, top_n: int = 12, topic: int = -1) -> None:
    apply()
    enable_cjk()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    if topic >= 0:
        k = int(topic)
    else:
        k, _topic_score = select_cognition_trajectory_topic(bundle, top_n=top_n)

    act = cognition_activation(bundle.stance, bundle.cog_channel)[:, k, :]  # [T, C]
    q = bundle.stance_jump_posterior[:, k]
    z = jump_contrast_heatmap(act, q)                                       # [C, T]
    flip, js = pair_shift_stats(bundle.beta_final, top_n=top_n)
    sem = norm_for_line(smooth_line(norm_for_line(semantic_shift_score(flip[:, k], js[:, k])), window=5))

    C = act.shape[1]
    if bundle.label_names and len(bundle.label_names) >= C:
        labels = list(bundle.label_names[:C])
    else:
        labels = [f"c{c}" for c in range(C)]

    T = bundle.T
    fig_h = max(3.0, 0.26 * C + 1.35)
    fig, axes = plt.subplots(
        2, 1, figsize=(DBL_WIDTH, fig_h), sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08},
    )
    ax_h, ax_l = axes

    abs_z = np.abs(z[np.isfinite(z)])
    if abs_z.size:
        vmax = float(np.nanquantile(abs_z, 0.90))
        vmax = max(vmax, min(1.25, float(abs_z.max())))
    else:
        vmax = 1.0
    vmax = max(vmax, 1e-6)
    im = ax_h.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                     interpolation="nearest")
    ax_h.set_yticks(np.arange(C))
    ax_h.set_yticklabels(labels, fontsize=7)
    ax_h.set_ylabel("cognition channel")
    ax_h.set_title(rf"Topic #{k}: jump-enhanced cognition activation")
    cbar = fig.colorbar(im, ax=ax_h, fraction=0.024, pad=0.02)
    cbar.set_label("contrast row-$z$")
    cbar.ax.tick_params(labelsize=6)

    t_axis = np.arange(T)
    ax_l.plot(t_axis, q, color=PALETTE["ours"], lw=1.4, marker="o", ms=3,
              label=r"posterior gate $q$")
    ax_l.plot(t_axis, sem, color=PALETTE["base1"], lw=1.45,
              label="semantic shift")
    high = q >= 0.5
    if high.any():
        ax_l.vlines(t_axis[high], 0.0, 1.0, color=PALETTE["ours"], lw=0.45, alpha=0.22)
    ax_l.set_ylim(-0.02, 1.05)
    ax_l.set_xlabel("time step $t$")
    ax_l.set_ylabel("score")
    ax_l.set_xticks(np.arange(T))
    ax_l.legend(loc="upper left", ncols=2)
    ax_l.grid(True, axis="y", color="#DDDDDD", linestyle="--", linewidth=0.4)

    fig.subplots_adjust(left=0.13, right=0.94, bottom=0.12, top=0.90, hspace=0.08)
    save(fig, out)
    print(f"[fig07b] saved {out}")


def norm_for_line(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    scale = float(np.nanmax(x))
    if scale <= 1e-12:
        return np.zeros_like(x)
    return np.clip(x / scale, 0.0, 1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_n", type=int, default=12)
    ap.add_argument("--topic", type=int, default=-1, help="override selected topic")
    args = ap.parse_args()
    main(args.ckpt, args.out, top_n=args.top_n, topic=args.topic)
