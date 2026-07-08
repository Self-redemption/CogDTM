"""Fig 3 -- Jump posterior heatmap with prior side panel.

Main panel: T x K' heatmap of q_gate(t, k) (the spike-slab gate posterior),
with rows ordered by descending total jump activity. Right side panel: same
ordering but showing jump_prior(t, k). Side-by-side layout lets the reader
see whether the posterior is genuinely driven by evidence beyond the prior.

Each row is labeled with the top-3 anchor words from beta_event at t=0,
giving the topic an immediate semantic identity.

Inputs:  --ckpt ckpt.pt  --out fig03.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import load_bundle, topk_indices  # noqa: E402
from figselect import select_semantic_jump_topics  # noqa: E402
from figstyle import DBL_WIDTH, annotate_corner, apply, enable_cjk, save  # noqa: E402


def main(ckpt: str, out: str, k_show: int = 5, top_anchor: int = 3, shift_top_n: int = 10) -> None:
    apply()
    enable_cjk()
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    bundle = load_bundle(ckpt)
    qpost = bundle.stance_jump_posterior  # [T, K]
    qprior = bundle.stance_jump_prior      # [T, K]
    T, K = qpost.shape

    # Keep a compact set of staggered semantic jumps.  The selector caps rows
    # to 3--5 and penalizes topics whose jump peak falls on an already used
    # time step.
    keep, _topic_score = select_semantic_jump_topics(bundle, k_show, top_n=shift_top_n)

    # Anchor words from t=0.
    anchors = []
    for k in keep:
        idx = topk_indices(bundle.beta_event[0, k], top_anchor)
        words = [bundle.vocab[i] if i < len(bundle.vocab) else f"<{i}>" for i in idx]
        anchors.append(" / ".join(words))

    qpost_s = qpost[:, keep].T  # [K', T]
    qprior_s = qprior[:, keep].T

    vmax = float(max(qpost_s.max(), qprior_s.max()))
    vmax = max(vmax, 1e-2)

    fig = plt.figure(figsize=(DBL_WIDTH, max(2.6, 0.20 * len(keep) + 1.0)))
    gs = GridSpec(1, 3, width_ratios=[5.5, 1.2, 0.18], wspace=0.10, figure=fig)
    ax_post = fig.add_subplot(gs[0, 0])
    ax_prior = fig.add_subplot(gs[0, 1], sharey=ax_post)
    ax_cbar = fig.add_subplot(gs[0, 2])

    im = ax_post.imshow(qpost_s, aspect="auto", cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest")
    ax_post.set_xlabel("time step $t$")
    ax_post.set_ylabel("topic")
    ax_post.set_yticks(np.arange(len(keep)))
    ax_post.set_yticklabels([f"#{k:02d}  {a}" for k, a in zip(keep, anchors)], fontsize=6)
    xticks = np.linspace(0, T - 1, min(6, T)).round().astype(int)
    ax_post.set_xticks(xticks)
    ax_post.set_title(r"(a) Posterior gate $q(z_{t,k}{=}1\mid \mathrm{evidence})$")
    annotate_corner(ax_post,
                    f"$T = {T}$, $K_{{\\mathrm{{shown}}}} = {len(keep)}$ of {K}\n"
                    f"rows: staggered semantic jumps",
                    corner="upper right")

    ax_prior.imshow(qprior_s, aspect="auto", cmap="magma", vmin=0.0, vmax=vmax, interpolation="nearest")
    ax_prior.set_xlabel("time step $t$")
    xticks_p = np.linspace(0, T - 1, min(3, T)).round().astype(int)
    ax_prior.set_xticks(xticks_p)
    plt.setp(ax_prior.get_yticklabels(), visible=False)
    ax_prior.set_title(r"(b) Prior $\pi_{t,k}$")

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("probability")
    cbar.ax.tick_params(labelsize=6)

    fig.subplots_adjust(left=0.20, right=0.96, bottom=0.13, top=0.88, wspace=0.10)
    save(fig, out)
    print(f"[fig03] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_show", type=int, default=10)
    ap.add_argument("--shift_top_n", type=int, default=10)
    args = ap.parse_args()
    main(args.ckpt, args.out, k_show=args.k_show, shift_top_n=args.shift_top_n)
