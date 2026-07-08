"""Fig 2 -- Subspace orthogonality evidence.

Gram matrix B^T B of the cognition basis, where B has unit-norm columns.
A near-identity heatmap means the R stance directions are orthogonal and
have not collapsed onto a single direction.

Inputs:  --ckpt path/to/last_joint.pt   --out fig02_subspace.pdf
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import load_bundle  # noqa: E402
from figstyle import (  # noqa: E402
    COL_WIDTH,
    apply,
    save,
)


def main(ckpt: str, out: str) -> None:
    apply()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    if bundle.cognition_basis is None:
        raise RuntimeError("cognition_basis_raw missing from checkpoint state_dict; cannot draw Fig 2.")

    B = bundle.cognition_basis        # [E, R]
    R = B.shape[1]
    gram = B.T @ B                    # [R, R]

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.55))

    vmax = float(np.abs(gram).max())
    im = ax.imshow(gram, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    ax.set_xticks([0, R // 2, R - 1])
    ax.set_yticks([0, R // 2, R - 1])
    ax.set_xlabel("basis index $j$")
    ax.set_ylabel("basis index $i$")
    ax.set_title(r"Gram matrix $B^\top B$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6)

    fig.tight_layout()
    save(fig, out)
    print(f"[fig02] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    main(args.ckpt, args.out)
