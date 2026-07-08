"""Fig 5 -- Word-flip case study at two high-jump (topic, time) pairs.

For each selected (k, t) with large q_gate, draw a vertical pair of two
"word stacks": left = top-N words of beta_final[t-1, k], right = top-N of
beta_final[t, k]. Words that appear in both lists are connected with a
faint horizontal ribbon (sankey-lite). Words that newly appear in t are
highlighted with a saturated rose color; words that disappear from t-1
fade out. The case header lists q_gate, JS divergence, and top-N Jaccard
to make the magnitude of the shift unambiguous.

Inputs:  --ckpt ckpt.pt  --out fig05.pdf  --k_n 2
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figio import jaccard_topk, js_divergence, load_bundle, topk_indices  # noqa: E402
from figselect import select_word_flip_cases  # noqa: E402
from figstyle import (  # noqa: E402
    DBL_WIDTH,
    PALETTE,
    annotate_corner,
    apply,
    enable_cjk,
    save,
)


def pick_cases(qpost: np.ndarray, beta: np.ndarray, top_n: int, n_case: int) -> List[Tuple[int, int]]:
    """Legacy fallback: pick (k, t) pairs with high q_gate and word flip."""
    T, K = qpost.shape
    cand = []
    for t in range(1, T):
        for k in range(K):
            idx_a = topk_indices(beta[t - 1, k], top_n)
            idx_b = topk_indices(beta[t, k], top_n)
            jac = jaccard_topk(idx_a, idx_b)
            js = float(js_divergence(beta[t - 1, k], beta[t, k]))
            score = float(qpost[t, k]) * (0.45 * (1.0 - jac) + 0.55 * min(1.0, js / 0.05))
            cand.append((score, k, t))
    cand.sort(reverse=True)
    picks = []
    used_k = set()
    for score, k, t in cand:
        if k in used_k:
            continue
        picks.append((k, t))
        used_k.add(k)
        if len(picks) == n_case:
            break
    return picks


def _draw_word_column(ax, x: float, words: List[str], colors, y_top=0.92, y_bot=0.08, fontsize=8.0):
    n = len(words)
    if n == 0:
        return []
    ys = np.linspace(y_top, y_bot, n)
    positions = []
    for y, w, c in zip(ys, words, colors):
        ax.text(x, y, w, ha="center", va="center", fontsize=fontsize, color=c,
                fontfamily="serif",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#CCCCCC",
                      "lw": 0.4, "alpha": 0.9})
        positions.append((x, y))
    return positions


def _draw_ribbon(ax, p0, p1, color, alpha=0.18, lw=0.9):
    import matplotlib.path as mpath
    import matplotlib.patches as mpatches
    x0, y0 = p0
    x1, y1 = p1
    cx = 0.5 * (x0 + x1)
    Path = mpath.Path
    verts = [(x0, y0), (cx, y0), (cx, y1), (x1, y1)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
    path = Path(verts, codes)
    patch = mpatches.PathPatch(path, fc="none", ec=color, lw=lw, alpha=alpha)
    ax.add_patch(patch)


def default_words_out_path(out: str) -> str:
    root, _ = os.path.splitext(str(out))
    return f"{root}_word_change_evidence.csv"


def _rank_map(indices: np.ndarray) -> Dict[int, int]:
    return {int(idx): int(rank) for rank, idx in enumerate(indices.tolist(), start=1)}


def _format_ranked_words(bundle, k: int, t: int, indices: np.ndarray) -> str:
    parts = []
    for rank, word_id in enumerate(indices.tolist(), start=1):
        prob = float(bundle.beta_final[t, k, int(word_id)])
        parts.append(f"{rank}:{bundle.vocab[int(word_id)]}({prob:.6g})")
    return " | ".join(parts)


def _format_changed_words(bundle, k: int, t_prev: int, t_curr: int, word_ids, rank_map, rank_label: str) -> str:
    parts = []
    for word_id in word_ids:
        word_id = int(word_id)
        prev_prob = float(bundle.beta_final[t_prev, k, word_id])
        curr_prob = float(bundle.beta_final[t_curr, k, word_id])
        rank = rank_map[word_id]
        parts.append(
            f"{bundle.vocab[word_id]}({rank_label}_rank={rank},prev={prev_prob:.6g},curr={curr_prob:.6g},delta={curr_prob - prev_prob:.6g})"
        )
    return " | ".join(parts)


def _word_change_evidence_for_pair(bundle, k: int, t: int, top_n: int) -> Dict[str, object] | None:
    idx_a = topk_indices(bundle.beta_final[t - 1, k], top_n)
    idx_b = topk_indices(bundle.beta_final[t, k], top_n)
    set_a = set(int(i) for i in idx_a.tolist())
    set_b = set(int(i) for i in idx_b.tolist())
    rank_a = _rank_map(idx_a)
    rank_b = _rank_map(idx_b)
    appeared = set_b - set_a
    disappeared = set_a - set_b
    jac = jaccard_topk(idx_a, idx_b)
    js = float(js_divergence(bundle.beta_final[t - 1, k], bundle.beta_final[t, k]))
    q_gate = float(bundle.stance_jump_posterior[t, k])
    flip_rate = 1.0 - float(jac)

    if not appeared and not disappeared:
        return None

    disappeared_ordered = sorted(disappeared, key=lambda i: rank_a[i])
    appeared_ordered = sorted(appeared, key=lambda i: rank_b[i])
    disappeared_words = [bundle.vocab[int(i)] for i in disappeared_ordered]
    appeared_words = [bundle.vocab[int(i)] for i in appeared_ordered]

    return {
        "topic_idx": int(k),
        "time_prev": int(t - 1),
        "time_curr": int(t),
        "appeared_count": int(len(appeared)),
        "disappeared_count": int(len(disappeared)),
        "changed_count": int(len(appeared) + len(disappeared)),
        "q_gate": q_gate,
        "js": js,
        "flip_rate": flip_rate,
        f"jaccard_at_{top_n}": jac,
        "change_summary": f"- {', '.join(disappeared_words) or '(none)'} -> + {', '.join(appeared_words) or '(none)'}",
        "prev_top_words": _format_ranked_words(bundle, k, t - 1, idx_a),
        "curr_top_words": _format_ranked_words(bundle, k, t, idx_b),
        "disappeared_words": _format_changed_words(
            bundle, k, t - 1, t, disappeared_ordered, rank_a, "prev"
        ),
        "appeared_words": _format_changed_words(
            bundle, k, t - 1, t, appeared_ordered, rank_b, "curr"
        ),
    }


def _changed_rows_for_pair(bundle, k: int, t: int, top_n: int, case_idx="") -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    idx_a = topk_indices(bundle.beta_final[t - 1, k], top_n)
    idx_b = topk_indices(bundle.beta_final[t, k], top_n)
    set_a = set(int(i) for i in idx_a.tolist())
    set_b = set(int(i) for i in idx_b.tolist())
    rank_a = _rank_map(idx_a)
    rank_b = _rank_map(idx_b)
    appeared = set_b - set_a
    disappeared = set_a - set_b
    jac = jaccard_topk(idx_a, idx_b)
    js = float(js_divergence(bundle.beta_final[t - 1, k], bundle.beta_final[t, k]))
    q_gate = float(bundle.stance_jump_posterior[t, k])
    flip_rate = 1.0 - float(jac)

    common = {
        "case_idx": case_idx,
        "topic_idx": int(k),
        "time_prev": int(t - 1),
        "time_curr": int(t),
        "appeared_count": int(len(appeared)),
        "disappeared_count": int(len(disappeared)),
        "changed_count": int(len(appeared) + len(disappeared)),
        "q_gate": q_gate,
        "js": js,
        "flip_rate": flip_rate,
        f"jaccard_at_{top_n}": jac,
    }

    for word_id in sorted(disappeared, key=lambda i: rank_a[i]):
        prev_prob = float(bundle.beta_final[t - 1, k, word_id])
        curr_prob = float(bundle.beta_final[t, k, word_id])
        rows.append({
            **common,
            "status": "disappeared",
            "word": bundle.vocab[word_id],
            "word_id": int(word_id),
            "prev_rank": rank_a[word_id],
            "curr_rank": "",
            "prev_prob": prev_prob,
            "curr_prob": curr_prob,
            "delta_prob": curr_prob - prev_prob,
        })

    for word_id in sorted(appeared, key=lambda i: rank_b[i]):
        prev_prob = float(bundle.beta_final[t - 1, k, word_id])
        curr_prob = float(bundle.beta_final[t, k, word_id])
        rows.append({
            **common,
            "status": "appeared",
            "word": bundle.vocab[word_id],
            "word_id": int(word_id),
            "prev_rank": "",
            "curr_rank": rank_b[word_id],
            "prev_prob": prev_prob,
            "curr_prob": curr_prob,
            "delta_prob": curr_prob - prev_prob,
        })
    return rows


def changed_word_rows_for_cases(bundle, cases, top_n: int) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for case_idx, case in enumerate(cases, start=1):
        k = int(case["k"])
        t = int(case["t"])
        rows.extend(_changed_rows_for_pair(bundle, k=k, t=t, top_n=top_n, case_idx=case_idx))
    return rows


def changed_word_rows_for_all_pairs(bundle, top_n: int, min_t: int = 1) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for t in range(max(1, int(min_t)), bundle.T):
        for k in range(bundle.K):
            rows.extend(_changed_rows_for_pair(bundle, k=k, t=t, top_n=top_n, case_idx=""))
    return rows


def word_change_evidence_for_all_pairs(bundle, top_n: int, min_t: int = 1) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for t in range(max(1, int(min_t)), bundle.T):
        for k in range(bundle.K):
            row = _word_change_evidence_for_pair(bundle, k=k, t=t, top_n=top_n)
            if row is not None:
                rows.append(row)
    rows.sort(key=lambda r: (int(r["time_curr"]), int(r["topic_idx"])))
    return rows


def write_word_change_evidence_csv(path: str, rows: List[Dict[str, object]], top_n: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = [
        "topic_idx",
        "time_prev",
        "time_curr",
        "appeared_count",
        "disappeared_count",
        "changed_count",
        "q_gate",
        "js",
        "flip_rate",
        f"jaccard_at_{top_n}",
        "change_summary",
        "prev_top_words",
        "curr_top_words",
        "disappeared_words",
        "appeared_words",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(
    ckpt: str,
    out: str,
    words_out: str = "",
    top_n: int = 12,
    n_case: int = 2,
    min_t: int = 2,
    min_q: float = 0.8,
    min_flip: float = 0.25,
    min_js: float = 0.01,
    export_min_t: int = 1,
) -> None:
    apply()
    enable_cjk()
    import matplotlib.pyplot as plt

    bundle = load_bundle(ckpt)
    cases = select_word_flip_cases(
        bundle,
        top_n=top_n,
        n_case=n_case,
        min_t=min_t,
        min_q=min_q,
        min_flip=min_flip,
        min_js=min_js,
    )
    if not cases:
        raise RuntimeError("No suitable (k, t) cases found for the word-flip figure.")

    words_out = str(words_out or "").strip() or default_words_out_path(out)
    rows = word_change_evidence_for_all_pairs(bundle, top_n=top_n, min_t=export_min_t)
    write_word_change_evidence_csv(words_out, rows, top_n=top_n)
    print(f"[fig05] word-change evidence saved {words_out} rows={len(rows)}")

    fig, axes = plt.subplots(1, n_case, figsize=(DBL_WIDTH, 3.6), squeeze=False)
    axes = axes[0]

    for ax, case in zip(axes, cases):
        k = int(case["k"])
        t = int(case["t"])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

        idx_a = topk_indices(bundle.beta_final[t - 1, k], top_n)
        idx_b = topk_indices(bundle.beta_final[t, k], top_n)
        words_a = [bundle.vocab[i] for i in idx_a]
        words_b = [bundle.vocab[i] for i in idx_b]
        set_a, set_b = set(words_a), set(words_b)

        colors_a = [PALETTE["dark"] if w in set_b else PALETTE["grey"] for w in words_a]
        colors_b = [PALETTE["dark"] if w in set_a else PALETTE["ours"] for w in words_b]

        pos_a = _draw_word_column(ax, 0.18, words_a, colors_a)
        pos_b = _draw_word_column(ax, 0.82, words_b, colors_b)

        for ai, wa in enumerate(words_a):
            if wa in set_b:
                bi = words_b.index(wa)
                _draw_ribbon(ax, pos_a[ai], pos_b[bi], color=PALETTE["base1"])

        ax.text(0.18, 0.99, f"$t-1 = {t - 1}$", ha="center", va="top", fontsize=8)
        ax.text(0.82, 0.99, f"$t = {t}$", ha="center", va="top", fontsize=8)

        jac = jaccard_topk(idx_a, idx_b)
        js = float(js_divergence(bundle.beta_final[t - 1, k], bundle.beta_final[t, k]))
        ax.set_title(
            f"topic #{k}    $q_{{\\mathrm{{gate}}}} = {bundle.stance_jump_posterior[t, k]:.2f}$\n"
            f"$\\mathrm{{JS}} = {js:.3f}$,  Jaccard@{top_n} = {jac:.2f}",
            fontsize=8,
            pad=5,
        )

    fig.tight_layout()
    save(fig, out)
    print(f"[fig05] saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words_out", default="", help="CSV evidence path for concrete top-word changes across all topic/time pairs; defaults to <out>_word_change_evidence.csv")
    ap.add_argument("--export_min_t", type=int, default=1, help="first current time index to export; default exports every t>=1")
    ap.add_argument("--top_n", type=int, default=12)
    ap.add_argument("--n_case", type=int, default=2)
    ap.add_argument("--min_t", type=int, default=2)
    ap.add_argument("--min_q", type=float, default=0.8)
    ap.add_argument("--min_flip", type=float, default=0.25)
    ap.add_argument("--min_js", type=float, default=0.01)
    args = ap.parse_args()
    main(
        args.ckpt,
        args.out,
        words_out=args.words_out,
        top_n=args.top_n,
        n_case=args.n_case,
        min_t=args.min_t,
        min_q=args.min_q,
        min_flip=args.min_flip,
        min_js=args.min_js,
        export_min_t=args.export_min_t,
    )
