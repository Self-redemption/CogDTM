"""Reusable deterministic selection helpers for figure case picking.

The goal is to make the figures readable without hand-picking examples.  The
selection score combines jump posterior, semantic word-distribution shift, and
non-normal cognition activity when those tensors are available.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from figio import jaccard_topk, js_divergence, topk_indices


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Small Spearman fallback that is sufficient for ranking filters."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3 or y.size < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
    if denom < 1e-12:
        return float("nan")
    return float((rx * ry).sum() / denom)


def norm01_by_quantile(x: np.ndarray, q: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos = x[np.isfinite(x) & (x > 0)]
    if pos.size == 0:
        return np.zeros_like(x, dtype=np.float64)
    scale = float(np.quantile(pos, q))
    if scale <= 1e-12:
        scale = float(pos.max())
    if scale <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return np.clip(x / scale, 0.0, 1.0)


def _select_by_diverse_key(
    candidates: Sequence[int],
    score: np.ndarray,
    keys: np.ndarray,
    n: int,
    repeat_penalty: float = 0.25,
) -> List[int]:
    """Greedy top-n picker that discourages repeating the same discrete key."""
    remaining = [int(k) for k in candidates]
    selected: List[int] = []
    counts: Dict[int, int] = {}
    while remaining and len(selected) < n:
        best = None
        for k in remaining:
            key = int(keys[k])
            value = float(score[k]) - repeat_penalty * counts.get(key, 0)
            cand = (value, float(score[k]), -counts.get(key, 0), -k, k)
            if best is None or cand > best:
                best = cand
        k = int(best[-1])
        selected.append(k)
        counts[int(keys[k])] = counts.get(int(keys[k]), 0) + 1
        remaining.remove(k)
    return selected


def _order_without_repeating(items: Sequence[int], score: np.ndarray, keys: np.ndarray) -> List[int]:
    """Order already selected items so adjacent rows avoid the same mode."""
    remaining = [int(k) for k in items]
    ordered: List[int] = []
    last_key = None
    while remaining:
        best = None
        for k in remaining:
            same = 1.0 if last_key is not None and int(keys[k]) == int(last_key) else 0.0
            cand = (float(score[k]) - 0.30 * same, float(score[k]), -k, k)
            if best is None or cand > best:
                best = cand
        k = int(best[-1])
        ordered.append(k)
        remaining.remove(k)
        last_key = int(keys[k])
    return ordered


def _prominent_time_counts(signal: np.ndarray, tmask: np.ndarray, hard_floor: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return peak, prominent-time count, and run count per topic.

    If a topic never reaches ``hard_floor``, its own peak is used as a softer
    threshold so datasets with low calibrated probabilities still get a
    meaningful rhythm score.
    """
    x = np.where(tmask[:, None], np.asarray(signal, dtype=np.float64), 0.0)
    peak = x.max(axis=0)
    threshold = np.where(peak >= hard_floor, hard_floor, 0.70 * peak)
    high = (x >= threshold[None, :]) & (peak[None, :] > 1e-12)
    counts = high.sum(axis=0).astype(np.float64)
    runs = np.zeros(x.shape[1], dtype=np.float64)
    for k in range(x.shape[1]):
        hk = high[:, k].astype(np.int8)
        if hk.size == 0:
            continue
        starts = hk.copy()
        starts[1:] = np.maximum(0, hk[1:] - hk[:-1])
        runs[k] = float(starts.sum())
    return peak, counts, runs


def pair_shift_stats(beta: np.ndarray, top_n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return top-word flip and JS shift for each (t, k), zero at t=0."""
    T, K, _ = beta.shape
    flip = np.zeros((T, K), dtype=np.float32)
    js = np.zeros((T, K), dtype=np.float32)
    for t in range(1, T):
        idx_prev = np.argsort(-beta[t - 1], axis=-1)[:, :top_n]
        idx_curr = np.argsort(-beta[t], axis=-1)[:, :top_n]
        for k in range(K):
            flip[t, k] = 1.0 - jaccard_topk(idx_prev[k], idx_curr[k])
        js[t] = js_divergence(beta[t], beta[t - 1]).astype(np.float32)
    return flip, js


def cognition_activation(stance: np.ndarray, cog_channel: np.ndarray) -> np.ndarray:
    """Return |<stance_{t,k}, u_c>| with shape [T, K, C]."""
    return np.abs(np.einsum("tkr,cr->tkc", stance, cog_channel)).astype(np.float32)


def nonnormal_activation(bundle) -> Tuple[np.ndarray, np.ndarray]:
    """Return max non-normal activation and normal activation, both [T, K]."""
    act = cognition_activation(bundle.stance, bundle.cog_channel)
    C = act.shape[-1]
    normal_id = int(bundle.no_distortion_label_id)
    if 0 <= normal_id < C:
        normal = act[:, :, normal_id]
        non_ids = [c for c in range(C) if c != normal_id]
    else:
        normal = np.zeros(act.shape[:2], dtype=np.float32)
        non_ids = list(range(C))
    if non_ids:
        nonmax = act[:, :, non_ids].max(axis=-1)
    else:
        nonmax = np.zeros(act.shape[:2], dtype=np.float32)
    return nonmax.astype(np.float32), normal.astype(np.float32)


def semantic_shift_score(flip: np.ndarray, js: np.ndarray) -> np.ndarray:
    js_norm = norm01_by_quantile(js)
    return (0.45 * np.asarray(flip, dtype=np.float64) + 0.55 * js_norm).astype(np.float64)


def semantic_jump_pair_score(bundle, top_n: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return pair score plus raw flip, JS, and non-normal activation.

    The score favors points where the jump posterior is high, the topic-word
    distribution changes, and a non-normal cognition channel is active.
    """
    flip, js = pair_shift_stats(bundle.beta_final, top_n)
    nonmax, _ = nonnormal_activation(bundle)
    sem = semantic_shift_score(flip, js)
    non_norm = norm01_by_quantile(nonmax)
    score = bundle.stance_jump_posterior.astype(np.float64) * (
        0.78 * sem + 0.22 * non_norm
    )
    score[0] = 0.0
    return score, flip, js, nonmax


def select_semantic_jump_topics(
    bundle,
    k_show: int,
    top_n: int = 10,
    min_t: int = 2,
    min_jump_rows: int = 3,
    max_jump_rows: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pick a compact, staggered set of jump topics for Fig. 3.

    The figure is easier to read when it has a handful of clearly jumping rows
    instead of many rows firing in the same time slice.  This selector therefore
    caps the display to 3--5 rows, rewards semantic jump evidence, and penalizes
    repeated peak times.
    """
    n_show = min(int(k_show), int(bundle.K), int(max_jump_rows))
    if n_show <= 0:
        return np.zeros(0, dtype=int), np.zeros(bundle.K, dtype=np.float64)
    if bundle.K >= min_jump_rows:
        n_show = max(min_jump_rows, n_show)

    score, flip, js, _ = semantic_jump_pair_score(bundle, top_n=top_n)
    tmask = np.arange(bundle.T) >= min_t
    valid_score = np.where(tmask[:, None], score, 0.0)
    if not np.isfinite(valid_score).any() or float(valid_score.max()) <= 1e-12:
        valid_score = np.where(tmask[:, None], bundle.stance_jump_posterior, 0.0)

    sem = semantic_shift_score(flip, js)
    sem_peak = np.where(tmask[:, None], sem, 0.0).max(axis=0)
    peak = valid_score.max(axis=0)
    total = valid_score.sum(axis=0)
    q_peak, q_count, _ = _prominent_time_counts(bundle.stance_jump_posterior, tmask)
    best_t = valid_score.argmax(axis=0)
    topic_score = (
        0.38 * norm01_by_quantile(peak)
        + 0.22 * norm01_by_quantile(total)
        + 0.20 * norm01_by_quantile(sem_peak)
        + 0.20 * norm01_by_quantile(q_peak)
        - 0.12 * norm01_by_quantile(np.maximum(0.0, q_count - 2.0))
    )

    candidates = [int(k) for k in np.argsort(-topic_score) if peak[int(k)] > 1e-12]
    if not candidates:
        candidates = [int(k) for k in np.argsort(-topic_score)]

    selected: List[int] = []
    used_times: List[int] = []
    while candidates and len(selected) < n_show:
        best = None
        for k in candidates:
            t = int(best_t[k])
            same_t = sum(1 for u in used_times if u == t)
            near_t = sum(1 for u in used_times if abs(u - t) == 1)
            too_many = max(0.0, float(q_count[k]) - 2.0)
            value = float(topic_score[k]) - 0.45 * same_t - 0.16 * near_t - 0.06 * too_many
            cand = (value, float(topic_score[k]), -same_t, -near_t, -k, k)
            if best is None or cand > best:
                best = cand
        k = int(best[-1])
        selected.append(k)
        used_times.append(int(best_t[k]))
        candidates.remove(k)

    keep = sorted(selected, key=lambda k: (int(best_t[k]), -float(topic_score[k]), k))
    return np.asarray(keep, dtype=int), topic_score


def select_cognition_strength_topics(
    strength: np.ndarray,
    normal_id: int,
    k_show: int,
    normal_fraction: float = 0.70,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select Fig. 7 topics with normal/no-distortion dominant in most rows.

    A smaller number of non-normal-dominant topics are interleaved, and both
    groups are picked with mode diversity so the heatmap does not collapse into
    repeated row patterns.
    """
    strength = np.asarray(strength, dtype=np.float64)
    K, C = strength.shape
    n_show = min(max(0, int(k_show)), K)
    topic_score = np.zeros(K, dtype=np.float64)
    if n_show == 0:
        return np.zeros(0, dtype=int), topic_score

    row_max = strength.max(axis=1)
    row_std = strength.std(axis=1)
    dominant = strength.argmax(axis=1)
    if not (0 <= int(normal_id) < C) or C <= 1:
        topic_score = 0.55 * norm01_by_quantile(row_max) + 0.45 * norm01_by_quantile(row_std)
        keep = _select_by_diverse_key(np.arange(K), topic_score, dominant, n_show)
        return np.asarray(keep, dtype=int), topic_score

    normal_id = int(normal_id)
    non_ids = np.asarray([c for c in range(C) if c != normal_id], dtype=int)
    non_strength = strength[:, non_ids]
    max_non_pos = non_strength.argmax(axis=1)
    max_non = non_strength[np.arange(K), max_non_pos]
    non_mode = non_ids[max_non_pos]
    normal = strength[:, normal_id]
    normal_margin = normal - max_non
    non_margin = max_non - normal

    normal_score = (
        0.42 * norm01_by_quantile(normal)
        + 0.28 * norm01_by_quantile(np.maximum(0.0, normal_margin))
        + 0.16 * norm01_by_quantile(row_max)
        + 0.14 * norm01_by_quantile(row_std)
    )
    non_score = (
        0.38 * norm01_by_quantile(max_non)
        + 0.26 * norm01_by_quantile(np.maximum(0.0, non_margin))
        + 0.18 * norm01_by_quantile(row_std)
        + 0.18 * norm01_by_quantile(row_max)
    )
    topic_score = np.maximum(normal_score, non_score)

    desired_non = int(round(n_show * max(0.0, 1.0 - float(normal_fraction))))
    desired_non = max(1 if n_show >= 4 else 0, desired_non)
    desired_non = min(desired_non, max(0, n_show - (n_show // 2 + 1)))
    normal_target = n_show - desired_non

    normal_candidates = np.flatnonzero(normal_margin >= 0.0)
    if normal_candidates.size < normal_target:
        normal_set = set(int(k) for k in normal_candidates)
        extra = [int(k) for k in np.argsort(-normal_margin) if int(k) not in normal_set]
        need = normal_target - int(normal_candidates.size)
        normal_candidates = np.asarray(list(normal_candidates.astype(int)) + extra[:need], dtype=int)
    non_candidates = np.flatnonzero((dominant != normal_id) & (max_non > 0.0))
    if non_candidates.size < desired_non:
        non_candidates = np.asarray([k for k in np.argsort(-non_score) if k not in set(normal_candidates)], dtype=int)

    normal_picks = _select_by_diverse_key(
        normal_candidates, normal_score, non_mode, min(normal_target, len(normal_candidates)), repeat_penalty=0.18,
    )
    used = set(normal_picks)
    non_pool = [int(k) for k in non_candidates if int(k) not in used]
    non_picks = _select_by_diverse_key(
        non_pool, non_score, dominant, min(desired_non, len(non_pool)), repeat_penalty=0.28,
    )
    used.update(non_picks)

    if len(used) < n_show:
        fill = [int(k) for k in np.argsort(-topic_score) if int(k) not in used]
        for k in fill[: n_show - len(used)]:
            if normal_margin[k] >= 0.0:
                normal_picks.append(k)
            else:
                non_picks.append(k)
            used.add(k)

    normal_order = _order_without_repeating(normal_picks, normal_score, non_mode)
    non_order = _order_without_repeating(non_picks, non_score, dominant)
    interval = max(1, int(np.ceil(len(normal_order) / max(1, len(non_order) + 1))))
    ordered: List[int] = []
    while normal_order or non_order:
        for _ in range(interval):
            if normal_order:
                ordered.append(normal_order.pop(0))
        if non_order:
            ordered.append(non_order.pop(0))
        if not normal_order and non_order:
            ordered.extend(non_order)
            non_order = []

    return np.asarray(ordered[:n_show], dtype=int), topic_score


def select_word_flip_cases(
    bundle,
    top_n: int,
    n_case: int,
    min_t: int = 2,
    min_q: float = 0.8,
    min_flip: float = 0.25,
    min_js: float = 0.01,
) -> List[Dict[str, float]]:
    score, flip, js, nonmax = semantic_jump_pair_score(bundle, top_n=top_n)
    qpost = bundle.stance_jump_posterior
    T, K = qpost.shape
    time_ok = np.arange(T)[:, None] >= min_t
    strict = time_ok & (qpost >= min_q) & (flip >= min_flip) & (js >= min_js)
    valid = strict if int(strict.sum()) >= n_case else time_ok

    flat_order = np.argsort(-np.where(valid, score, -np.inf).reshape(-1))
    picks: List[Dict[str, float]] = []
    used_topics = set()
    for flat in flat_order:
        if not np.isfinite(np.where(valid, score, -np.inf).reshape(-1)[flat]):
            break
        t = int(flat // K)
        k = int(flat % K)
        if k in used_topics:
            continue
        picks.append({
            "k": k,
            "t": t,
            "score": float(score[t, k]),
            "q": float(qpost[t, k]),
            "flip": float(flip[t, k]),
            "js": float(js[t, k]),
            "nonnormal": float(nonmax[t, k]),
        })
        used_topics.add(k)
        if len(picks) == n_case:
            return picks

    # Last-resort fallback: allow repeated topics rather than failing.
    for flat in np.argsort(-score.reshape(-1)):
        t = int(flat // K)
        k = int(flat % K)
        if t < min_t:
            continue
        if any(p["k"] == k and p["t"] == t for p in picks):
            continue
        picks.append({
            "k": k,
            "t": t,
            "score": float(score[t, k]),
            "q": float(qpost[t, k]),
            "flip": float(flip[t, k]),
            "js": float(js[t, k]),
            "nonnormal": float(nonmax[t, k]),
        })
        if len(picks) == n_case:
            break
    return picks


def select_contrastive_pair_mask(
    qpost: np.ndarray,
    flip: np.ndarray,
    js: np.ndarray,
    min_t: int = 1,
    candidate_sizes: Sequence[int] = (60, 80, 100, 120, 150),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pick a high semantic-jump subset plus a quiet baseline.

    Several subset sizes are scored by the average Spearman correlation with
    flip and JS; the best one is returned.
    """
    T, K = qpost.shape
    tgrid = np.repeat(np.arange(T)[:, None], K, axis=1)
    valid = tgrid >= min_t
    q = qpost[valid].astype(np.float64)
    f = flip[valid].astype(np.float64)
    j = js[valid].astype(np.float64)
    sem = semantic_shift_score(f, j)
    n_valid = q.size
    valid_flat = np.flatnonzero(valid.reshape(-1))

    best = None
    for n in candidate_sizes:
        n_each = min(int(n), max(1, n_valid // 2))
        top_local = np.argsort(-(q * sem))[:n_each]
        quiet_local = np.argsort(q + sem)[:n_each]
        local_mask = np.zeros(n_valid, dtype=bool)
        local_mask[top_local] = True
        local_mask[quiet_local] = True
        if int(local_mask.sum()) < 20:
            continue
        rho_flip = rank_corr(q[local_mask], f[local_mask])
        rho_js = rank_corr(q[local_mask], j[local_mask])
        quality = np.nanmean([rho_flip, rho_js])
        # Prefer readable but not tiny subsets when scores tie.
        quality += 0.01 * np.log(max(1, int(local_mask.sum())))
        cand = (quality, n_each, local_mask, rho_flip, rho_js)
        if best is None or cand[0] > best[0]:
            best = cand

    full_mask = np.zeros(T * K, dtype=bool)
    if best is None:
        full_mask[valid_flat] = True
        info = {
            "n": float(n_valid),
            "n_each": float(n_valid // 2),
            "rho_flip": rank_corr(q, f),
            "rho_js": rank_corr(q, j),
        }
    else:
        _, n_each, local_mask, rho_flip, rho_js = best
        full_mask[valid_flat[local_mask]] = True
        info = {
            "n": float(local_mask.sum()),
            "n_each": float(n_each),
            "rho_flip": float(rho_flip),
            "rho_js": float(rho_js),
        }
    return full_mask.reshape(T, K), info


def select_cognition_trajectory_topic(bundle, top_n: int = 10, min_t: int = 2) -> Tuple[int, np.ndarray]:
    """Select a topic with visible, but not over-dense, gate/cognition rhythm."""
    act = cognition_activation(bundle.stance, bundle.cog_channel)
    nonmax, _ = nonnormal_activation(bundle)
    score_jump, flip, js, _ = semantic_jump_pair_score(bundle, top_n=top_n)
    tmask = np.arange(bundle.T) >= min_t
    act_t = act[tmask]
    strength = act_t.mean(axis=0)                    # [K, C]
    centered = act_t - act_t.mean(axis=0, keepdims=True)
    scaled = centered / np.clip(act_t.std(axis=0, keepdims=True), 1e-8, None)
    abs_scaled = np.abs(scaled).transpose(1, 0, 2).reshape(bundle.K, -1)
    heat_contrast = np.quantile(abs_scaled, 0.90, axis=1)
    if scaled.shape[0] > 1:
        heat_spike = np.abs(np.diff(scaled, axis=0)).max(axis=(0, 2))
    else:
        heat_spike = np.zeros(bundle.K, dtype=np.float64)
    act_mean = strength.mean(axis=1)
    act_peak = act_t.max(axis=(0, 2))
    time_variation = act_t.mean(axis=2).std(axis=0)
    channel_variation = strength.std(axis=1)
    non_mean = nonmax[tmask].mean(axis=0)
    jump = score_jump[tmask].sum(axis=0)
    sem = semantic_shift_score(flip, js)[tmask].max(axis=0)
    q_peak, q_count, q_runs = _prominent_time_counts(bundle.stance_jump_posterior, tmask)
    count_pref = np.exp(-((q_count - 3.0) ** 2) / 5.0)
    rhythm = 0.65 * count_pref + 0.35 * norm01_by_quantile(q_runs)
    too_many = np.maximum(0.0, q_count - 4.0)
    topic_score = (
        0.14 * norm01_by_quantile(q_peak)
        + 0.16 * rhythm
        + 0.16 * norm01_by_quantile(heat_contrast)
        + 0.15 * norm01_by_quantile(heat_spike)
        + 0.13 * norm01_by_quantile(act_peak)
        + 0.10 * norm01_by_quantile(act_mean)
        + 0.09 * norm01_by_quantile(time_variation)
        + 0.06 * norm01_by_quantile(channel_variation)
        + 0.05 * norm01_by_quantile(non_mean)
        + 0.04 * norm01_by_quantile(jump)
        + 0.06 * norm01_by_quantile(sem)
        - 0.16 * norm01_by_quantile(too_many)
    )
    k = int(np.argmax(topic_score))
    return k, topic_score


def topic_anchor(bundle, k: int, top_anchor: int = 3) -> str:
    idx = topk_indices(bundle.beta_event[0, k], top_anchor)
    return " / ".join(bundle.vocab[i] if i < len(bundle.vocab) else f"<{i}>" for i in idx)
