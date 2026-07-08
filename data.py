#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from torch.utils.data import DataLoader, Dataset, Subset

from utils import load_json, safe_literal_eval

EMPTY_TOKEN = "<EMPTY>"
_num_pat = re.compile(r"^\d+$")


@dataclass
class MiniBatch:
    bow: Optional[torch.Tensor] = None
    recon_bow: Optional[torch.Tensor] = None
    raw_bow: Optional[torch.Tensor] = None
    doc_embedding: Optional[torch.Tensor] = None
    doc_target: Optional[torch.Tensor] = None
    target_conf: Optional[torch.Tensor] = None
    target_valid: Optional[torch.Tensor] = None
    time_idx: Optional[torch.Tensor] = None
    hard_label: Optional[torch.Tensor] = None
    doc_id: Optional[torch.Tensor] = None

    def to(self, device: torch.device, non_blocking: bool = False) -> "MiniBatch":
        kwargs = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kwargs[f.name] = v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v
        return MiniBatch(**kwargs)


@dataclass
class JointDataBundle:
    dataset: Dataset
    df: pd.DataFrame
    vocab: List[str]
    vectorizer: CountVectorizer
    num_time_steps: int
    label_meta: Dict[str, object]
    used_label_dim: int
    embedding_weights: torch.Tensor
    corpora_seq: torch.Tensor
    time_cognition_prob_seq: torch.Tensor
    time_cognition_counts_seq: torch.Tensor
    hard_label_ids: torch.Tensor
    embedding_hit_mask: Optional[torch.Tensor] = None
    raw_bows: Optional[torch.Tensor] = None
    doc_embeddings: Optional[torch.Tensor] = None
    doc_encoder_type: str = "bow"
    sbert_meta: Optional[Dict[str, object]] = None


@dataclass
class JointTrainingData:
    bundle: JointDataBundle
    train_dataset: object
    eval_dataset: object
    train_loader: object
    eval_loader: object
    train_indices: List[int]
    eval_indices: List[int]


def safe_read_csv(csv_path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(csv_path, lineterminator="\n")
    except Exception as exc:
        print(f"[Warn] pandas C engine failed ({exc}); falling back to python engine and skipping malformed lines.")
        return pd.read_csv(csv_path, engine="python", on_bad_lines="skip")


def ensure_continuous_time(df: pd.DataFrame, time_col: str = "time") -> Tuple[pd.DataFrame, int]:
    if time_col not in df.columns:
        raise ValueError(f"CSV must contain column {time_col!r}.")
    t = df[time_col].astype(int)
    tmin, tmax = int(t.min()), int(t.max())
    uniq = sorted(set(t.tolist()))
    if uniq != list(range(tmin, tmax + 1)):
        raise ValueError(f"`{time_col}` must be continuous. Got min={tmin}, max={tmax}, unique={uniq[:10]}...")
    out = df.copy()
    out["time_idx"] = t - tmin
    return out, int(out["time_idx"].max() + 1)


def build_label_meta(label2id_path: str) -> Dict[str, object]:
    obj = load_json(label2id_path) if label2id_path and os.path.exists(label2id_path) else None
    if isinstance(obj, dict):
        label2id = {str(k): int(v) for k, v in obj.items()}
        id2label = {int(v): str(k) for k, v in label2id.items()}
        C = max(id2label) + 1 if id2label else 0
        names = [id2label.get(i, f"label_{i}") for i in range(C)]
    elif isinstance(obj, list):
        names = [str(x) for x in obj]
        label2id = {name: i for i, name in enumerate(names)}
    else:
        names = []
        label2id = {}
    return {
        "label2id": label2id,
        "id2label": {i: name for i, name in enumerate(names)},
        "label_names": names,
        "used_label_dim": len(names),
        "original_label_dim": len(names),
    }




def infer_no_distortion_label_id(label_meta: Dict[str, object], fallback: int = 0) -> int:
    """Infer the normal/no-distortion label id from label names when possible."""
    id2label = {int(k): str(v).lower() for k, v in dict(label_meta.get("id2label", {})).items()}
    aliases = (
        "No cognitive distortion",
        "无",
    )
    for idx, name in id2label.items():
        compact = name.replace("-", "_").replace(" ", "_")
        if any(alias in name or alias in compact for alias in aliases):
            return int(idx)
    return int(fallback)


def _is_missing_cell(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    s = str(value).strip()
    return not s or s.lower() in {"nan", "none", "null", "[]"}


def _split_label_cell(value: Any) -> List[str]:
    if _is_missing_cell(value):
        return []
    obj = safe_literal_eval(value)
    if isinstance(obj, (list, tuple, set)):
        return [str(x).strip() for x in obj if str(x).strip()]
    s = str(value).strip()
    if "|" in s:
        parts = s.split("|")
    elif "，" in s:
        parts = s.split("，")
    elif "," in s and not re.fullmatch(r"[-+0-9eE.,\s]+", s):
        parts = s.split(",")
    else:
        parts = [s]
    return [p.strip().strip("\"'") for p in parts if p.strip().strip("\"'")]


def _split_id_cell(value: Any) -> List[int]:
    if _is_missing_cell(value):
        return []
    obj = safe_literal_eval(value)
    raw_items = list(obj) if isinstance(obj, (list, tuple, set, np.ndarray)) else None
    if raw_items is None:
        s = str(value).strip()
        raw_items = s.split("|") if "|" in s else (s.strip("[]").split(",") if "," in s else [s])
    ids = []
    for item in raw_items:
        try:
            ids.append(int(str(item).strip()))
        except Exception:
            continue
    return ids


def _safe_label_name(label: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(label).strip().lower()).strip("_") or "label"


def _refresh_label_meta_from_names(label_meta: Dict[str, object], names: Sequence[str]) -> None:
    names = [str(x) for x in names]
    label_meta["label2id"] = {name: i for i, name in enumerate(names)}
    label_meta["id2label"] = {i: name for i, name in enumerate(names)}
    label_meta["label_names"] = names
    label_meta["used_label_dim"] = len(names)
    label_meta["original_label_dim"] = len(names)


def _ensure_label_meta_from_labeled_csv(df: pd.DataFrame, label_meta: Dict[str, object]) -> None:
    if int(label_meta.get("used_label_dim", 0) or 0) > 0:
        return
    names: List[str] = []
    seen = set()
    for col in ["pred_labels", "pred_label"]:
        if col not in df.columns:
            continue
        for value in df[col].tolist():
            for label in _split_label_cell(value):
                if label not in seen:
                    seen.add(label)
                    names.append(label)
    if names:
        _refresh_label_meta_from_names(label_meta, names)


def _ids_from_label_columns(row: pd.Series, label_meta: Dict[str, object]) -> List[int]:
    label2id = {str(k): int(v) for k, v in dict(label_meta.get("label2id", {})).items()}
    id2label = {int(k): str(v) for k, v in dict(label_meta.get("id2label", {})).items()}
    C = int(label_meta.get("used_label_dim", 0) or 0)
    ids: List[int] = []
    saw_label_text = False
    for col in ["pred_labels", "pred_label"]:
        if col not in row.index:
            continue
        for label in _split_label_cell(row.get(col)):
            saw_label_text = True
            if label in label2id:
                idx = int(label2id[label])
                if 0 <= idx < C and idx not in ids:
                    ids.append(idx)
    if not saw_label_text:
        for col in ["pred_ids", "pred_id"]:
            if col not in row.index:
                continue
            for idx in _split_id_cell(row.get(col)):
                if 0 <= idx < C and idx not in ids:
                    ids.append(idx)
    if not ids and C > 0:
        for idx in range(C):
            label = id2label.get(idx, f"label_{idx}")
            col = f"is_{_safe_label_name(label)}"
            if col not in row.index:
                continue
            value = row.get(col)
            keep = bool(float(value) > 0.5) if isinstance(value, (int, float, np.integer, np.floating)) else str(value).strip().lower() in {"1", "true", "yes", "y"}
            if keep:
                ids.append(idx)
    return ids


def _single_pred_id_from_row(row: pd.Series, C: int) -> Optional[int]:
    for col in ["pred_id", "pred_ids"]:
        if col not in row.index:
            continue
        ids = [idx for idx in _split_id_cell(row.get(col)) if 0 <= int(idx) < int(C)]
        if ids:
            return int(ids[0])
    return None


def _infer_label_dim_from_pred_ids(df: pd.DataFrame) -> int:
    max_id = -1
    for col in ["pred_id", "pred_ids"]:
        if col not in df.columns:
            continue
        for value in df[col].tolist():
            for idx in _split_id_cell(value):
                if int(idx) >= 0:
                    max_id = max(max_id, int(idx))
    return max_id + 1 if max_id >= 0 else 0


def _infer_label_dim_from_distortion_labels(df: pd.DataFrame) -> int:
    if "distortion_labels" not in df.columns:
        return 0
    for value in df["distortion_labels"].tolist():
        obj = safe_literal_eval(value)
        if obj is not None:
            try:
                return int(np.asarray(obj, dtype=np.float32).reshape(-1).shape[0])
            except Exception:
                continue
    return 0


def _parse_probability_vector(value: Any, C: int) -> Optional[np.ndarray]:
    obj = safe_literal_eval(value)
    try:
        arr = np.asarray(obj, dtype=np.float32).reshape(-1) if obj is not None else None
    except Exception:
        arr = None
    if arr is None or arr.size < C or not np.isfinite(arr[:C]).all():
        return None
    arr = np.nan_to_num(arr[:C], nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0).astype(np.float32)
    ssum = float(arr.sum())
    return None if ssum <= 1e-8 else arr / ssum


def parse_distortion_labels(df: pd.DataFrame, label_meta: Dict[str, object]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not any(col in df.columns for col in ["pred_label", "pred_labels", "pred_id", "pred_ids", "distortion_labels"]):
        raise ValueError("CSV must contain cognition-label columns: pred_label/pred_labels/pred_id/pred_ids/distortion_labels.")
    _ensure_label_meta_from_labeled_csv(df, label_meta)
    C = int(label_meta.get("used_label_dim", 0) or 0)
    if C <= 0:
        C = _infer_label_dim_from_pred_ids(df)
        if C > 0:
            _refresh_label_meta_from_names(label_meta, [f"label_{i}" for i in range(C)])
    if C <= 0:
        C = _infer_label_dim_from_distortion_labels(df)
        _refresh_label_meta_from_names(label_meta, [f"label_{i}" for i in range(C)])
    if C <= 0:
        raise ValueError("Unable to infer cognition label dimension.")

    targets, confs, valids = [], [], []
    direct_rows = prob_rows = 0
    for _, row in df.iterrows():
        pred_id = _single_pred_id_from_row(row, C)
        if pred_id is not None:
            arr = np.zeros(C, dtype=np.float32)
            arr[int(pred_id)] = 1.0
            targets.append(arr)
            confs.append(1.0)
            valids.append(1.0)
            direct_rows += 1
            continue
        ids = _ids_from_label_columns(row, label_meta)
        if ids:
            arr = np.zeros(C, dtype=np.float32)
            arr[ids] = 1.0
            arr = arr / max(float(arr.sum()), 1e-8)
            targets.append(arr)
            confs.append(1.0)
            valids.append(1.0)
            direct_rows += 1
            continue
        arr = _parse_probability_vector(row.get("distortion_labels") if "distortion_labels" in row.index else None, C)
        if arr is not None:
            targets.append(arr)
            confs.append(float(arr.max()))
            valids.append(1.0)
            prob_rows += 1
        else:
            targets.append(np.zeros(C, dtype=np.float32))
            confs.append(0.0)
            valids.append(0.0)
    doc_targets = torch.from_numpy(np.stack(targets)).float()
    target_conf = torch.tensor(confs, dtype=torch.float32)
    target_valid = torch.tensor(valids, dtype=torch.float32)
    valid_ratio = float(target_valid.mean().item()) if target_valid.numel() else 0.0
    print(f"[CognitionLabels] direct={direct_rows} prob_vector={prob_rows} C={C} valid={valid_ratio:.2%}")
    if valid_ratio < 0.01:
        raise ValueError("Cognition label parsing failed: valid_ratio < 1%.")
    return doc_targets, target_conf, target_valid


def apply_cognition_label_control(
    doc_targets: torch.Tensor,
    target_conf: torch.Tensor,
    target_valid: torch.Tensor,
    mode: str = "none",
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply random/shuffled cognition-label negative controls before training."""
    mode = str(mode or "none").lower().strip()
    if mode in {"", "none", "off", "false"}:
        return doc_targets, target_conf, target_valid
    if mode not in {"shuffle", "random"}:
        raise ValueError("cognition_label_control must be one of: none, shuffle, random.")

    out_targets = doc_targets.clone()
    out_conf = target_conf.clone()
    out_valid = target_valid.clone()
    valid_idx = torch.where(out_valid > 0.5)[0]
    if int(valid_idx.numel()) == 0:
        print(f"[CognitionLabelControl] mode={mode} skipped: no valid labels")
        return out_targets, out_conf, out_valid

    g = torch.Generator().manual_seed(int(seed))
    if mode == "shuffle":
        if int(valid_idx.numel()) > 1:
            perm = valid_idx[torch.randperm(int(valid_idx.numel()), generator=g)]
            out_targets[valid_idx] = doc_targets[perm]
            out_conf[valid_idx] = target_conf[perm]
        print(f"[CognitionLabelControl] mode=shuffle valid_docs={int(valid_idx.numel())} seed={int(seed)}")
        return out_targets, out_conf, out_valid

    C = int(doc_targets.size(1))
    hard = doc_targets[valid_idx].argmax(dim=1)
    probs = torch.bincount(hard.clamp(0, C - 1), minlength=C).float()
    if float(probs.sum().item()) <= 1e-8:
        probs.fill_(1.0 / float(max(1, C)))
    else:
        probs = probs / probs.sum().clamp_min(1e-8)
    sampled = torch.multinomial(probs, int(valid_idx.numel()), replacement=True, generator=g)
    out_targets[valid_idx] = torch.zeros_like(out_targets[valid_idx])
    out_targets[valid_idx, sampled] = 1.0
    out_conf[valid_idx] = 1.0
    print(f"[CognitionLabelControl] mode=random valid_docs={int(valid_idx.numel())} seed={int(seed)}")
    return out_targets, out_conf, out_valid


def load_stopwords(stopwords_path: Optional[str]) -> set:
    sw = set()
    if stopwords_path and os.path.exists(stopwords_path):
        with open(stopwords_path, "r", encoding="utf-8") as f:
            for line in f:
                w = line.strip()
                if w:
                    sw.add(w)
    return sw


def clean_token_string(s: str, stopwords: set) -> str:
    toks = []
    for w in str(s).split():
        w = w.strip()
        if not w or w in stopwords or _num_pat.match(w):
            continue
        toks.append(w)
    return " ".join(toks) if toks else EMPTY_TOKEN


def build_bow_features(df: pd.DataFrame, max_vocab: int, min_df: int, max_df: float, stopwords_path: Optional[str]) -> Tuple[pd.DataFrame, torch.Tensor, CountVectorizer, List[str]]:
    if "tokens_str" not in df.columns:
        raise ValueError("CSV must contain `tokens_str`.")
    stopwords = load_stopwords(stopwords_path)
    out = df.copy()
    out["clean_tokens_str"] = out["tokens_str"].fillna("").astype(str).map(lambda s: clean_token_string(s, stopwords))
    vectorizer = CountVectorizer(max_features=int(max_vocab), min_df=int(min_df), max_df=float(max_df), token_pattern=r"(?u)\b\w+\b")
    mat = vectorizer.fit_transform(out["clean_tokens_str"].tolist())
    vocab = vectorizer.get_feature_names_out().tolist()
    bows = torch.from_numpy(mat.toarray()).float()
    return out, bows, vectorizer, vocab


def load_pretrained_embeddings(vocab: Sequence[str], embedding_path: str, seed: int = 42, std: float = 0.01, return_hit_mask: bool = False):
    rng = np.random.default_rng(int(seed))
    vectors: Dict[str, np.ndarray] = {}
    dim = None
    if embedding_path and os.path.exists(embedding_path):
        print(f"[Embeddings] loading: {embedding_path}")
        with open(embedding_path, "r", encoding="utf-8", errors="ignore") as f:
            first = f.readline().strip().split()
            if len(first) == 2 and first[0].isdigit() and first[1].isdigit():
                dim = int(first[1])
            elif len(first) > 2:
                dim = len(first) - 1
                vectors[first[0]] = np.asarray(first[1:], dtype=np.float32)
            for line in f:
                parts = line.rstrip().split()
                if len(parts) <= 2:
                    continue
                if dim is None:
                    dim = len(parts) - 1
                if len(parts) != dim + 1:
                    continue
                try:
                    vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
                except Exception:
                    continue
    if dim is None:
        dim = 300
        print(f"[Warn] No usable pretrained embeddings found; using random dim={dim}.")
    weights = rng.normal(0.0, std, size=(len(vocab), dim)).astype(np.float32)
    hit_mask = np.zeros(len(vocab), dtype=np.bool_)
    hit = 0
    for i, w in enumerate(vocab):
        vec = vectors.get(w)
        if vec is not None and vec.size == dim:
            weights[i] = vec
            hit_mask[i] = True
            hit += 1
    print(f"[Embeddings] dim={dim} hit={hit}/{len(vocab)}")
    weights_t = torch.tensor(weights, dtype=torch.float32)
    hit_mask_t = torch.tensor(hit_mask, dtype=torch.bool)
    return (weights_t, hit_mask_t) if return_hit_mask else weights_t


def _sanitize_cache_component(x: str) -> str:
    x = str(x or "").strip()
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", x.replace(os.sep, "_")) if x else "none"


def _resolve_sbert_cache_path(csv_path: str, sbert_model_name: str, cache_dir: str, explicit_cache_path: Optional[str] = None) -> str:
    if explicit_cache_path:
        return explicit_cache_path
    os.makedirs(cache_dir or "cache", exist_ok=True)
    data_name = os.path.splitext(os.path.basename(str(csv_path)))[0]
    model_key = _sanitize_cache_component(str(sbert_model_name))
    preferred = os.path.join(cache_dir or "cache", f"{data_name}_{model_key}_embeddings.pt")
    if os.path.exists(preferred):
        return preferred
    model_base = os.path.basename(str(sbert_model_name).rstrip("/")) or str(sbert_model_name)
    for pat in [os.path.join(cache_dir or "cache", f"{data_name}*{model_base}*embeddings.pt")]:
        hits = sorted(glob.glob(pat), key=lambda q: os.path.getmtime(q), reverse=True)
        if hits:
            return hits[0]
    return preferred


def _extract_embedding_tensor(obj: Any) -> torch.Tensor:
    if torch.is_tensor(obj):
        return obj.float()
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).float()
    if isinstance(obj, dict):
        for key in ["embeddings", "sentence_embeddings", "sbert_embeddings", "doc_embeddings", "features"]:
            if key in obj:
                return _extract_embedding_tensor(obj[key])
    if isinstance(obj, (list, tuple)):
        return torch.as_tensor(obj, dtype=torch.float32)
    raise ValueError("Cannot extract sentence embedding tensor from cache object.")


def load_or_build_sentence_embeddings(df: pd.DataFrame, csv_path: str, sbert_model_name: str, cache_dir: str = "cache", cache_path: Optional[str] = None, text_col: str = "tokens_str", batch_size: int = 128, device: Optional[str] = None) -> Tuple[torch.Tensor, Dict[str, object]]:
    resolved = _resolve_sbert_cache_path(csv_path, sbert_model_name, cache_dir, cache_path)
    if os.path.exists(resolved):
        obj = torch.load(resolved, map_location="cpu")
        emb = _extract_embedding_tensor(obj).float()
        if emb.dim() != 2 or int(emb.size(0)) != len(df):
            raise ValueError(f"Sentence embedding cache shape mismatch: got {tuple(emb.shape)}, expected N={len(df)}")
        meta = {"source": "cache", "path": resolved, "model": str(sbert_model_name), "dim": int(emb.size(1)), "text_col": str(text_col)}
        print(f"[SBERT] loaded cache {resolved} shape={tuple(emb.shape)}")
        return emb.contiguous(), meta
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"Sentence embeddings requested but no valid cache found at {resolved}; sentence_transformers unavailable: {exc}")
    col = str(text_col) if str(text_col) in df.columns else ("clean_tokens_str" if "clean_tokens_str" in df.columns else "tokens_str")
    texts = df[col].fillna("").astype(str).tolist()
    model = SentenceTransformer(str(sbert_model_name), device=device)
    emb_np = model.encode(texts, batch_size=int(batch_size), show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=False)
    emb = torch.from_numpy(np.asarray(emb_np, dtype=np.float32)).float()
    os.makedirs(os.path.dirname(resolved) or ".", exist_ok=True)
    torch.save({"embeddings": emb, "model_name": str(sbert_model_name), "text_col": col, "N": len(df)}, resolved)
    meta = {"source": "computed", "path": resolved, "model": str(sbert_model_name), "dim": int(emb.size(1)), "text_col": col}
    return emb.contiguous(), meta


def aggregate_time_bow(bows: torch.Tensor, times: torch.Tensor, T: int) -> torch.Tensor:
    V = int(bows.size(1))
    eps = 1e-8
    seq = torch.zeros(1, int(T), V, dtype=torch.float32)
    uniform = torch.ones(V, dtype=torch.float32) / max(1, V)
    for t in range(int(T)):
        m = times == t
        if bool(m.any()):
            s = bows[m].sum(dim=0).float()
            seq[0, t] = s / (s.sum() + eps)
        else:
            seq[0, t] = uniform
    return seq


def build_hard_cognition(doc_targets: torch.Tensor, target_valid: torch.Tensor, times: torch.Tensor, T: int, dirichlet_strength: float = 32.0, min_confidence: float = 0.0, no_distortion_label_id: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = int(doc_targets.size(1))
    conf, hard = doc_targets.max(dim=1)
    valid = (target_valid > 0.5) & (conf >= float(min_confidence))
    hard_ids = torch.where(valid, hard.long(), torch.full_like(hard.long(), -1))
    counts = torch.zeros(1, int(T), C, dtype=torch.float32)
    probs = torch.zeros(1, int(T), C, dtype=torch.float32)
    prior = doc_targets[target_valid > 0.5].mean(dim=0) if bool((target_valid > 0.5).any()) else torch.zeros(C)
    if float(prior.sum().item()) <= 1e-8:
        if 0 <= int(no_distortion_label_id) < C:
            prior[int(no_distortion_label_id)] = 1.0
        else:
            prior[:] = 1.0 / max(1, C)
    prior = prior.clamp_min(0.0)
    prior = prior / prior.sum().clamp_min(1e-8)
    for t in range(int(T)):
        m = (times == t) & valid
        if bool(m.any()):
            cnt = torch.bincount(hard_ids[m].clamp_min(0), minlength=C).float()
            counts[0, t] = cnt
            smoothed = cnt + float(dirichlet_strength) * prior
            probs[0, t] = smoothed / smoothed.sum().clamp_min(1e-8)
        else:
            probs[0, t] = prior
    return hard_ids, probs, counts


class CogTopicDataset(Dataset):
    def __init__(self, bows: torch.Tensor, doc_targets: torch.Tensor, target_conf: torch.Tensor, target_valid: torch.Tensor, times: torch.Tensor, hard_label_ids: torch.Tensor, doc_embeddings: Optional[torch.Tensor] = None):
        self.bows = bows.float().contiguous()
        self.doc_targets = doc_targets.float().contiguous()
        self.target_conf = target_conf.float().contiguous()
        self.target_valid = target_valid.float().contiguous()
        self.times = times.long().contiguous()
        self.hard_label_ids = hard_label_ids.long().contiguous()
        self.doc_embeddings = doc_embeddings.float().contiguous() if doc_embeddings is not None else None

    def __len__(self) -> int:
        return int(self.bows.size(0))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "bow": self.bows[idx],
            "recon_bow": self.bows[idx],
            "raw_bow": self.bows[idx],
            "doc_embedding": self.doc_embeddings[idx] if self.doc_embeddings is not None else torch.empty(0, dtype=torch.float32),
            "doc_target": self.doc_targets[idx],
            "target_conf": self.target_conf[idx],
            "target_valid": self.target_valid[idx],
            "time_idx": self.times[idx],
            "hard_label": self.hard_label_ids[idx],
            "doc_id": torch.tensor(idx, dtype=torch.long),
        }

    @staticmethod
    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> MiniBatch:
        def stack(k: str):
            return torch.stack([x[k] for x in batch], dim=0)
        return MiniBatch(
            bow=stack("bow"),
            recon_bow=stack("recon_bow"),
            raw_bow=stack("raw_bow"),
            doc_embedding=stack("doc_embedding") if batch[0]["doc_embedding"].numel() > 0 else None,
            doc_target=stack("doc_target"),
            target_conf=stack("target_conf"),
            target_valid=stack("target_valid"),
            time_idx=stack("time_idx"),
            hard_label=stack("hard_label"),
            doc_id=stack("doc_id"),
        )


def build_dataloader(dataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=int(batch_size), shuffle=bool(shuffle), num_workers=int(num_workers), pin_memory=bool(pin_memory), collate_fn=CogTopicDataset.collate_fn)


def split_indices(N: int, val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    if float(val_ratio) <= 0.0:
        ids = list(range(int(N)))
        return ids, ids
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(int(N), generator=g).tolist()
    n_val = min(max(1, int(round(N * float(val_ratio)))), max(1, N - 1))
    return sorted(perm[n_val:]), sorted(perm[:n_val])


def build_joint_training_data(csv_path: str, label2id_path: str, embedding_path: str, max_vocab: int, min_df: int = 3, max_df: float = 0.2, stopwords_path: Optional[str] = None, hard_cognition_dirichlet_strength: float = 32.0, hard_cognition_min_confidence: float = 0.0, no_distortion_label_id: int = 0, batch_size: int = 512, eval_batch_size: Optional[int] = None, val_ratio: float = 0.0, seed: int = 42, num_workers: int = 0, pin_memory: bool = False, doc_encoder_type: str = "bow", sbert_model_name: str = "", sbert_cache_dir: str = "cache", sbert_cache_path: str = "", sbert_batch_size: int = 128, sbert_device: str = "", sbert_text_col: str = "tokens_str", cognition_label_control: str = "none", cognition_label_control_seed: Optional[int] = None, **unused) -> JointTrainingData:
    df = safe_read_csv(csv_path)
    df, T = ensure_continuous_time(df, "time")
    label_meta = build_label_meta(label2id_path)
    infer_normal_label = int(no_distortion_label_id) < 0
    if infer_normal_label:
        no_distortion_label_id = infer_no_distortion_label_id(label_meta, fallback=0)
    doc_targets, target_conf, target_valid = parse_distortion_labels(df, label_meta)
    label_control_mode = str(cognition_label_control or "none").lower().strip()
    label_control_seed = int(seed if cognition_label_control_seed is None else cognition_label_control_seed)
    doc_targets, target_conf, target_valid = apply_cognition_label_control(
        doc_targets,
        target_conf,
        target_valid,
        mode=label_control_mode,
        seed=label_control_seed,
    )
    if infer_normal_label:
        no_distortion_label_id = infer_no_distortion_label_id(label_meta, fallback=int(no_distortion_label_id))
    label_meta["no_distortion_label_id"] = int(no_distortion_label_id)
    label_meta["cognition_label_control"] = label_control_mode
    label_meta["cognition_label_control_seed"] = label_control_seed
    df, bows, vectorizer, vocab = build_bow_features(df, max_vocab=max_vocab, min_df=min_df, max_df=max_df, stopwords_path=stopwords_path)
    times = torch.from_numpy(df["time_idx"].to_numpy(copy=True)).long()
    embedding_weights, embedding_hit_mask = load_pretrained_embeddings(vocab, embedding_path=embedding_path, seed=seed, return_hit_mask=True)

    doc_encoder_type = str(doc_encoder_type or "bow").lower().strip()
    if doc_encoder_type in {"sentence_bert", "sentence-bert", "contextual"}:
        doc_encoder_type = "sbert"
    if doc_encoder_type not in {"bow", "sbert"}:
        raise ValueError(f"Unsupported doc_encoder_type={doc_encoder_type!r}; use bow or sbert.")
    doc_embeddings = None
    sbert_meta = None
    if doc_encoder_type == "sbert":
        if not str(sbert_model_name).strip() and not str(sbert_cache_path).strip():
            raise ValueError("doc_encoder_type=sbert requires sbert_model_name or sbert_cache_path.")
        doc_embeddings, sbert_meta = load_or_build_sentence_embeddings(df, csv_path, sbert_model_name, sbert_cache_dir, sbert_cache_path or None, sbert_text_col, sbert_batch_size, sbert_device or None)

    corpora_seq = aggregate_time_bow(bows, times, T)
    hard_ids, time_probs, time_counts = build_hard_cognition(doc_targets, target_valid, times, T, hard_cognition_dirichlet_strength, hard_cognition_min_confidence, no_distortion_label_id)
    dataset = CogTopicDataset(bows, doc_targets, target_conf, target_valid, times, hard_ids, doc_embeddings=doc_embeddings)
    train_ids, eval_ids = split_indices(len(dataset), float(val_ratio), int(seed))
    train_dataset = Subset(dataset, train_ids)
    eval_dataset = Subset(dataset, eval_ids)
    train_loader = build_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    eval_loader = build_dataloader(eval_dataset, batch_size=eval_batch_size or batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    print(f"[DataBundle] N={len(df)} T={T} V={len(vocab)} C={int(label_meta['used_label_dim'])} emb_dim={embedding_weights.size(1)} doc_encoder={doc_encoder_type}")
    bundle = JointDataBundle(
        dataset=dataset,
        df=df,
        vocab=vocab,
        vectorizer=vectorizer,
        num_time_steps=T,
        label_meta=label_meta,
        used_label_dim=int(label_meta["used_label_dim"]),
        embedding_weights=embedding_weights,
        corpora_seq=corpora_seq,
        time_cognition_prob_seq=time_probs,
        time_cognition_counts_seq=time_counts,
        hard_label_ids=hard_ids,
        embedding_hit_mask=embedding_hit_mask,
        raw_bows=bows,
        doc_embeddings=doc_embeddings,
        doc_encoder_type=doc_encoder_type,
        sbert_meta=sbert_meta,
    )
    return JointTrainingData(bundle, train_dataset, eval_dataset, train_loader, eval_loader, train_ids, eval_ids)


def build_tokenized_texts(df: pd.DataFrame) -> List[List[str]]:
    col = "clean_tokens_str" if "clean_tokens_str" in df.columns else "tokens_str"
    out = []
    for s in df[col].fillna("").astype(str).tolist():
        toks = [w for w in s.split() if w]
        out.append(toks if toks else [EMPTY_TOKEN])
    return out
