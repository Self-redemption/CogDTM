#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
try:
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
    _HAS_GENSIM = True
    _GENSIM_ERR = ""
except Exception as exc:
    Dictionary = None
    CoherenceModel = None
    _HAS_GENSIM = False
    _GENSIM_ERR = str(exc)

try:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.svm import LinearSVC
    _HAS_SKLEARN = True
    _SKLEARN_ERR = ""
except Exception as exc:
    accuracy_score = None
    f1_score = None
    StratifiedKFold = None
    CountVectorizer = None
    LinearSVC = None
    _HAS_SKLEARN = False
    _SKLEARN_ERR = str(exc)

from data import MiniBatch, aggregate_time_bow, build_bow_features, build_tokenized_texts, ensure_continuous_time, load_or_build_sentence_embeddings, safe_read_csv
from evaluate import save_topics_by_time
from ndftm_model import NDFTMFinal
from utils import parse_mlp_layers


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINTS = (
    "runs/stage4_finetune/last_joint.pt",
    "runs/joint/last_joint.pt",
    "runs/main/last_joint.pt",
    "runs/stage3_stance/last_joint.pt",
    "runs/stage2_route/last_joint.pt",
    "runs/stage1_event/last_joint.pt",
)
TOPN = 10
DELTA = 1
EPS = 1e-12
CV_WINDOW_SIZE = 110


@dataclass
class TopicState:
    name: str
    checkpoint_path: Path
    checkpoint_kind: str
    epoch: Optional[int]
    args: Dict[str, object]
    payload: Dict[str, object]
    beta: torch.Tensor
    vocab: List[str]
    theta: Optional[torch.Tensor] = None
    top_ids: Optional[torch.Tensor] = None
    top_words: Optional[List[List[List[str]]]] = None
    status: str = "ok"


@dataclass
class CorpusBundle:
    df: pd.DataFrame
    texts: List[List[str]]
    dictionary: Dictionary
    vocab: List[str]
    token_to_id: Dict[str, int]
    bows: torch.Tensor
    times: torch.Tensor
    corpora_seq: torch.Tensor
    doc_embeddings: Optional[torch.Tensor]
    num_time_steps: int
    data_path: Path
    vocab_match: bool


@dataclass
class WindowStats:
    total_windows: int
    word_counts: Counter
    pair_counts: Counter


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Re-evaluate CogEvo-DTM dynamic topic metrics with the DSCN_TM metric definitions."
    )
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="checkpoint file to evaluate, or a directory to recursively evaluate matching checkpoints")
    ap.add_argument("--model_root", "--results_root", dest="model_root", type=str, default="",
                    help="optional root to recursively evaluate matching checkpoints")
    ap.add_argument("--checkpoint_pattern", "--last_pattern", dest="checkpoint_pattern", type=str, default="last_joint.pt,best_joint.pt",
                    help="comma/semicolon-separated glob pattern(s) under a checkpoint directory, e.g. last_joint.pt,best_joint.pt or '*last*.pt'")
    ap.add_argument("--out_dir", type=str, default="reeval_out")
    ap.add_argument("--output", type=str, default="",
                    help="Excel output path; defaults to <out_dir>/dynamic_topic_eval.xlsx")
    ap.add_argument("--summary_csv", type=str, default="",
                    help="CSV summary output path; defaults to <out_dir>/summary.csv")
    ap.add_argument("--topn", type=int, default=TOPN)
    ap.add_argument("--delta", type=int, default=DELTA)
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--cv_window_size", type=int, default=CV_WINDOW_SIZE)
    ap.add_argument("--skip_downstream", action="store_true")
    ap.add_argument("--device", type=str, default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--theta_batch_size", type=int, default=512)
    ap.add_argument("--svm_folds", type=int, default=5)
    ap.add_argument("--svm_seed", type=int, default=42)
    ap.add_argument("--svm_max_iter", type=int, default=5000)
    return ap.parse_args()


def load_checkpoint(path: Path) -> Dict[str, object]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def unique_existing_files(paths: Iterable[Path]) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for path in paths:
        if not path.is_file():
            continue
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def available_checkpoints() -> List[Path]:
    preferred: List[Path] = []
    for rel in DEFAULT_CHECKPOINTS:
        preferred.extend((Path(rel), SCRIPT_DIR / rel))
    discovered: List[Path] = []
    seen_roots = set()
    for root in (Path("runs"), SCRIPT_DIR / "runs"):
        if not root.is_dir():
            continue
        key = root.resolve()
        if key in seen_roots:
            continue
        seen_roots.add(key)
        discovered.extend(root.glob("**/last_joint.pt"))
    return unique_existing_files([*preferred, *discovered])


def resolve_checkpoint(checkpoint: Optional[str]) -> Path:
    if checkpoint:
        requested = Path(checkpoint).expanduser()
        candidates = [requested]
        if not requested.is_absolute():
            candidates.append(SCRIPT_DIR / requested)
        existing = unique_existing_files(candidates)
        if existing:
            return existing[0]

        available = available_checkpoints()
        hint = "\n".join(f"  - {p}" for p in available[:20])
        if hint:
            hint = "\nAvailable checkpoints:\n" + hint
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}{hint}")

    available = available_checkpoints()
    if available:
        return available[0]
    looked = "\n".join(f"  - {p}" for p in DEFAULT_CHECKPOINTS)
    raise FileNotFoundError(f"No checkpoint found. Looked for:\n{looked}")


def resolve_checkpoint_input(checkpoint: Optional[str]) -> Tuple[str, Path]:
    """Resolve --checkpoint as either a single checkpoint file or a model root directory."""
    if checkpoint:
        requested = Path(checkpoint).expanduser()
        candidates = [requested]
        if not requested.is_absolute():
            candidates.extend([Path.cwd() / requested, SCRIPT_DIR / requested])
        seen = set()
        for candidate in candidates:
            key = candidate.resolve() if candidate.exists() else candidate
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_dir():
                return "model_root", candidate.resolve()
            if candidate.is_file():
                return "checkpoint", candidate.resolve()
    return "checkpoint", resolve_checkpoint(checkpoint)


def parse_checkpoint_patterns(text: str) -> List[str]:
    patterns = [p.strip() for p in str(text or "").replace(";", ",").split(",") if p.strip()]
    return patterns or ["last_joint.pt"]


def discover_model_root(model_root: str, checkpoint_pattern: str = "last_joint.pt") -> List[Path]:
    root = Path(model_root).expanduser()
    if not root.is_absolute():
        root = SCRIPT_DIR / root
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"model_root does not exist: {root}")
    discovered: List[Path] = []
    for pattern in parse_checkpoint_patterns(checkpoint_pattern):
        discovered.extend(path for path in root.rglob(pattern) if path.is_file())
    return sorted(unique_existing_files(discovered), key=lambda p: str(p))


def run_name_from_checkpoint(checkpoint_path: Path, root: Path) -> str:
    try:
        rel = checkpoint_path.parent.relative_to(root)
    except ValueError:
        base = checkpoint_path.parent.name
        return f"{base}__{checkpoint_path.stem}" if base else checkpoint_path.stem
    name = str(rel).replace(os.sep, "__")
    base = root.name if name in {"", "."} else name
    return f"{base}__{checkpoint_path.stem}" if base else checkpoint_path.stem


def resolve_path(value: object, base_dirs: Sequence[Path]) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("empty path")
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path]
    candidates.extend(base / path for base in base_dirs)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (base_dirs[0] / path).resolve()


def checkpoint_epoch(payload: Dict[str, object]) -> Optional[int]:
    final_record = payload.get("final_record") or {}
    if isinstance(final_record, dict) and "epoch" in final_record:
        try:
            return int(float(final_record["epoch"]))
        except Exception:
            return None
    return None


def get_tensor_shape(mapping: Dict[str, object], key: str) -> Optional[torch.Size]:
    value = mapping.get(key)
    return value.shape if torch.is_tensor(value) else None


def infer_context_encoder_args(payload: Dict[str, object], sd: Dict[str, torch.Tensor], args: Dict[str, object]) -> Dict[str, object]:
    raw_type = (
        payload.get("doc_encoder_type")
        or args.get("doc_encoder_type")
        or ("sbert" if any(str(k).startswith("doc_context_projector.") for k in sd.keys()) else "bow")
    )
    doc_encoder_type = str(raw_type or "bow").lower().strip()
    if doc_encoder_type in {"sentence_bert", "sentence-bert", "contextual"}:
        doc_encoder_type = "sbert"
    if doc_encoder_type not in {"bow", "sbert"}:
        doc_encoder_type = "bow"

    sbert_meta = payload.get("sbert_meta") or {}
    projector_norm = get_tensor_shape(sd, "doc_context_projector.0.weight")
    projector_linear = get_tensor_shape(sd, "doc_context_projector.1.weight")
    doc_embedding_dim = int(
        args.get("doc_embedding_dim")
        or payload.get("doc_embedding_dim")
        or (sbert_meta.get("dim", 0) if isinstance(sbert_meta, dict) else 0)
        or (projector_norm[0] if projector_norm is not None and len(projector_norm) >= 1 else 0)
        or (projector_linear[1] if projector_linear is not None and len(projector_linear) >= 2 else 0)
        or 0
    )
    sbert_project_dim = int(
        args.get("sbert_project_dim")
        or payload.get("sbert_project_dim")
        or (projector_linear[0] if projector_linear is not None and len(projector_linear) >= 2 else 256)
        or 256
    )
    return {
        "doc_encoder_type": doc_encoder_type,
        "doc_embedding_dim": doc_embedding_dim if doc_encoder_type == "sbert" else 0,
        "sbert_project_dim": sbert_project_dim,
    }


def infer_time_history_args(sd: Dict[str, torch.Tensor], args: Dict[str, object]) -> Dict[str, int]:
    projector = get_tensor_shape(sd, "time_bow_projector.0.weight")
    lstm_hh = get_tensor_shape(sd, "time_lstm.weight_hh_l0")
    time_bow_project_dim = int(
        args.get("time_bow_project_dim")
        or (projector[0] if projector is not None and len(projector) >= 2 else 128)
        or 128
    )
    time_lstm_dim = int(
        args.get("time_lstm_dim")
        or (lstm_hh[1] if lstm_hh is not None and len(lstm_hh) >= 2 else 128)
        or 128
    )
    return {
        "time_bow_project_dim": time_bow_project_dim,
        "time_lstm_dim": time_lstm_dim,
    }


def load_model_from_topic_state(run: TopicState, device: torch.device) -> NDFTMFinal:
    payload = run.payload
    args = run.args
    sd = payload.get("state_dict")
    if not isinstance(sd, dict):
        raise KeyError("checkpoint does not contain state_dict")
    rho = sd.get("rho", payload.get("rho"))
    if rho is None or not torch.is_tensor(rho):
        raise KeyError("checkpoint does not contain rho")
    alpha_shape = get_tensor_shape(sd, "mu_q_alpha")
    if alpha_shape is None:
        raise KeyError("checkpoint state_dict does not contain mu_q_alpha")

    stance_shape = get_tensor_shape(sd, "mu_q_stance")
    if stance_shape is None:
        stance_shape = get_tensor_shape(payload, "stance")
    legacy_omega_shape = get_tensor_shape(sd, "mu_q_omega")
    channel_shape = get_tensor_shape(sd, "cog_channel_raw")
    basis_shape = get_tensor_shape(sd, "cognition_basis_raw")
    C = int(
        payload.get("used_label_dim")
        or (channel_shape[0] if channel_shape is not None and len(channel_shape) >= 2 else 0)
        or ((legacy_omega_shape[2] + 1) if legacy_omega_shape is not None and len(legacy_omega_shape) >= 3 else 0)
    )
    T = int(payload.get("num_time_steps") or alpha_shape[0])
    K = int(args.get("k") or alpha_shape[1])
    E = int(rho.shape[1])
    context_args = infer_context_encoder_args(payload, sd, args)
    history_args = infer_time_history_args(sd, args)
    time_bow_seq = sd.get("time_bow_seq") if torch.is_tensor(sd.get("time_bow_seq")) else None
    model = NDFTMFinal(
        vocab_dim=int(rho.shape[0]),
        num_topics=K,
        num_times=T,
        topic_embedding_dim=E,
        topic_word_init=rho.float(),
        train_word_embeddings=bool(args.get("train_word_embeddings", False)),
        hidden_dims=parse_mlp_layers(args.get("mlp_layers", "250,250")),
        dropout=float(args.get("dropout", 0.1)),
        delta=float(args.get("delta", 0.005)),
        cognition_dim=C,
        no_distortion_label_id=int(args.get("no_distortion_label_id", 0)),
        theta_prior_std=float(args.get("theta_prior_std", 1.0)),
        alpha_init_std=float(args.get("alpha_init_std", 1.0)),
        alpha_transition_std=float(args.get("alpha_transition_std", 0.05)),
        stance_lowrank_dim=int(args.get("stance_lowrank_dim") or args.get("omega_lowrank_dim") or (stance_shape[2] if stance_shape is not None and len(stance_shape) >= 3 else (basis_shape[1] if basis_shape is not None and len(basis_shape) >= 2 else 16))),
        stance_init_std=float(args.get("stance_init_std", args.get("omega_init_std", 0.10))),
        stance_base_scale=float(args.get("stance_base_scale", args.get("omega_base_scale", 0.05))),
        stance_min_scale=float(args.get("stance_min_scale", args.get("omega_min_scale", 1e-3))),
        stance_label_weight=float(args.get("stance_label_weight", args.get("omega_label_weight", 2.0))),
        stance_app_weight=float(args.get("stance_app_weight", args.get("omega_lex_weight", 1.0))),
        stance_student_df=float(args.get("stance_student_df", args.get("omega_student_df", 3.0))),
        stance_spike_std=float(args.get("stance_spike_std", 0.03)),
        stance_slab_scale=float(args.get("stance_slab_scale", 0.50)),
        stance_jump_logit_bias=float(args.get("stance_jump_logit_bias", -3.0)),
        stance_jump_label_weight=float(args.get("stance_jump_label_weight", args.get("stance_label_weight", 2.0))),
        stance_jump_lex_weight=float(args.get("stance_jump_lex_weight", args.get("stance_app_weight", 1.0))),
        stance_prior_type=str(args.get("stance_prior_type", "spike_slab")),
        stance_smooth_transition_std=float(args.get("stance_smooth_transition_std", args.get("alpha_transition_std", 0.05))),
        stance_evidence_mode=str(args.get("stance_evidence_mode", "full")),
        stance_word_feature_type=str(args.get("stance_word_feature_type", "embedding_residual")),
        stance_fusion_mode=str(args.get("stance_fusion_mode", "concat")),
        stance_fusion_dim=int(args.get("stance_fusion_dim", 256)),
        disable_stance=bool(args.get("disable_stance", False)),
        residual_scale=float(args.get("residual_scale", 1.0)),
        disable_residual_projection=bool(args.get("disable_residual_projection", False)),
        projection_eps=float(args.get("projection_eps", 1e-4)),
        logit_scale_init=float(args.get("logit_scale_init", 1.0)),
        logit_scale_max=float(args.get("logit_scale_max", 10.0)),
        doc_encoder_type=str(context_args["doc_encoder_type"]),
        doc_embedding_dim=int(context_args["doc_embedding_dim"]),
        sbert_project_dim=int(context_args["sbert_project_dim"]),
        time_bow_project_dim=int(history_args["time_bow_project_dim"]),
        time_lstm_dim=int(history_args["time_lstm_dim"]),
        time_bow_seq=time_bow_seq,
    ).to(device)
    dst = model.state_dict()
    compatible = {k: v for k, v in sd.items() if k in dst and torch.is_tensor(v) and tuple(v.shape) == tuple(dst[k].shape)}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    if missing:
        print(f"[Warn] missing checkpoint keys: {len(missing)}")
    skipped = len([k for k in sd.keys() if k not in compatible])
    if unexpected or skipped:
        print(f"[Warn] unexpected/skipped checkpoint keys: unexpected={len(unexpected)} skipped={skipped}")
    model.eval()
    model.set_cognitive_stance_runtime_scale(1.0)
    return model


def checkpoint_logit_scale(payload: Dict[str, object], state_dict: Dict[str, object]) -> float:
    raw = state_dict.get("logit_scale_raw") if isinstance(state_dict, dict) else None
    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
    if torch.is_tensor(raw):
        return float(args.get("logit_scale_max", 10.0)) * float(torch.sigmoid(raw.detach().cpu().float()).item())
    return 1.0


def project_residual_perp(alpha: torch.Tensor, residual: torch.Tensor, projection_eps: float) -> torch.Tensor:
    denom = alpha.pow(2).sum(dim=-1, keepdim=True) + float(max(projection_eps, 1e-8))
    coeff = (residual * alpha).sum(dim=-1, keepdim=True) / denom
    return residual - coeff * alpha


def reconstruct_simple_final_beta_from_payload(payload: Dict[str, object]) -> Optional[torch.Tensor]:
    state_dict = payload.get("state_dict") or {}
    if not isinstance(state_dict, dict):
        state_dict = {}
    args = payload.get("args") if isinstance(payload.get("args"), dict) else {}

    alpha = payload.get("alpha")
    if not torch.is_tensor(alpha):
        alpha = state_dict.get("mu_q_alpha")
    rho = state_dict.get("rho", payload.get("rho"))
    if not torch.is_tensor(alpha) or not torch.is_tensor(rho):
        return None

    alpha = alpha.detach().cpu().float()
    rho = rho.detach().cpu().float()
    disable_stance = bool(args.get("disable_stance", False))
    residual_scale = float(args.get("residual_scale", 1.0))
    final_topic = alpha

    if (not disable_stance) and residual_scale != 0.0:
        stance = payload.get("stance")
        basis = state_dict.get("cognition_basis_raw")
        if not torch.is_tensor(stance) or not torch.is_tensor(basis):
            return None
        stance = stance.detach().cpu().float()
        basis = basis.detach().cpu().float()
        if stance.dim() != 3 or basis.dim() != 2 or basis.size(1) != stance.size(2) or alpha.size(-1) != basis.size(0):
            return None
        basis = basis / basis.norm(dim=0, keepdim=True).clamp_min(1e-8)
        raw_residual = torch.einsum("er,tkr->tke", basis, stance)
        residual = project_residual_perp(alpha, raw_residual, float(args.get("projection_eps", 1e-4)))
        final_topic = alpha + residual_scale * residual

    scale = checkpoint_logit_scale(payload, state_dict)
    logits = scale * torch.matmul(final_topic, rho.t())
    return torch.softmax(logits, dim=-1).cpu()


def reconstruct_beta_from_payload(payload: Dict[str, object]) -> Optional[torch.Tensor]:
    topic_vec = payload.get("final_topic")
    if not torch.is_tensor(topic_vec):
        topic_vec = payload.get("alpha")
    state_dict = payload.get("state_dict") or {}
    rho = state_dict.get("rho") if isinstance(state_dict, dict) else None
    if torch.is_tensor(topic_vec) and torch.is_tensor(rho):
        scale = checkpoint_logit_scale(payload, state_dict if isinstance(state_dict, dict) else {})
        logits = scale * torch.matmul(topic_vec.detach().cpu().float(), rho.detach().cpu().float().t())
        return torch.softmax(logits, dim=-1).cpu()
    return None


def load_topic_state(checkpoint_path: Path, name: Optional[str] = None) -> TopicState:
    payload = load_checkpoint(checkpoint_path)
    beta = reconstruct_simple_final_beta_from_payload(payload)
    if beta is not None:
        print("[EvalBeta] reconstructed final beta: alpha + residual_scale * Pperp(B @ stance)")
    else:
        beta = payload.get("beta_final")
    if beta is None:
        beta = payload.get("beta")
    if beta is None:
        beta = reconstruct_beta_from_payload(payload)
    vocab = payload.get("vocab")
    if beta is None or vocab is None:
        raise KeyError("checkpoint must contain beta and vocab, or alpha plus state_dict['rho']")
    args = payload.get("args") or {}
    if not isinstance(args, dict):
        args = {}
    beta = beta.detach().cpu().float()
    if beta.dim() != 3:
        raise ValueError(f"beta must be [T,K,V], got {tuple(beta.shape)}")
    if int(beta.size(-1)) != len(vocab):
        raise ValueError(f"beta vocab dim {int(beta.size(-1))} does not match vocab length {len(vocab)}")
    return TopicState(
        name=name or checkpoint_path.parent.name,
        checkpoint_path=checkpoint_path,
        checkpoint_kind=("best_joint" if "best" in checkpoint_path.name else ("last_joint" if "last" in checkpoint_path.name else checkpoint_path.stem)),
        epoch=checkpoint_epoch(payload),
        args=args,
        payload=payload,
        beta=beta,
        vocab=[str(w) for w in vocab],
    )


def build_reference_corpus(run: TopicState) -> CorpusBundle:
    base_dirs = [SCRIPT_DIR, run.checkpoint_path.parent, run.checkpoint_path.parent.parent]
    data_path = resolve_path(run.args.get("data", "../labeled_CHNCI.csv"), base_dirs=base_dirs)
    stopwords_raw = str(run.args.get("stopwords_path", "") or "").strip()
    stopwords_path = ""
    if stopwords_raw:
        stopwords_path = str(resolve_path(stopwords_raw, base_dirs=base_dirs))

    df = safe_read_csv(str(data_path))
    df, T = ensure_continuous_time(df, "time")
    df, bows, _, rebuilt_vocab = build_bow_features(
        df,
        max_vocab=int(run.args.get("max_vocab", len(run.vocab))),
        min_df=int(run.args.get("min_df", 1)),
        max_df=float(run.args.get("max_df", 1.0)),
        stopwords_path=stopwords_path,
    )
    vocab_match = list(rebuilt_vocab) == list(run.vocab)
    if not vocab_match:
        print(
            f"[Warn] rebuilt vocab differs from checkpoint vocab; "
            f"using checkpoint vocab order for BoW/theta. rebuilt={len(rebuilt_vocab)} checkpoint={len(run.vocab)}"
        )
        if CountVectorizer is None:
            raise RuntimeError(f"CountVectorizer is required to align BoW to checkpoint vocab: {_SKLEARN_ERR}")
        vectorizer = CountVectorizer(vocabulary={word: idx for idx, word in enumerate(run.vocab)}, token_pattern=r"(?u)\b\w+\b")
        bows = torch.from_numpy(vectorizer.transform(df["clean_tokens_str"].tolist()).toarray()).float()
    times = torch.from_numpy(df["time_idx"].to_numpy(copy=True)).long()
    corpora_seq = aggregate_time_bow(bows.float(), times, T)
    texts = build_tokenized_texts(df)
    doc_embeddings: Optional[torch.Tensor] = None
    sd = run.payload.get("state_dict") if isinstance(run.payload, dict) else {}
    context_args = infer_context_encoder_args(run.payload, sd if isinstance(sd, dict) else {}, run.args)
    if str(context_args["doc_encoder_type"]) == "sbert":
        cache_dir_raw = str(run.args.get("sbert_cache_dir", "cache") or "cache")
        cache_path_raw = str(run.args.get("sbert_cache_path", "") or "")
        sbert_model_name = str(run.args.get("sbert_model_name", "") or "")
        cache_dir = str(resolve_path(cache_dir_raw, base_dirs=base_dirs)) if cache_dir_raw else ""
        cache_path = str(resolve_path(cache_path_raw, base_dirs=base_dirs)) if cache_path_raw else ""
        doc_embeddings, _ = load_or_build_sentence_embeddings(
            df=df,
            csv_path=str(data_path),
            sbert_model_name=sbert_model_name,
            cache_dir=cache_dir,
            cache_path=cache_path or None,
            text_col=str(run.args.get("sbert_text_col", "tokens_str") or "tokens_str"),
            batch_size=int(run.args.get("sbert_batch_size", 128)),
            device=(str(run.args.get("sbert_device", "") or "") or None),
        )
    return CorpusBundle(
        df=df,
        texts=texts,
        dictionary=Dictionary(texts) if _HAS_GENSIM else None,
        vocab=run.vocab,
        token_to_id={w: i for i, w in enumerate(run.vocab)},
        bows=bows.float(),
        times=times,
        corpora_seq=corpora_seq,
        doc_embeddings=doc_embeddings,
        num_time_steps=int(T),
        data_path=data_path,
        vocab_match=vocab_match,
    )


def extract_top_words(run: TopicState, topn: int) -> None:
    beta = torch.nan_to_num(run.beta.float(), nan=0.0, posinf=1.0, neginf=0.0)
    beta = beta.clamp_min(0.0)
    k = min(int(topn), int(beta.size(-1)))
    run.top_ids = torch.topk(beta, k=k, dim=-1, largest=True).indices.cpu()
    run.top_words = [
        [[run.vocab[i] for i in run.top_ids[t, topic_idx].tolist()] for topic_idx in range(int(run.top_ids.size(1)))]
        for t in range(int(run.top_ids.size(0)))
    ]


def normalize_pair(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u <= v else (v, u)


def collect_required_words_and_pairs(run: TopicState, delta: int) -> Tuple[Set[int], Set[Tuple[int, int]]]:
    if run.top_ids is None:
        return set(), set()
    top = run.top_ids
    T, K, _ = top.shape
    word_ids: Set[int] = set(int(x) for x in top.reshape(-1).tolist())
    pair_ids: Set[Tuple[int, int]] = set()
    for t in range(max(0, T - int(delta))):
        for k in range(K):
            left = [int(x) for x in top[t, k].tolist()]
            right = [int(x) for x in top[t + int(delta), k].tolist()]
            for u in left:
                for v in right:
                    pair_ids.add(normalize_pair(u, v))
    return word_ids, pair_ids


def iter_relevant_window_sets(token_ids: Sequence[int], relevant_word_ids: Set[int], window_size: int) -> Iterable[Set[int]]:
    if not token_ids:
        yield set()
        return
    if len(token_ids) <= int(window_size):
        yield {i for i in token_ids if i in relevant_word_ids}
        return

    counts: Counter = Counter()
    for token_id in token_ids[: int(window_size)]:
        if token_id in relevant_word_ids:
            counts[token_id] += 1
    yield set(counts.keys())

    for end in range(int(window_size), len(token_ids)):
        outgoing = token_ids[end - int(window_size)]
        if outgoing in relevant_word_ids:
            counts[outgoing] -= 1
            if counts[outgoing] <= 0:
                del counts[outgoing]
        incoming = token_ids[end]
        if incoming in relevant_word_ids:
            counts[incoming] += 1
        yield set(counts.keys())


def build_window_stats(
    texts: Sequence[Sequence[str]],
    token_to_id: Dict[str, int],
    relevant_word_ids: Set[int],
    required_pairs: Set[Tuple[int, int]],
    window_size: int,
) -> WindowStats:
    word_counts: Counter = Counter()
    pair_counts: Counter = Counter()
    total_windows = 0

    for doc_idx, tokens in enumerate(texts, start=1):
        token_ids = [token_to_id.get(tok, -1) for tok in tokens]
        for present in iter_relevant_window_sets(token_ids, relevant_word_ids, int(window_size)):
            total_windows += 1
            if not present:
                continue
            for u in present:
                word_counts[u] += 1
            present_sorted = sorted(present)
            for i, u in enumerate(present_sorted):
                for v in present_sorted[i + 1:]:
                    pair = (u, v)
                    if pair in required_pairs:
                        pair_counts[pair] += 1
        if doc_idx % 50000 == 0:
            print(f"[WindowStats] processed docs={doc_idx}/{len(texts)} windows={total_windows}")

    return WindowStats(total_windows=total_windows, word_counts=word_counts, pair_counts=pair_counts)


def npmi(u: int, v: int, stats: WindowStats, eps: float) -> float:
    M = max(1, int(stats.total_windows))
    pu = max(float(stats.word_counts.get(u, 0)) / M, eps)
    pv = max(float(stats.word_counts.get(v, 0)) / M, eps)
    if u == v:
        puv = float(stats.word_counts.get(u, 0)) / M
    else:
        puv = float(stats.pair_counts.get(normalize_pair(u, v), 0)) / M
    puv_safe = min(max(puv + eps, eps), 1.0 - eps)
    return float(math.log(puv_safe / (pu * pv)) / (-math.log(puv_safe)))


def js_similarity(p: torch.Tensor, q: torch.Tensor, eps: float) -> float:
    p = p.float().clamp_min(eps)
    q = q.float().clamp_min(eps)
    p = p / p.sum().clamp_min(eps)
    q = q / q.sum().clamp_min(eps)
    m = 0.5 * (p + q)
    jsd = 0.5 * (p * torch.log(p / m)).sum() + 0.5 * (q * torch.log(q / m)).sum()
    sim = 1.0 - float(jsd.item()) / math.log(2.0)
    return float(min(1.0, max(0.0, sim)))


def compute_cv_by_topic(
    top_words: List[List[List[str]]],
    texts: Sequence[Sequence[str]],
    dictionary: Dictionary,
    window_size: int,
) -> np.ndarray:
    T = len(top_words)
    K = len(top_words[0]) if T > 0 else 0
    if not _HAS_GENSIM:
        return np.full((T, K), np.nan, dtype=float)
    topics_flat = [top_words[t][k] for t in range(T) for k in range(K)]
    if not topics_flat:
        return np.zeros((0, 0), dtype=float)
    cm = CoherenceModel(
        topics=topics_flat,
        texts=list(texts),
        dictionary=dictionary,
        coherence="c_v",
        window_size=int(window_size),
        processes=1,
    )
    scores = np.asarray(cm.get_coherence_per_topic(), dtype=float)
    if scores.size != T * K:
        raise RuntimeError(f"Unexpected C_V topic count: got {scores.size}, expected {T * K}")
    return scores.reshape(T, K)


def compute_static_metrics(run: TopicState, corpus: CorpusBundle, topn: int, window_size: int) -> List[Dict[str, object]]:
    if run.top_ids is None or run.top_words is None:
        raise RuntimeError(f"{run.name}: missing top words")
    top_ids = run.top_ids
    T, K, _ = top_ids.shape
    cv_tk = compute_cv_by_topic(run.top_words, corpus.texts, corpus.dictionary, window_size=window_size)

    rows: List[Dict[str, object]] = []
    for t in range(T):
        tc_t = float(np.nanmean(cv_tk[t]))
        unique_words = len(set(int(x) for x in top_ids[t].reshape(-1).tolist()))
        td_t = float(unique_words / float(max(1, K * topn)))
        rows.append({
            "run": run.name,
            "time_idx": int(t),
            "TC": tc_t,
            "TD": td_t,
            "TQ": float(tc_t * td_t),
            "unique_top_words": int(unique_words),
            "K": int(K),
            "N": int(topn),
        })
    return rows


def compute_temporal_metrics(run: TopicState, stats: WindowStats, topn: int, delta: int, eps: float):
    if run.top_ids is None:
        raise RuntimeError(f"{run.name}: missing top ids")
    top_ids = run.top_ids
    beta = run.beta
    T, K, _ = top_ids.shape
    pair_rows: List[Dict[str, object]] = []
    topic_rows: List[Dict[str, object]] = []

    for k in range(K):
        ttc_raw_sum_list: List[float] = []
        ttc_pair_mean_list: List[float] = []
        tts_list: List[float] = []
        tts_overlap_list: List[float] = []
        ttq_parts: List[float] = []

        for t in range(max(0, T - int(delta))):
            left = [int(x) for x in top_ids[t, k].tolist()]
            right = [int(x) for x in top_ids[t + int(delta), k].tolist()]
            vals = [npmi(u, v, stats, eps=eps) for u in left for v in right]
            ttc_raw_sum = float(np.sum(vals)) if vals else float("nan")
            ttc_pair_mean = float(np.mean(vals)) if vals else float("nan")
            tts = js_similarity(beta[t, k], beta[t + int(delta), k], eps=eps)
            tts_overlap = float(len(set(left).intersection(right)) / float(max(1, topn)))
            product = float(ttc_pair_mean * tts) if math.isfinite(ttc_pair_mean) and math.isfinite(tts) else float("nan")

            ttc_raw_sum_list.append(ttc_raw_sum)
            ttc_pair_mean_list.append(ttc_pair_mean)
            tts_list.append(tts)
            tts_overlap_list.append(tts_overlap)
            ttq_parts.append(product)
            pair_rows.append({
                "run": run.name,
                "topic_idx": int(k),
                "time_idx": int(t),
                "next_time_idx": int(t + int(delta)),
                "TTC_pair_mean": ttc_pair_mean,
                "TTC_raw_sum": ttc_raw_sum,
                "TTS": tts,
                "TTS_topword_overlap": tts_overlap,
                "TTC_pair_mean_x_TTS": product,
            })

        topic_rows.append({
            "run": run.name,
            "topic_idx": int(k),
            "TTC_pair_mean_mean": float(np.nanmean(ttc_pair_mean_list)) if ttc_pair_mean_list else float("nan"),
            "TTC_raw_sum_mean": float(np.nanmean(ttc_raw_sum_list)) if ttc_raw_sum_list else float("nan"),
            "TTS_mean": float(np.nanmean(tts_list)) if tts_list else float("nan"),
            "TTS_topword_overlap_mean": float(np.nanmean(tts_overlap_list)) if tts_overlap_list else float("nan"),
            "TTQ_k": float(np.nanmean(ttq_parts)) if ttq_parts else float("nan"),
        })
    return pair_rows, topic_rows


def build_top_word_rows(run: TopicState) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if run.top_words is None:
        return rows
    for t, time_topics in enumerate(run.top_words):
        for k, words in enumerate(time_topics):
            row = {"run": run.name, "time_idx": int(t), "topic_idx": int(k), "top_words": " ".join(words)}
            for i, word in enumerate(words, start=1):
                row[f"word_{i}"] = word
            rows.append(row)
    return rows


@torch.inference_mode()
def infer_theta_matrix(run: TopicState, corpus: CorpusBundle, device: torch.device, batch_size: int) -> torch.Tensor:
    payload_theta = run.payload.get("theta") if isinstance(run.payload, dict) else None
    if torch.is_tensor(payload_theta):
        theta = payload_theta.detach().cpu().float()
        if int(theta.size(0)) == len(corpus.df):
            return theta
        print(f"[Warn] checkpoint theta rows={int(theta.size(0))} != docs={len(corpus.df)}; rebuilding theta from model")

    model = load_model_from_topic_state(run, device=device)
    if int(corpus.bows.size(1)) != int(model.vocab_dim):
        raise ValueError(f"BoW V={int(corpus.bows.size(1))} does not match model V={int(model.vocab_dim)}; cannot infer theta")
    if int(corpus.num_time_steps) != int(model.num_times):
        raise ValueError(f"Corpus T={int(corpus.num_time_steps)} does not match model T={int(model.num_times)}; cannot infer theta")
    model.set_time_bow_sequence(corpus.corpora_seq)
    bows = corpus.bows.float()
    times = corpus.times.long()
    doc_embeddings = corpus.doc_embeddings.float() if corpus.doc_embeddings is not None else None

    theta_parts: List[torch.Tensor] = []
    for start in range(0, int(bows.size(0)), int(batch_size)):
        end = min(int(bows.size(0)), start + int(batch_size))
        bow_b = bows[start:end].to(device=device, dtype=torch.float32)
        time_b = times[start:end].to(device=device, dtype=torch.long)
        emb_b = doc_embeddings[start:end].to(device=device, dtype=torch.float32) if doc_embeddings is not None else None
        batch = MiniBatch(bow=bow_b, doc_embedding=emb_b, time_idx=time_b)
        theta_b, _, _ = model.infer_theta(batch)
        theta_parts.append(theta_b.detach().cpu().float())
        if end % 50000 == 0 or end == int(bows.size(0)):
            print(f"[Theta] {run.name} processed docs={end}/{int(bows.size(0))}")
    return torch.cat(theta_parts, dim=0)


def encode_topic_category_labels(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], np.ndarray]:
    if "topic_category" not in df.columns:
        raise ValueError("Missing required downstream label column: topic_category")
    labels = df["topic_category"].astype(str).fillna("").to_numpy()
    valid = np.asarray([bool(str(x).strip()) and str(x).lower() != "nan" for x in labels], dtype=bool)
    if not valid.any():
        raise ValueError("topic_category column has no valid labels")
    categories = sorted(pd.unique(labels[valid]).tolist())
    label_to_id = {label: idx for idx, label in enumerate(categories)}
    y = np.asarray([label_to_id.get(label, -1) for label in labels], dtype=np.int64)
    return y, categories, valid


def evaluate_svm(theta: np.ndarray, y: np.ndarray, valid: np.ndarray, folds: int, seed: int, max_iter: int) -> List[Dict[str, object]]:
    if not _HAS_SKLEARN:
        raise RuntimeError(f"scikit-learn is required for downstream SVM evaluation: {_SKLEARN_ERR}")
    X = theta[valid]
    yv = y[valid]
    counts = np.bincount(yv)
    min_class = int(counts[counts > 0].min()) if np.any(counts > 0) else 0
    n_splits = min(int(folds), min_class)
    if n_splits < 2:
        raise ValueError(f"Need at least 2 samples per class for stratified CV, got min_class={min_class}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    rows: List[Dict[str, object]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, yv), start=1):
        clf = LinearSVC(dual=False, C=1.0, max_iter=int(max_iter), random_state=int(seed))
        clf.fit(X[train_idx], yv[train_idx])
        pred = clf.predict(X[test_idx])
        rows.append({
            "fold": int(fold_idx),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "accuracy": float(accuracy_score(yv[test_idx], pred)),
            "macro_f1": float(f1_score(yv[test_idx], pred, average="macro", zero_division=0)),
        })
    return rows


def clustering_purity_and_nmi(theta: np.ndarray, y: np.ndarray, valid: np.ndarray, num_topics: int, num_classes: int, eps: float):
    clusters = np.argmax(theta[valid], axis=1).astype(np.int64)
    labels = y[valid].astype(np.int64)
    N = int(labels.size)
    contingency = np.zeros((int(num_topics), int(num_classes)), dtype=np.int64)
    for z, label in zip(clusters, labels):
        if 0 <= z < num_topics and 0 <= label < num_classes:
            contingency[z, label] += 1

    purity = float(contingency.max(axis=1).sum() / max(1, N))
    cluster_counts = contingency.sum(axis=1).astype(float)
    class_counts = contingency.sum(axis=0).astype(float)
    mi = 0.0
    for k in range(contingency.shape[0]):
        for j in range(contingency.shape[1]):
            n_kj = float(contingency[k, j])
            if n_kj <= 0:
                continue
            mi += (n_kj / N) * math.log((N * n_kj) / max(eps, cluster_counts[k] * class_counts[j]))
    h_cluster = -sum((c / N) * math.log(c / N) for c in cluster_counts if c > 0)
    h_class = -sum((c / N) * math.log(c / N) for c in class_counts if c > 0)
    denom = 0.5 * (h_cluster + h_class)
    nmi = float(mi / denom) if denom > eps else 0.0
    return purity, nmi, contingency


def evaluate_downstream(run: TopicState, corpus: CorpusBundle, args: argparse.Namespace):
    if bool(args.skip_downstream):
        return {"downstream_status": "skipped"}, [], []
    try:
        if run.theta is None:
            run.theta = infer_theta_matrix(
                run,
                corpus=corpus,
                device=torch.device(str(args.device)),
                batch_size=int(args.theta_batch_size),
            )
        theta = run.theta.detach().cpu().numpy().astype(np.float32, copy=False)
        if theta.shape[0] != len(corpus.df):
            raise ValueError(f"theta rows={theta.shape[0]} but corpus docs={len(corpus.df)}")
        y, categories, valid = encode_topic_category_labels(corpus.df)
        fold_rows = evaluate_svm(
            theta=theta,
            y=y,
            valid=valid,
            folds=int(args.svm_folds),
            seed=int(args.svm_seed),
            max_iter=int(args.svm_max_iter),
        )
        for row in fold_rows:
            row.update({"run": run.name})

        purity, nmi, contingency = clustering_purity_and_nmi(
            theta=theta,
            y=y,
            valid=valid,
            num_topics=theta.shape[1],
            num_classes=len(categories),
            eps=float(args.eps),
        )
        contingency_rows: List[Dict[str, object]] = []
        for topic_idx in range(contingency.shape[0]):
            row = {"run": run.name, "topic_cluster": int(topic_idx), "cluster_size": int(contingency[topic_idx].sum())}
            for label_idx, label_name in enumerate(categories):
                row[f"class_{label_name}"] = int(contingency[topic_idx, label_idx])
            contingency_rows.append(row)

        return {
            "downstream_status": "ok",
            "topic_category_classes": int(len(categories)),
            "topic_category_docs": int(valid.sum()),
            "svm_folds": int(len(fold_rows)),
            "svm_accuracy_mean": float(np.mean([r["accuracy"] for r in fold_rows])),
            "svm_accuracy_std": float(np.std([r["accuracy"] for r in fold_rows], ddof=0)),
            "svm_macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_rows])),
            "svm_macro_f1_std": float(np.std([r["macro_f1"] for r in fold_rows], ddof=0)),
            "cluster_purity": float(purity),
            "cluster_nmi": float(nmi),
        }, fold_rows, contingency_rows
    except Exception as exc:
        return {"downstream_status": f"error:{type(exc).__name__}: {exc}"}, [], []


def make_summary_row(
    run: TopicState,
    by_time_rows: Sequence[Dict[str, object]],
    by_topic_rows: Sequence[Dict[str, object]],
    temporal_rows: Sequence[Dict[str, object]],
    corpus: CorpusBundle,
    topn: int,
    delta: int,
    eps: float,
    window_size: int,
    total_windows: int,
) -> Dict[str, object]:
    tq_mean = float(np.nanmean([float(r["TQ"]) for r in by_time_rows])) if by_time_rows else float("nan")
    finite_ttq = [float(r["TTQ_k"]) for r in by_topic_rows if math.isfinite(float(r["TTQ_k"]))]
    ttq = float(np.nanmean(finite_ttq)) if finite_ttq else float("nan")
    dtq = float(0.5 * (tq_mean + ttq)) if math.isfinite(tq_mean) and math.isfinite(ttq) else float("nan")
    score = float(tq_mean + dtq + ttq) if math.isfinite(tq_mean) and math.isfinite(dtq) and math.isfinite(ttq) else float("nan")
    return {
        "run": run.name,
        "status": run.status,
        "checkpoint": str(run.checkpoint_path),
        "experiment_dir": str(run.checkpoint_path.parent),
        "checkpoint_kind": run.checkpoint_kind,
        "epoch": run.epoch,
        "stage": run.args.get("stage"),
        "component_kind": run.args.get("component_kind", run.payload.get("component_kind") if isinstance(run.payload, dict) else None),
        "component_label_id": run.args.get("component_label_id", run.payload.get("component_label_id") if isinstance(run.payload, dict) else None),
        "component_label_name": run.args.get("component_label_name", run.payload.get("component_label_name") if isinstance(run.payload, dict) else None),
        "T": int(run.beta.size(0)),
        "K": int(run.beta.size(1)),
        "N": int(topn),
        "delta": int(delta),
        "epsilon": float(eps),
        "cv_window_size": int(window_size),
        "reference_docs": int(len(corpus.texts)),
        "reference_windows": int(total_windows),
        "reference_data": str(corpus.data_path),
        "vocab_size": int(len(corpus.vocab)),
        "vocab_match_rebuilt": bool(corpus.vocab_match),
        "beta_available": True,
        "theta_available": bool(run.theta is not None),
        "TC_mean": float(np.nanmean([float(r["TC"]) for r in by_time_rows])) if by_time_rows else float("nan"),
        "TD_mean": float(np.nanmean([float(r["TD"]) for r in by_time_rows])) if by_time_rows else float("nan"),
        "TQ_mean": tq_mean,
        "TTC_pair_mean": float(np.nanmean([float(r["TTC_pair_mean"]) for r in temporal_rows])) if temporal_rows else float("nan"),
        "TTC_raw_sum_mean": float(np.nanmean([float(r["TTC_raw_sum"]) for r in temporal_rows])) if temporal_rows else float("nan"),
        "TTS_mean": float(np.nanmean([float(r["TTS"]) for r in temporal_rows])) if temporal_rows else float("nan"),
        "TTQ": ttq,
        "DTQ": dtq,
        "score_TQ_DTQ_TTQ": score,
    }


def make_error_row(run: TopicState, topn: int, delta: int, eps: float, window_size: int) -> Dict[str, object]:
    return {
        "run": run.name,
        "status": run.status,
        "checkpoint": str(run.checkpoint_path),
        "experiment_dir": str(run.checkpoint_path.parent),
        "checkpoint_kind": run.checkpoint_kind,
        "epoch": run.epoch,
        "stage": run.args.get("stage"),
        "component_kind": run.args.get("component_kind", run.payload.get("component_kind") if isinstance(run.payload, dict) else None),
        "component_label_id": run.args.get("component_label_id", run.payload.get("component_label_id") if isinstance(run.payload, dict) else None),
        "component_label_name": run.args.get("component_label_name", run.payload.get("component_label_name") if isinstance(run.payload, dict) else None),
        "N": int(topn),
        "delta": int(delta),
        "epsilon": float(eps),
        "cv_window_size": int(window_size),
        "beta_available": bool(run.beta is not None),
        "theta_available": bool(run.theta is not None),
        "downstream_status": "not_run:evaluation_error",
    }


def make_checkpoint_load_error_row(
    name: str,
    checkpoint_path: Path,
    status: str,
    topn: int,
    delta: int,
    eps: float,
    window_size: int,
) -> Dict[str, object]:
    checkpoint_kind = "best_joint" if "best" in checkpoint_path.name else ("last_joint" if "last" in checkpoint_path.name else checkpoint_path.stem)
    return {
        "run": str(name),
        "status": str(status),
        "checkpoint": str(checkpoint_path),
        "experiment_dir": str(checkpoint_path.parent),
        "checkpoint_kind": checkpoint_kind,
        "epoch": None,
        "stage": None,
        "component_kind": None,
        "component_label_id": None,
        "component_label_name": None,
        "N": int(topn),
        "delta": int(delta),
        "epsilon": float(eps),
        "cv_window_size": int(window_size),
        "beta_available": False,
        "theta_available": False,
        "downstream_status": "not_run:checkpoint_load_error",
    }


def evaluate_run(run: TopicState, args: argparse.Namespace):
    topn = int(args.topn)
    delta = int(args.delta)
    eps = float(args.eps)
    window_size = int(args.cv_window_size)
    print(f"[Corpus] building reference corpus for {run.name}")
    corpus = build_reference_corpus(run)
    extract_top_words(run, topn=topn)
    word_ids, pair_ids = collect_required_words_and_pairs(run, delta=delta)
    print(
        f"[Corpus] data={corpus.data_path} docs={len(corpus.texts)} vocab={len(corpus.vocab)} "
        f"relevant_words={len(word_ids)} required_pairs={len(pair_ids)}"
    )
    stats = build_window_stats(
        texts=corpus.texts,
        token_to_id=corpus.token_to_id,
        relevant_word_ids=word_ids,
        required_pairs=pair_ids,
        window_size=window_size,
    )
    print(f"[WindowStats] total_windows={stats.total_windows}")
    print(f"[Eval] {run.name} | checkpoint={run.checkpoint_path}")
    by_time_rows = compute_static_metrics(run, corpus, topn=topn, window_size=window_size)
    temporal_rows, by_topic_rows = compute_temporal_metrics(run, stats, topn=topn, delta=delta, eps=eps)
    top_word_rows = build_top_word_rows(run)
    downstream_summary, classification_rows, cluster_contingency_rows = evaluate_downstream(run, corpus, args)
    summary_row = make_summary_row(
        run=run,
        by_time_rows=by_time_rows,
        by_topic_rows=by_topic_rows,
        temporal_rows=temporal_rows,
        corpus=corpus,
        topn=topn,
        delta=delta,
        eps=eps,
        window_size=window_size,
        total_windows=stats.total_windows,
    )
    summary_row.update(downstream_summary)
    return summary_row, by_time_rows, by_topic_rows, temporal_rows, top_word_rows, classification_rows, cluster_contingency_rows


def prepare_summary_dataframe(summary_rows: Sequence[Dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(summary_rows)
    if df.empty:
        return df
    for col in ("TQ_mean", "DTQ", "TTQ"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "score_TQ_DTQ_TTQ" not in df.columns:
        df["score_TQ_DTQ_TTQ"] = df["TQ_mean"] + df["DTQ"] + df["TTQ"]
    else:
        df["score_TQ_DTQ_TTQ"] = pd.to_numeric(df["score_TQ_DTQ_TTQ"], errors="coerce")
    df["rank_by_score"] = df["score_TQ_DTQ_TTQ"].rank(method="min", ascending=False, na_option="bottom").astype("Int64")

    preferred_cols = [
        "rank_by_score",
        "score_TQ_DTQ_TTQ",
        "run",
        "status",
        "checkpoint",
        "experiment_dir",
        "checkpoint_kind",
        "epoch",
        "TQ_mean",
        "DTQ",
        "TTQ",
        "TC_mean",
        "TD_mean",
        "TTC_pair_mean",
        "TTS_mean",
        "K",
        "T",
        "N",
        "reference_docs",
        "reference_data",
    ]
    ordered_cols = [c for c in preferred_cols if c in df.columns]
    ordered_cols.extend(c for c in df.columns if c not in ordered_cols)
    df = df[ordered_cols]
    return df.sort_values(
        by=["score_TQ_DTQ_TTQ", "run"],
        ascending=[False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)


def write_excel(
    output_path: Path,
    summary_rows: Sequence[Dict[str, object]],
    by_time_rows: Sequence[Dict[str, object]],
    by_topic_rows: Sequence[Dict[str, object]],
    temporal_rows: Sequence[Dict[str, object]],
    top_word_rows: Sequence[Dict[str, object]],
    classification_rows: Sequence[Dict[str, object]],
    cluster_contingency_rows: Sequence[Dict[str, object]],
    config_rows: Sequence[Dict[str, object]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df = prepare_summary_dataframe(summary_rows)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(by_time_rows).to_excel(writer, sheet_name="by_time", index=False)
        pd.DataFrame(by_topic_rows).to_excel(writer, sheet_name="by_topic", index=False)
        pd.DataFrame(temporal_rows).to_excel(writer, sheet_name="temporal_pairs", index=False)
        pd.DataFrame(top_word_rows).to_excel(writer, sheet_name="top_words", index=False)
        pd.DataFrame(classification_rows).to_excel(writer, sheet_name="classification_cv", index=False)
        pd.DataFrame(cluster_contingency_rows).to_excel(writer, sheet_name="cluster_contingency", index=False)
        pd.DataFrame(config_rows).to_excel(writer, sheet_name="eval_config", index=False)


def write_summary_csv(summary_csv_path: Path, summary_rows: Sequence[Dict[str, object]]) -> None:
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_summary_dataframe(summary_rows).to_csv(summary_csv_path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    if not _HAS_GENSIM:
        print(f"[Warn] gensim unavailable; TC/TQ will be NaN. ({_GENSIM_ERR})")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output) if args.output else out_dir / "dynamic_topic_eval.xlsx"
    summary_csv_path = Path(args.summary_csv) if args.summary_csv else out_dir / "summary.csv"

    initial_summary_rows: List[Dict[str, object]] = []
    checkpoint_input_kind = "default"
    if args.model_root:
        root = Path(args.model_root).expanduser()
        if not root.is_absolute():
            root = (SCRIPT_DIR / root).resolve()
        else:
            root = root.resolve()
        checkpoints = discover_model_root(str(root), checkpoint_pattern=str(args.checkpoint_pattern))
        checkpoint_input_kind = "model_root"
    else:
        checkpoint_input_kind, resolved_input = resolve_checkpoint_input(args.checkpoint)
        if checkpoint_input_kind == "model_root":
            root = resolved_input
            checkpoints = discover_model_root(str(root), checkpoint_pattern=str(args.checkpoint_pattern))
        else:
            root = resolved_input.parent
            checkpoints = [resolved_input]

    if checkpoint_input_kind == "model_root":
        if not checkpoints:
            raise RuntimeError(f"No checkpoint matched pattern={args.checkpoint_pattern!r} under {root}")
        runs: List[TopicState] = []
        for ckpt in checkpoints:
            run_name = run_name_from_checkpoint(ckpt, root)
            try:
                runs.append(load_topic_state(ckpt, name=run_name))
            except Exception as exc:
                status = f"error:{type(exc).__name__}: {exc}"
                initial_summary_rows.append(
                    make_checkpoint_load_error_row(
                        name=run_name,
                        checkpoint_path=ckpt,
                        status=status,
                        topn=int(args.topn),
                        delta=int(args.delta),
                        eps=float(args.eps),
                        window_size=int(args.cv_window_size),
                    )
                )
                print(f"[Error] failed to load {ckpt}: {exc}")
        print(
            f"[Discover] found {len(checkpoints)} checkpoint files under {root} "
            f"pattern={args.checkpoint_pattern}; loadable={len(runs)} errors={len(initial_summary_rows)}"
        )
    else:
        checkpoint = checkpoints[0]
        runs = [load_topic_state(checkpoint)]
        print(f"[Checkpoint] {checkpoint}")

    summary_rows: List[Dict[str, object]] = list(initial_summary_rows)
    by_time_rows: List[Dict[str, object]] = []
    by_topic_rows: List[Dict[str, object]] = []
    temporal_rows: List[Dict[str, object]] = []
    top_word_rows: List[Dict[str, object]] = []
    classification_rows: List[Dict[str, object]] = []
    cluster_contingency_rows: List[Dict[str, object]] = []

    for run in runs:
        try:
            summary, by_time, by_topic, temporal, words, clf_rows, contingency_rows = evaluate_run(run, args)
            summary_rows.append(summary)
            by_time_rows.extend(by_time)
            by_topic_rows.extend(by_topic)
            temporal_rows.extend(temporal)
            top_word_rows.extend(words)
            classification_rows.extend(clf_rows)
            cluster_contingency_rows.extend(contingency_rows)
            save_topics_by_time(run.beta, run.vocab, str(out_dir / f"{run.name}_topics.txt"), top_n=int(args.topn))
            if len(runs) == 1:
                save_topics_by_time(run.beta, run.vocab, str(out_dir / "topics.txt"), top_n=int(args.topn))
        except Exception as exc:
            run.status = f"error:{type(exc).__name__}: {exc}"
            summary_rows.append(make_error_row(run, int(args.topn), int(args.delta), float(args.eps), int(args.cv_window_size)))
            print(f"[Error] {run.name}: {exc}")

    config_rows = [{
        "output": str(output_path),
        "summary_csv": str(summary_csv_path),
        "checkpoint_input_kind": str(checkpoint_input_kind),
        "model_root": str(root if checkpoint_input_kind == "model_root" else (args.model_root or "")),
        "checkpoint_pattern": str(args.checkpoint_pattern),
        "discovered_checkpoints": int(len(checkpoints)),
        "loadable_runs": int(len(runs)),
        "checkpoint_load_errors": int(len(initial_summary_rows)),
        "num_runs": int(len(runs)),
        "N_top_words": int(args.topn),
        "delta": int(args.delta),
        "epsilon": float(args.eps),
        "cv_window_size": int(args.cv_window_size),
        "reference_corpus": "full dataset texts, cleaned with the checkpoint args",
        "TC": "mean C_V over K topics per time slice; gensim coherence='c_v', window_size=110 by default",
        "TD": "unique top-N words across K topics divided by K*N per time slice",
        "TQ": "TC(t) * TD(t)",
        "TTC_pair_mean": "mean NPMI over N*N cross-time word pairs for the same topic at t and t+delta",
        "TTC_raw_sum": "auxiliary: raw sum of NPMI over N*N cross-time word pairs",
        "cooccurrence_windows": "slide on full token sequences first; then count relevant words inside each original window",
        "TTS": "distribution-vector smoothness: Jensen-Shannon similarity between beta[k,t] and beta[k,t+delta]",
        "TTS_topword_overlap": "auxiliary: top-N overlap ratio, not used as the main TTS",
        "TTQ": "mean over topics of mean_t TTC_pair_mean(k,t)*TTS(k,t)",
        "DTQ": "0.5 * (mean_t TQ(t) + TTQ)",
        "classification": "linear SVM on document-topic theta, stratified CV; theta is reconstructed from the checkpoint when not saved",
        "clustering": "cluster by argmax(theta); purity and arithmetic-normalized NMI against topic_category",
        "skip_downstream": bool(args.skip_downstream),
        "theta_batch_size": int(args.theta_batch_size),
        "svm_folds": int(args.svm_folds),
        "svm_seed": int(args.svm_seed),
        "svm_max_iter": int(args.svm_max_iter),
    }]

    write_excel(
        output_path=output_path,
        summary_rows=summary_rows,
        by_time_rows=by_time_rows,
        by_topic_rows=by_topic_rows,
        temporal_rows=temporal_rows,
        top_word_rows=top_word_rows,
        classification_rows=classification_rows,
        cluster_contingency_rows=cluster_contingency_rows,
        config_rows=config_rows,
    )
    write_summary_csv(summary_csv_path=summary_csv_path, summary_rows=summary_rows)
    print(f"[Saved] {output_path}")
    print(f"[Saved] {summary_csv_path}")
    if summary_rows:
        print(prepare_summary_dataframe(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()



'''
 python reevaluate_dynamic_topics.py   --checkpoint runs/ablation_study/CHNCI   --checkpoint_pattern last_joint.pt   --out_dir runs/ablation_study/CHNCI
'''
