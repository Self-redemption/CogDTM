#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from utils import js_divergence


def topic_diversity(beta: torch.Tensor, top_n: int = 10) -> float:
    beta = beta.float()
    top = beta.topk(int(top_n), dim=-1).indices.reshape(-1).tolist()
    return len(set(top)) / float(max(1, len(top)))


def temporal_topic_smoothness(beta: torch.Tensor, top_n: int = 10) -> float:
    if beta.size(0) <= 1:
        return 1.0
    js = js_divergence(beta[1:].float(), beta[:-1].float()).mean().item()
    return float(1.0 - min(max(js / math.log(2.0), 0.0), 1.0))


def top_overlap(beta: torch.Tensor, top_n: int = 10) -> float:
    if beta.size(0) <= 1:
        return 0.0
    top = beta.topk(int(top_n), dim=-1).indices
    vals = []
    for t in range(1, beta.size(0)):
        for k in range(beta.size(1)):
            vals.append(len(set(top[t, k].tolist()) & set(top[t - 1, k].tolist())) / float(max(1, top_n)))
    return float(np.mean(vals)) if vals else 0.0


def coherence_cv(beta: torch.Tensor, vocab: Sequence[str], tokenized_texts: Optional[List[List[str]]], top_n: int = 10) -> float:
    if tokenized_texts is None:
        return float("nan")
    try:
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel
    except Exception:
        return float("nan")
    topics = []
    top = beta.mean(dim=0).topk(int(top_n), dim=-1).indices.cpu().tolist()
    for ids in top:
        topics.append([vocab[i] for i in ids])
    try:
        dictionary = Dictionary(tokenized_texts)
        cm = CoherenceModel(topics=topics, texts=tokenized_texts, dictionary=dictionary, coherence="c_v")
        return float(cm.get_coherence())
    except Exception:
        return float("nan")


def quick_topic_metrics(beta: torch.Tensor, vocab: Sequence[str], top_n: int = 10, tokenized_texts: Optional[List[List[str]]] = None) -> Dict[str, float]:
    beta = beta.detach().cpu().float()
    return {
        "TC_mean": coherence_cv(beta, vocab, tokenized_texts, top_n=top_n),
        "TD_mean": topic_diversity(beta, top_n=top_n),
        "TTS_mean": temporal_topic_smoothness(beta, top_n=top_n),
        "top_overlap_mean": top_overlap(beta, top_n=top_n),
        "T": int(beta.size(0)),
        "K": int(beta.size(1)),
        "vocab_size": int(beta.size(2)),
    }


def save_topics_by_time(beta: torch.Tensor, vocab: Sequence[str], path: str, top_n: int = 12) -> None:
    beta = beta.detach().cpu().float()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for t in range(beta.size(0)):
            f.write(f"# time={t}\n")
            top = beta[t].topk(int(top_n), dim=-1).indices.tolist()
            for k, ids in enumerate(top):
                words = [vocab[i] for i in ids]
                f.write(f"topic_{k:03d}\t" + " ".join(words) + "\n")
            f.write("\n")
