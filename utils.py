#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import json
import os
import random
import re
from typing import Any, List, Optional, Sequence

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_literal_eval(x: Any) -> Optional[Any]:
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple, dict)):
        return x
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    s = s.replace("\n", " ").replace("\t", " ").strip()
    s = re.sub(r"np\.float32\(([^()]*)\)", r"\1", s)
    s = re.sub(r"numpy\.float32\(([^()]*)\)", r"\1", s)
    s = re.sub(r"np\.float64\(([^()]*)\)", r"\1", s)
    s = re.sub(r"numpy\.float64\(([^()]*)\)", r"\1", s)
    if s.startswith("array(") and s.endswith(")"):
        s = s[len("array("):-1].strip()
    if s.startswith("tensor(") and s.endswith(")"):
        s = s[len("tensor("):-1].strip()
    obj = None
    try:
        obj = json.loads(s)
    except Exception:
        pass
    if obj is None:
        try:
            obj = ast.literal_eval(s)
        except Exception:
            obj = None
    if obj is None:
        stripped = s.strip().strip("[]")
        if stripped and re.fullmatch(r"[-+0-9eE.,\s]+", stripped):
            parts = [z for z in re.split(r"[\s,]+", stripped) if z]
            try:
                obj = [float(z) for z in parts]
            except Exception:
                obj = None
    if isinstance(obj, dict):
        for key in ["labels", "label", "probs", "prob", "scores", "score", "distortion_labels"]:
            if key in obj:
                obj = obj[key]
                break
    return obj


def parse_mlp_layers(s: str | Sequence[int]) -> List[int]:
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p.float().clamp_min(eps)
    q = q.float().clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(eps)
    m = 0.5 * (p + q)
    return 0.5 * ((p * (p.log() - m.log())).sum(dim=-1) + (q * (q.log() - m.log())).sum(dim=-1))


class NullGradScaler:
    def scale(self, loss):
        return loss
    def unscale_(self, optimizer):
        return None
    def step(self, optimizer):
        optimizer.step()
    def update(self):
        return None


def build_grad_scaler(enabled: bool):
    if enabled and torch.cuda.is_available():
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler("cuda", enabled=True)
        return torch.cuda.amp.GradScaler(enabled=True)
    return NullGradScaler()
