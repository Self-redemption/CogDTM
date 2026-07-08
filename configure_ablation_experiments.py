#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate configs and run commands for CogDTM ablation experiments."""
from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path
from typing import Dict, Iterable, List

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_CONFIG = SCRIPT_DIR / "configs" / "train_CHNCI.yaml"


def simple_yaml_scalar(value: str):
    s = value.strip()
    if not s:
        return ""
    low = s.lower()
    if low in {"null", "~"}:
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def simple_yaml_load(text: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if key:
            out[key] = simple_yaml_scalar(value)
    return out


def simple_yaml_dump(cfg: Dict[str, object]) -> str:
    lines = []
    for key, value in cfg.items():
        if value is None:
            rendered = "null"
        elif isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, (int, float)):
            rendered = str(value)
        else:
            rendered = json.dumps(str(value), ensure_ascii=False)
        lines.append(f"{key}: {rendered}")
    return "\n".join(lines) + "\n"


def parse_int_list(text: str) -> List[int]:
    out: List[int] = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise ValueError("integer list cannot be empty")
    return out


def load_yaml(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        if yaml is not None and hasattr(yaml, "safe_load"):
            value = yaml.safe_load(f) or {}
        else:
            value = simple_yaml_load(f.read())
    if not isinstance(value, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return value


def save_yaml(path: Path, cfg: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if yaml is not None and hasattr(yaml, "safe_dump"):
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        else:
            f.write(simple_yaml_dump(cfg))


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def quote_cmd(parts: Iterable[object]) -> str:
    return " ".join(shlex.quote(str(x)) for x in parts)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate ablation configs from a fixed CogDTM config.")
    ap.add_argument("--base_config", type=str, default=str(DEFAULT_BASE_CONFIG))
    ap.add_argument("--config_dir", type=str, default=str(SCRIPT_DIR / "configs" / "ablation_study"))
    ap.add_argument("--run_root", type=str, default=str(SCRIPT_DIR / "runs" / "ablation_study"))
    ap.add_argument("--python_bin", type=str, default="python")
    ap.add_argument("--train_script", type=str, default=str(SCRIPT_DIR / "train_ndftm.py"))
    ap.add_argument("--eval_script", type=str, default=str(SCRIPT_DIR / "reevaluate_dynamic_topics.py"))
    ap.add_argument("--lowrank_dims", type=str, default="24,48,96,192,300")
    ap.add_argument("--skip_downstream", action="store_true", default=True)
    return ap.parse_args()


def with_common(cfg: Dict[str, object], name: str, run_root: Path) -> Dict[str, object]:
    out = dict(cfg)
    out["out_dir"] = str(run_root / name)
    out["load_checkpoint"] = ""
    out["experiment_name"] = name
    return out


def build_experiments(
    base: Dict[str, object],
    config_dir: Path,
    run_root: Path,
    lowrank_dims: List[int],
) -> List[Dict[str, object]]:
    embedding_dim = int(base.get("embedding_dim", 300))
    base_lowrank = int(base.get("stance_lowrank_dim", min(96, embedding_dim)))
    dims: List[int] = []
    for dim in lowrank_dims + [base_lowrank, embedding_dim]:
        dim = int(dim)
        if 1 <= dim <= embedding_dim and dim not in dims:
            dims.append(dim)

    experiments: List[Dict[str, object]] = []

    def add(name: str, kind: str, description: str, updates: Dict[str, object]) -> None:
        cfg = with_common(base, name, run_root)
        cfg.update(updates)
        cfg["experiment_kind"] = kind
        path = config_dir / f"{name}.yaml"
        save_yaml(path, cfg)
        experiments.append(
            {
                "name": name,
                "kind": kind,
                "description": description,
                "config": str(path),
                "out_dir": str(cfg["out_dir"]),
                "updates": json.dumps(updates, ensure_ascii=False, sort_keys=True),
            }
        )

    add(
        "full_reference",
        "reference",
        "Full model with spike-and-slab stance, full semantic/label evidence, Pperp projection, and document cognition residuals.",
        {
            "disable_stance": False,
            "stance_prior_type": "spike_slab",
            "stance_evidence_mode": "full",
            "stance_word_feature_type": "embedding_residual",
            "stance_fusion_mode": "concat",
            "stance_fusion_dim": int(base.get("stance_fusion_dim", 256)),
            "disable_residual_projection": False,
            "cognition_label_control": "none",
            "stance_lowrank_dim": base_lowrank,
        },
    )
    add(
        "ablation_gaussian_prior",
        "ablation",
        "Gaussian smoothed stance prior: stance_prior_type=gaussian.",
        {
            "disable_stance": False,
            "stance_prior_type": "gaussian",
            "stance_smooth_transition_std": float(base.get("alpha_transition_std", 0.05)),
            "stance_evidence_mode": "full",
        },
    )
    add(
        "ablation_label_only_evidence",
        "ablation",
        "Label-only stance evidence: stance_evidence_mode=label_only.",
        {
            "disable_stance": False,
            "stance_prior_type": "spike_slab",
            "stance_evidence_mode": "label_only",
        },
    )
    add(
        "ablation_direct_word_distribution",
        "ablation",
        "Use observed topic-word distributions directly as stance evidence instead of converting them to word-embedding residuals.",
        {
            "disable_stance": False,
            "stance_prior_type": "spike_slab",
            "stance_evidence_mode": "full",
            "stance_word_feature_type": "distribution",
            "stance_fusion_mode": "concat",
        },
    )
    add(
        "ablation_direct_word_distribution_residual",
        "ablation",
        "Use vocabulary-space observed-minus-event word-distribution residuals as stance evidence.",
        {
            "disable_stance": False,
            "stance_prior_type": "spike_slab",
            "stance_evidence_mode": "full",
            "stance_word_feature_type": "distribution_residual",
            "stance_fusion_mode": "concat",
        },
    )
    for fusion_name, fusion_desc in [
        ("project_add", "Project word-distribution residuals and cognition labels into a shared space and add them."),
        ("gated", "Use cognition labels to gate word-distribution residual features."),
        ("film", "Use cognition labels to FiLM-modulate projected word-distribution residual features."),
        ("word_only", "Use word-distribution residual evidence without cognition-label evidence in the stance encoder."),
        ("cognition_only", "Use cognition-label evidence without word-distribution residual evidence in the stance encoder."),
    ]:
        add(
            f"ablation_fusion_{fusion_name}",
            "fusion_ablation",
            fusion_desc,
            {
                "disable_stance": False,
                "stance_prior_type": "spike_slab",
                "stance_evidence_mode": "full",
                "stance_word_feature_type": "distribution_residual",
                "stance_fusion_mode": fusion_name,
                "stance_fusion_dim": int(base.get("stance_fusion_dim", 256)),
            },
        )
    add(
        "ablation_no_label_drift_driver",
        "ablation",
        "Remove label-drift jump driver by fixing w_label=0.",
        {
            "disable_stance": False,
            "stance_prior_type": "spike_slab",
            "stance_evidence_mode": "full",
            "stance_jump_label_weight": 0.0,
            "w_label": 0.0,
        },
    )
    add(
        "ablation_no_residual_projection",
        "ablation",
        "Ablate Pperp by using raw cognition residuals without orthogonal projection.",
        {
            "disable_stance": False,
            "disable_residual_projection": True,
        },
    )
    add(
        "ablation_no_doc_residual",
        "ablation",
        "Remove document-level cognition residuals: residual_scale=0.",
        {
            "disable_stance": False,
            "residual_scale": 0.0,
        },
    )
    add(
        "negative_control_shuffle_labels",
        "negative_control",
        "Shuffle cognition labels among valid documents while preserving the empirical label multiset.",
        {
            "cognition_label_control": "shuffle",
            "cognition_label_control_seed": int(base.get("seed", 42)),
        },
    )
    add(
        "negative_control_random_labels",
        "negative_control",
        "Sample random cognition labels from the empirical marginal distribution.",
        {
            "cognition_label_control": "random",
            "cognition_label_control_seed": int(base.get("seed", 42)),
        },
    )

    for dim in dims:
        add(
            f"probe_lowrank_{int(dim):03d}",
            "lowrank_probe",
            f"Low-rank sensitivity probe: stance_lowrank_dim={int(dim)}.",
            {
                "disable_stance": False,
                "stance_prior_type": "spike_slab",
                "stance_evidence_mode": "full",
                "stance_lowrank_dim": int(dim),
            },
        )

    return experiments


def write_run_scripts(args: argparse.Namespace, experiments: List[Dict[str, object]], config_dir: Path) -> None:
    run_all = config_dir / "run_all.sh"
    eval_all = config_dir / "evaluate_all.sh"
    train_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    eval_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]

    for exp in experiments:
        cfg = str(exp["config"])
        out_dir = str(exp["out_dir"])
        train_lines.append(f"echo '[Train] {exp['name']}'")
        train_lines.append(quote_cmd([args.python_bin, args.train_script, "--config", cfg]))
        train_lines.append("")

        eval_out = str(Path(out_dir) / "reeval")
        eval_xlsx = str(Path(eval_out) / "dynamic_topic_eval.xlsx")
        eval_cmd = [
            args.python_bin,
            args.eval_script,
            "--checkpoint",
            str(Path(out_dir) / "best_joint.pt"),
            "--out_dir",
            eval_out,
            "--output",
            eval_xlsx,
        ]
        if bool(args.skip_downstream):
            eval_cmd.append("--skip_downstream")
        eval_lines.append(f"echo '[Eval] {exp['name']}'")
        eval_lines.append(quote_cmd(eval_cmd))
        eval_lines.append("")

    for path, lines in [(run_all, train_lines), (eval_all, eval_lines)]:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines).rstrip() + "\n")
        path.chmod(0o755)


def main() -> None:
    args = parse_args()
    base_config = Path(args.base_config).expanduser().resolve()
    config_dir = Path(args.config_dir).expanduser().resolve()
    run_root = Path(args.run_root).expanduser().resolve()
    base = load_yaml(base_config)
    experiments = build_experiments(base, config_dir, run_root, parse_int_list(args.lowrank_dims))
    write_json(config_dir / "manifest.json", {"base_config": str(base_config), "experiments": experiments})
    write_csv(config_dir / "manifest.csv", experiments)
    write_run_scripts(args, experiments, config_dir)
    print(f"[Saved] configs: {config_dir}")
    print(f"[Saved] manifest: {config_dir / 'manifest.csv'}")
    print(f"[Saved] train script: {config_dir / 'run_all.sh'}")
    print(f"[Saved] eval script: {config_dir / 'evaluate_all.sh'}")


if __name__ == "__main__":
    main()
