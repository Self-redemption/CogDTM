#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict

import torch

from data import build_joint_training_data, build_tokenized_texts
from evaluate import quick_topic_metrics, save_topics_by_time
from ndftm_model import NDFTMFinal
from utils import build_grad_scaler, ensure_dir, js_divergence, parse_mlp_layers, save_json, set_seed

try:
    import yaml
except Exception:
    yaml = None


def _simple_yaml_scalar(value: str):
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


def _simple_yaml_load(text: str) -> Dict:
    out = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        if key:
            out[key] = _simple_yaml_scalar(value)
    return out


def load_yaml_config(path: str) -> Dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        if yaml is not None and hasattr(yaml, "safe_load"):
            cfg = yaml.safe_load(f) or {}
        else:
            cfg = _simple_yaml_load(f.read())
    flat = {}
    def rec(d):
        for k, v in d.items():
            if isinstance(v, dict):
                rec(v)
            else:
                flat[k] = v
    rec(cfg)
    return flat


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Event-Cognition Disentangled Jump Dynamic Embedded Topic Model.")
    ap.add_argument("--config", type=str, default="")

    # Data.
    ap.add_argument("--data", type=str, default="data/train_congitive_label/labeled_CHNCI.csv")
    ap.add_argument("--label_map_path", type=str, default="data/train_congitive_label/minilm_seqcls/label2id.json")
    ap.add_argument("--embedding_path", type=str, default="data/sgns.weibo.bigram-char")
    ap.add_argument("--stopwords_path", type=str, default="data/hit_stopwords.txt")
    ap.add_argument("--max_vocab", type=int, default=5000)
    ap.add_argument("--min_df", type=int, default=3)
    ap.add_argument("--max_df", type=float, default=0.2)
    ap.add_argument("--hard_cognition_dirichlet_strength", type=float, default=32.0)
    ap.add_argument("--hard_cognition_min_confidence", type=float, default=0.0)
    ap.add_argument("--no_distortion_label_id", type=int, default=3, help="normal/no-distortion label id; this model assumes pred_id=0 is normal")
    ap.add_argument("--cognition_label_control", type=str, default="none", choices=["none", "shuffle", "random"],
                    help="Negative-control cognition labels: none, shuffle valid labels, or sample random labels from the empirical marginal.")
    ap.add_argument("--cognition_label_control_seed", type=int, default=None)

    # Optional contextual recognition encoder for q(theta_d) only.
    ap.add_argument("--doc_encoder_type", type=str, default="bow", choices=["bow", "sbert", "sentence_bert", "contextual"])
    ap.add_argument("--sbert_model_name", type=str, default="shibing624/text2vec-base-chinese")
    ap.add_argument("--sbert_cache_dir", type=str, default="cache")
    ap.add_argument("--sbert_cache_path", type=str, default="")
    ap.add_argument("--sbert_batch_size", type=int, default=128)
    ap.add_argument("--sbert_device", type=str, default="")
    ap.add_argument("--sbert_text_col", type=str, default="tokens_str")
    ap.add_argument("--sbert_project_dim", type=int, default=256)

    # Runtime.
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pin_memory", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--save_every", type=int, default=60)
    ap.add_argument("--log_every", type=int, default=3)
    ap.add_argument("--out_dir", type=str, default="runs/main")
    ap.add_argument("--val_ratio", type=float, default=0.0)

    # Model.
    ap.add_argument("--k", type=int, default=80)
    ap.add_argument("--embedding_dim", type=int, default=300)
    ap.add_argument("--mlp_layers", type=str, default="250,250")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--train_word_embeddings", action="store_true")
    ap.add_argument("--theta_prior_std", type=float, default=1.0)
    ap.add_argument("--alpha_init_std", type=float, default=1.0)
    ap.add_argument("--alpha_transition_std", type=float, default=0.05)
    ap.add_argument("--stance_lowrank_dim", type=int, default=16)
    ap.add_argument("--stance_init_std", type=float, default=0.10)
    ap.add_argument("--stance_base_scale", type=float, default=0.05)
    ap.add_argument("--stance_min_scale", type=float, default=1e-3)
    ap.add_argument("--stance_label_weight", type=float, default=2.0)
    ap.add_argument("--stance_app_weight", type=float, default=1.0)
    ap.add_argument("--stance_student_df", type=float, default=3.0)
    ap.add_argument("--stance_spike_std", type=float, default=0.03)
    ap.add_argument("--stance_slab_scale", type=float, default=0.5)
    ap.add_argument("--stance_jump_logit_bias", type=float, default=-3.0)
    ap.add_argument("--stance_jump_label_weight", type=float, default=2.0)
    ap.add_argument("--stance_jump_lex_weight", type=float, default=1.0)
    ap.add_argument("--stance_prior_type", type=str, default="spike_slab", choices=["spike_slab", "gaussian"])
    ap.add_argument("--stance_smooth_transition_std", type=float, default=0.05)
    ap.add_argument("--stance_evidence_mode", type=str, default="full", choices=["full", "label_only"])
    ap.add_argument("--stance_word_feature_type", type=str, default="embedding_residual",
                    choices=["embedding_residual", "distribution_residual", "distribution"],
                    help="Word evidence for q(stance): embedding_residual keeps the original y@rho residual; distribution* uses vocabulary-space word distributions directly.")
    ap.add_argument("--stance_fusion_mode", type=str, default="concat",
                    choices=["concat", "project_add", "gated", "film", "word_only", "cognition_only"],
                    help="How to combine word evidence and cognition-label evidence before the stance encoder.")
    ap.add_argument("--stance_fusion_dim", type=int, default=256)
    ap.add_argument("--disable_stance", action="store_true")
    ap.add_argument("--w_label", type=float, default=None, help="Alias for stance_jump_label_weight; set to 0 for the no-label-drift-driver ablation.")
    ap.add_argument("--obs_count_tau", type=float, default=10.0, help="effective-count shrinkage saved with stance inference evidence")
    ap.add_argument("--label_driver_smoothing", type=float, default=1.0, help="Dirichlet smoothing lambda_g for hard pred_id label proportions.")
    ap.add_argument("--residual_scale", type=float, default=1.0)
    ap.add_argument("--disable_residual_projection", action="store_true", help="Ablate P^perp by using raw cognition residuals without orthogonal projection.")
    ap.add_argument("--projection_eps", type=float, default=1e-4)
    ap.add_argument("--logit_scale_init", type=float, default=1.0)
    ap.add_argument("--logit_scale_max", type=float, default=10.0)
    ap.add_argument("--time_bow_project_dim", type=int, default=128)
    ap.add_argument("--time_lstm_dim", type=int, default=128)
    ap.add_argument("--final_contrast_temperature", type=float, default=0.1)
    ap.add_argument("--final_etc_weight_neg", type=float, default=0.0)
    ap.add_argument("--final_etc_weight_pos", type=float, default=0.0)
    ap.add_argument("--final_uwe_weight", type=float, default=0.0)
    ap.add_argument("--final_uwe_topk", type=int, default=15)
    ap.add_argument("--final_regularizer_start_epoch", type=int, default=40,
                    help="ETC/UWE on alpha-only event backbones are disabled through this epoch and enabled from the next epoch.")

    # ELBO weights plus optional final-topic contrastive regularizers.
    ap.add_argument("--lambda_rec", type=float, default=1.0)
    ap.add_argument("--lambda_doc_kl", type=float, default=0.1)
    ap.add_argument("--lambda_alpha_kl", type=float, default=1.0)
    ap.add_argument("--lambda_stance_kl", type=float, default=1.0)

    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--compute_coherence", action="store_true")
    ap.add_argument("--load_checkpoint", type=str, default="")

    defaults = vars(ap.parse_args([]))
    cfg = load_yaml_config(os.environ.get("CS_NDFTM_CONFIG", ""))
    partial, _ = ap.parse_known_args()
    if partial.config:
        cfg.update(load_yaml_config(partial.config))
    ap.set_defaults(**{k: v for k, v in cfg.items() if k in defaults})
    return ap.parse_args()

@dataclass
class CognitiveObservationStats:
    obs_residual: torch.Tensor
    obs_weight: torch.Tensor
    obs_count: torch.Tensor
    label_dist: torch.Tensor
    label_driver: torch.Tensor
    app_driver: torch.Tensor


@dataclass
class ExportedTopicBetas:
    alpha: torch.Tensor
    stance: torch.Tensor
    stance_jump_prior: torch.Tensor
    stance_jump_posterior: torch.Tensor
    beta_final: torch.Tensor
    beta_event: torch.Tensor
    final_residual: torch.Tensor
    final_topic: torch.Tensor


@torch.no_grad()
def build_cognitive_observation_stats(
    model: NDFTMFinal,
    data_loader,
    device: torch.device,
    obs_count_tau: float,
    label_driver_smoothing: float = 1.0,
    stance_evidence_mode: str = "full",
) -> CognitiveObservationStats:
    """Build topic-level stance inference evidence from corpus residual statistics."""
    was_training = model.training
    model.eval()
    T, K, C = model.num_times, model.num_topics, model.cognition_dim
    V, E = model.vocab_dim, model.embedding_dim
    dtype = torch.float32
    sum_bow = torch.zeros(T, K, V, device=device, dtype=dtype)
    sum_w = torch.zeros(T, K, device=device, dtype=dtype)
    label_sum = torch.zeros(T, K, C, device=device, dtype=dtype)
    normal_id = int(max(0, min(model.no_distortion_label_id, C - 1)))

    for batch in data_loader:
        batch = batch.to(device, non_blocking=False)
        theta = model.infer_theta_only(batch).detach().to(dtype=dtype)
        hard_label = batch.hard_label.long()
        target_valid = batch.target_valid.float().view(-1) > 0.5 if batch.target_valid is not None else torch.ones_like(hard_label, dtype=torch.bool)
        valid_label = (hard_label >= 0) & (hard_label < C) & target_valid
        channel_idx = torch.where(valid_label, hard_label.clamp(0, C - 1), torch.full_like(hard_label, normal_id))
        bow = (batch.recon_bow if batch.recon_bow is not None else batch.bow).detach().to(device=device, dtype=dtype)
        time_idx = batch.time_idx.long().clamp(0, T - 1)
        for t_val in torch.unique(time_idx):
            t_mask = time_idx == t_val
            if not bool(t_mask.any()):
                continue
            t_int = int(t_val.detach().cpu().item())
            theta_t = theta[t_mask]
            bow_t = bow[t_mask]
            sum_bow[t_int].add_(theta_t.transpose(0, 1).matmul(bow_t))
            sum_w[t_int].add_(theta_t.sum(dim=0))
            for c_idx_t in torch.unique(channel_idx[t_mask]):
                c_idx = int(c_idx_t.detach().cpu().item())
                if not (0 <= c_idx < C):
                    continue
                mask = t_mask & (channel_idx == c_idx_t)
                if not bool(mask.any()):
                    continue
                label_sum[t_int, :, c_idx].add_(theta[mask].sum(dim=0))

    bow_mass = sum_bow.sum(dim=-1, keepdim=True)
    y_tk = sum_bow / bow_mass.clamp_min(1e-8)
    rho = model.rho.detach().to(device=device, dtype=dtype)

    alpha = model.mu_q_alpha.detach().to(device=device, dtype=dtype)
    evt_logits = model.logit_scale.detach().to(device=device, dtype=dtype) * torch.matmul(alpha, rho.t())
    beta_evt = torch.softmax(evt_logits, dim=-1)
    word_feature_type = str(getattr(model, "stance_word_feature_type", "embedding_residual")).lower().strip()
    if word_feature_type == "embedding_residual":
        y_embed = torch.einsum("tkv,ve->tke", y_tk, rho)
        evt_embed = torch.matmul(beta_evt, rho)
        obs_residual = y_embed - evt_embed
        obs_residual, _ = model._project_residual(alpha, obs_residual)
    elif word_feature_type == "distribution_residual":
        obs_residual = y_tk - beta_evt
    elif word_feature_type == "distribution":
        obs_residual = y_tk
    else:
        raise ValueError(f"Unsupported stance_word_feature_type={word_feature_type!r}")

    tau = float(max(obs_count_tau, 1e-8))
    obs_weight = sum_w / (sum_w + tau)
    obs_weight = torch.where(sum_w > 1e-8, obs_weight, torch.zeros_like(obs_weight))

    lam = float(max(label_driver_smoothing, 0.0))
    label_mass = label_sum.sum(dim=-1, keepdim=True)
    label_dist = (label_sum + lam / float(max(1, C))) / (label_mass + lam).clamp_min(1e-8)
    valid_label_dist = label_mass.squeeze(-1) > 1e-8
    label_driver = torch.zeros(T, K, device=device, dtype=dtype)
    if T > 1:
        js = js_divergence(label_dist[1:], label_dist[:-1]).clamp_min(0.0).to(dtype=dtype)
        valid_pair = valid_label_dist[1:] & valid_label_dist[:-1]
        label_driver[1:] = torch.where(valid_pair, js, torch.zeros_like(js))

    app_driver = torch.zeros(T, K, device=device, dtype=dtype)
    if T > 1:
        app = (obs_residual[1:] - obs_residual[:-1]).norm(dim=-1)
        valid_app = (sum_w[1:] > 1e-8) & (sum_w[:-1] > 1e-8)
        app_driver[1:] = torch.where(valid_app, app, torch.zeros_like(app))
        positive = app_driver[app_driver > 0]
        if int(positive.numel()) > 0:
            app_driver = (app_driver / positive.median().clamp_min(1e-6)).clamp(max=5.0)

    if str(stance_evidence_mode or "full").lower().strip() == "label_only":
        obs_residual = torch.zeros_like(obs_residual)
        app_driver = torch.zeros_like(app_driver)

    if was_training:
        model.train()
    return CognitiveObservationStats(
        obs_residual=obs_residual.detach(),
        obs_weight=obs_weight.detach(),
        obs_count=sum_w.detach(),
        label_dist=label_dist.detach(),
        label_driver=label_driver.detach(),
        app_driver=app_driver.detach(),
    )


@torch.no_grad()
def export_global_topic_betas(model: NDFTMFinal, data_loader, device: torch.device, obs_stats: CognitiveObservationStats) -> ExportedTopicBetas:
    """Export beta for the corpus-level final topic: alpha plus document-weighted stance-channel residuals."""
    was_training = model.training
    model.eval()
    T, K, E = model.num_times, model.num_topics, model.embedding_dim
    dtype = torch.float32
    alpha = model.mu_q_alpha.detach().to(device=device, dtype=dtype)
    if model.disable_stance:
        stance = torch.zeros(T, K, model.stance_lowrank_dim, device=device, dtype=dtype)
        stance_jump_prior = torch.zeros(T, K, device=device, dtype=dtype)
        stance_jump_posterior = torch.zeros(T, K, device=device, dtype=dtype)
    else:
        stance, _, _, _, _, _, stance_jump_prior, stance_jump_posterior = model.q_stance(
            obs_stats.obs_residual,
            obs_stats.label_dist,
            obs_stats.label_driver,
            obs_stats.app_driver,
            obs_stats.obs_count,
        )
    stance = stance.detach().to(device=device, dtype=dtype)
    channels = model.normalized_cog_channels.detach().to(device=device, dtype=dtype)
    basis = model.normalized_cognition_basis.detach().to(device=device, dtype=dtype)
    residual_sum = torch.zeros(T, K, E, device=device, dtype=dtype)
    weight_sum = torch.zeros(T, K, 1, device=device, dtype=dtype)

    if model.disable_stance or float(model.residual_scale) == 0.0 or float(model.runtime_residual_scale) == 0.0:
        final_residual = torch.zeros(T, K, E, device=device, dtype=dtype)
        final_topic = alpha
        rho = model.rho.detach().to(device=device, dtype=dtype)
        scale = model.logit_scale.detach().to(device=device, dtype=dtype)
        beta_event = torch.softmax(scale * torch.matmul(alpha, rho.t()), dim=-1)
        if was_training:
            model.train()
        return ExportedTopicBetas(
            alpha=alpha.detach(),
            stance=stance.detach(),
            stance_jump_prior=stance_jump_prior.detach(),
            stance_jump_posterior=stance_jump_posterior.detach(),
            beta_final=beta_event.detach(),
            beta_event=beta_event.detach(),
            final_residual=final_residual.detach(),
            final_topic=final_topic.detach(),
        )

    for batch in data_loader:
        batch = batch.to(device, non_blocking=False)
        theta = model.infer_theta_only(batch).detach().to(dtype=dtype)
        hard_label = batch.hard_label.long()
        channel_idx = model.document_cognition(hard_label, batch.target_valid)
        u_y = channels.index_select(0, channel_idx)
        time_idx = batch.time_idx.long().clamp(0, T - 1)
        alpha_t = alpha[time_idx]
        stance_t = stance[time_idx]
        interaction = stance_t * u_y[:, None, :]
        raw_residual = torch.einsum("er,bkr->bke", basis, interaction)
        residual, _ = model._project_residual(alpha_t, raw_residual)
        residual = residual * float(model.residual_scale) * float(model.runtime_residual_scale)
        weighted = theta.unsqueeze(-1) * residual
        for t_val in torch.unique(time_idx):
            mask = time_idx == t_val
            if not bool(mask.any()):
                continue
            t_int = int(t_val.detach().cpu().item())
            residual_sum[t_int].add_(weighted[mask].sum(dim=0))
            weight_sum[t_int].add_(theta[mask].sum(dim=0).view(K, 1))

    final_residual = torch.where(weight_sum > 1e-8, residual_sum / weight_sum.clamp_min(1e-8), torch.zeros_like(residual_sum))
    final_topic = alpha + final_residual
    rho = model.rho.detach().to(device=device, dtype=dtype)
    scale = model.logit_scale.detach().to(device=device, dtype=dtype)
    beta_final = torch.softmax(scale * torch.matmul(final_topic, rho.t()), dim=-1)
    beta_event = torch.softmax(scale * torch.matmul(alpha, rho.t()), dim=-1)
    if was_training:
        model.train()
    return ExportedTopicBetas(
        alpha=alpha.detach(),
        stance=stance.detach(),
        stance_jump_prior=stance_jump_prior.detach(),
        stance_jump_posterior=stance_jump_posterior.detach(),
        beta_final=beta_final.detach(),
        beta_event=beta_event.detach(),
        final_residual=final_residual.detach(),
        final_topic=final_topic.detach(),
    )


def final_regularizer_runtime_weight(args, epoch: int) -> float:
    return 1.0 if int(epoch) > int(args.final_regularizer_start_epoch) else 0.0


def compute_loss(args, out: Dict[str, torch.Tensor]) -> torch.Tensor:
    return (
        float(args.lambda_rec) * out["nll"]
        + float(args.lambda_doc_kl) * out["doc_kl"]
        + float(args.lambda_alpha_kl) * out["alpha_kl"]
        + float(args.lambda_stance_kl) * out["stance_kl"]
        + out["final_contrast_loss"]
    )


def load_shape_compatible(model: torch.nn.Module, path: str) -> None:
    if not str(path).strip():
        return
    print(f"[LoadCheckpoint] {path}")
    ckpt = torch.load(path, map_location="cpu")
    src = ckpt.get("state_dict", ckpt)
    dst = model.state_dict()
    partial = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
    model.load_state_dict(partial, strict=False)
    print(f"[LoadCheckpoint] loaded={len(partial)} skipped={len(src)-len(partial)}")


def f4(x) -> str:
    return f"{float(x):.4f}"


def format_epoch_log(args, rec: Dict[str, float]) -> str:
    return (
        f"[ECDJ-DTM] Epoch {int(rec['epoch']):04d}/{args.epochs} | "
        f"loss={f4(rec['loss'])} | nll={f4(rec['nll'])} | "
        f"kl=doc/alpha/stance {f4(rec['doc_kl'])}/{f4(rec['alpha_kl'])}/{f4(rec['stance_kl'])} | "
        f"theta_ent/max/eff={f4(rec['theta_ent'])}/{f4(rec['theta_max'])}/{f4(rec['eff_theta'])} | "
        f"alpha_etc/uwe/active={f4(rec['final_etc'])}/{f4(rec['final_uwe'])}/{f4(rec['final_reg_weight'])} | "
        f"stance_step/max={f4(rec['stance_step'])}/{f4(rec['stance_jump_max'])} | "
        f"cog_strength/max={f4(rec['doc_cog_strength'])}/{f4(rec['doc_cog_strength_max'])} | "
        f"residual/raw/orth={f4(rec['residual_norm'])}/{f4(rec['raw_residual_norm'])}/{f4(rec['projection_orth_error'])} | "
        f"label/app/jump_pi/post={f4(rec['label_driver'])}/{f4(rec['app_driver'])}/{f4(rec['stance_jump_prior'])}/{f4(rec['stance_jump_posterior'])} | "
        f"logit_scale={f4(rec['logit_scale'])} | skipped_nf={int(rec['skipped_nonfinite'])}"
    )


def main():
    args = parse_args()
    if args.w_label is not None:
        args.stance_jump_label_weight = float(args.w_label)
    set_seed(args.seed)
    ensure_dir(args.out_dir)
    if str(args.device).startswith("cuda"):
        args.pin_memory = True if not args.pin_memory else args.pin_memory
    args.amp = False if args.no_amp else bool(args.amp)
    device = torch.device(args.device)
    print(f"[Device] {device}")

    joint = build_joint_training_data(
        csv_path=args.data,
        label2id_path=args.label_map_path,
        embedding_path=args.embedding_path,
        max_vocab=args.max_vocab,
        min_df=args.min_df,
        max_df=args.max_df,
        stopwords_path=args.stopwords_path,
        hard_cognition_dirichlet_strength=args.hard_cognition_dirichlet_strength,
        hard_cognition_min_confidence=args.hard_cognition_min_confidence,
        no_distortion_label_id=args.no_distortion_label_id,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        doc_encoder_type=args.doc_encoder_type,
        sbert_model_name=args.sbert_model_name,
        sbert_cache_dir=args.sbert_cache_dir,
        sbert_cache_path=args.sbert_cache_path,
        sbert_batch_size=args.sbert_batch_size,
        sbert_device=args.sbert_device,
        sbert_text_col=args.sbert_text_col,
        cognition_label_control=args.cognition_label_control,
        cognition_label_control_seed=args.cognition_label_control_seed,
    )
    bundle = joint.bundle
    if int(args.no_distortion_label_id) < 0:
        args.no_distortion_label_id = int(bundle.label_meta.get("no_distortion_label_id", 0))
        print(f"[Info] inferred no_distortion_label_id={args.no_distortion_label_id}")
    if bundle.embedding_weights.size(1) != args.embedding_dim:
        print(f"[Info] Override embedding_dim: config={args.embedding_dim}, actual={bundle.embedding_weights.size(1)}")
        args.embedding_dim = int(bundle.embedding_weights.size(1))

    model = NDFTMFinal(
        vocab_dim=len(bundle.vocab),
        num_topics=args.k,
        num_times=bundle.num_time_steps,
        topic_embedding_dim=args.embedding_dim,
        topic_word_init=bundle.embedding_weights,
        train_word_embeddings=args.train_word_embeddings,
        hidden_dims=parse_mlp_layers(args.mlp_layers),
        dropout=args.dropout,
        delta=args.delta,
        cognition_dim=bundle.used_label_dim,
        no_distortion_label_id=args.no_distortion_label_id,
        theta_prior_std=args.theta_prior_std,
        alpha_init_std=args.alpha_init_std,
        alpha_transition_std=args.alpha_transition_std,
        stance_lowrank_dim=args.stance_lowrank_dim,
        stance_init_std=args.stance_init_std,
        stance_base_scale=args.stance_base_scale,
        stance_min_scale=args.stance_min_scale,
        stance_label_weight=args.stance_label_weight,
        stance_app_weight=args.stance_app_weight,
        stance_student_df=args.stance_student_df,
        stance_spike_std=args.stance_spike_std,
        stance_slab_scale=args.stance_slab_scale,
        stance_jump_logit_bias=args.stance_jump_logit_bias,
        stance_jump_label_weight=args.stance_jump_label_weight,
        stance_jump_lex_weight=args.stance_jump_lex_weight,
        stance_prior_type=args.stance_prior_type,
        stance_smooth_transition_std=args.stance_smooth_transition_std,
        stance_evidence_mode=args.stance_evidence_mode,
        stance_word_feature_type=args.stance_word_feature_type,
        stance_fusion_mode=args.stance_fusion_mode,
        stance_fusion_dim=args.stance_fusion_dim,
        disable_stance=args.disable_stance,
        residual_scale=args.residual_scale,
        disable_residual_projection=args.disable_residual_projection,
        projection_eps=args.projection_eps,
        logit_scale_init=args.logit_scale_init,
        logit_scale_max=args.logit_scale_max,
        doc_encoder_type=bundle.doc_encoder_type,
        doc_embedding_dim=(int(bundle.doc_embeddings.size(1)) if bundle.doc_embeddings is not None else 0),
        sbert_project_dim=args.sbert_project_dim,
        time_bow_project_dim=args.time_bow_project_dim,
        time_lstm_dim=args.time_lstm_dim,
        time_bow_seq=bundle.corpora_seq,
        final_contrast_temperature=args.final_contrast_temperature,
        final_etc_weight_neg=args.final_etc_weight_neg,
        final_etc_weight_pos=args.final_etc_weight_pos,
        final_uwe_weight=args.final_uwe_weight,
        final_uwe_topk=args.final_uwe_topk,
    ).to(device)
    model.set_num_docs_for_global_kl(len(bundle.dataset))
    load_shape_compatible(model, args.load_checkpoint)
    print(
        "[Ablation] "
            f"stance_prior={args.stance_prior_type} evidence={args.stance_evidence_mode} "
            f"word_feature={args.stance_word_feature_type} fusion={args.stance_fusion_mode} "
            f"w_label={float(args.stance_jump_label_weight):.6g} "
        f"residual_scale={float(args.residual_scale):.6g} "
        f"disable_projection={bool(args.disable_residual_projection)} "
        f"label_control={args.cognition_label_control} "
        f"lowrank={int(args.stance_lowrank_dim)}"
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = build_grad_scaler(args.amp)
    autocast_ctx = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
    tokenized_texts = build_tokenized_texts(bundle.df) if args.compute_coherence else None
    history = []
    best_score = float("inf")

    for ep in range(1, int(args.epochs) + 1):
        obs_stats = build_cognitive_observation_stats(model, joint.train_loader, device, args.obs_count_tau, args.label_driver_smoothing, args.stance_evidence_mode)
        final_reg_weight = final_regularizer_runtime_weight(args, ep)
        model.train()
        totals: Dict[str, float] = {k: 0.0 for k in [
            "loss", "nll", "doc_kl", "alpha_kl", "stance_kl", "final_contrast", "final_etc", "final_uwe", "final_reg_weight",
            "theta_ent", "theta_max", "eff_theta",
            "stance_step", "stance_jump_max", "label_driver", "app_driver", "stance_jump_prior", "stance_jump_posterior", "doc_cog_strength",
            "doc_cog_strength_max", "residual_norm", "raw_residual_norm", "projection_orth_error", "logit_scale"
        ]}
        seen = 0
        skipped = 0
        for batch in joint.train_loader:
            batch = batch.to(device, non_blocking=args.pin_memory)
            opt.zero_grad(set_to_none=True)
            ctx = autocast_ctx(device_type="cuda", enabled=args.amp) if args.amp and device.type == "cuda" else nullcontext()
            with ctx:
                out = model(
                    batch,
                    obs_residual=obs_stats.obs_residual,
                    obs_weight=obs_stats.obs_weight,
                    obs_count=obs_stats.obs_count,
                    label_dist=obs_stats.label_dist,
                    label_driver=obs_stats.label_driver,
                    app_driver=obs_stats.app_driver,
                    final_regularizer_weight=final_reg_weight,
                )
                loss = compute_loss(args, out)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            scaler.step(opt)
            scaler.update()
            bs = int(batch.bow.size(0))
            seen += bs
            totals["loss"] += float(loss.detach()) * bs
            totals["nll"] += float(out["nll"].detach()) * bs
            totals["doc_kl"] += float(out["doc_kl"].detach()) * bs
            totals["alpha_kl"] += float(out["alpha_kl"].detach()) * bs
            totals["stance_kl"] += float(out["stance_kl"].detach()) * bs
            totals["final_contrast"] += float(out["final_contrast_loss"].detach()) * bs
            totals["final_etc"] += float(out["final_etc_loss"].detach()) * bs
            totals["final_uwe"] += float(out["final_uwe_loss"].detach()) * bs
            totals["final_reg_weight"] += float(final_reg_weight) * bs
            totals["theta_ent"] += float(out["theta_entropy"].detach()) * bs
            totals["theta_max"] += float(out["theta_max_mean"].detach()) * bs
            totals["eff_theta"] += float(out["effective_theta_topics_mean"].detach()) * bs
            totals["stance_step"] += float(out["stance_step_norm"].detach()) * bs
            totals["stance_jump_max"] += float(out["stance_jump_max"].detach()) * bs
            totals["label_driver"] += float(out["label_driver_mean"].detach()) * bs
            totals["app_driver"] += float(out["app_driver_mean"].detach()) * bs
            totals["stance_jump_prior"] += float(out["stance_jump_prior_mean"].detach()) * bs
            totals["stance_jump_posterior"] += float(out["stance_jump_posterior_mean"].detach()) * bs
            totals["doc_cog_strength"] += float(out["doc_cognition_strength_mean"].detach()) * bs
            totals["doc_cog_strength_max"] += float(out["doc_cognition_strength_max"].detach()) * bs
            totals["residual_norm"] += float(out["residual_norm"].detach()) * bs
            totals["raw_residual_norm"] += float(out["raw_residual_norm"].detach()) * bs
            totals["projection_orth_error"] += float(out["projection_orth_error"].detach()) * bs
            totals["logit_scale"] += float(out["logit_scale_mean"].detach()) * bs

        rec = {k: v / max(1, seen) for k, v in totals.items()}
        rec["epoch"] = ep
        rec["skipped_nonfinite"] = skipped
        history.append(rec)
        if ep == 1 or ep % int(args.log_every) == 0 or ep == int(args.epochs):
            print(format_epoch_log(args, rec))

        if ep % int(args.save_every) == 0 or ep == int(args.epochs):
            model.eval()
            with torch.no_grad():
                exported = export_global_topic_betas(model, joint.train_loader, device, obs_stats)
                alpha = exported.alpha
                beta = exported.beta_final
                beta_event = exported.beta_event
                metrics = quick_topic_metrics(beta.cpu(), bundle.vocab, top_n=args.topn, tokenized_texts=tokenized_texts)
                final_record = {**rec, **metrics}
                save_topics_by_time(beta.cpu(), bundle.vocab, os.path.join(args.out_dir, f"topics_epoch_{ep:04d}.txt"), top_n=args.topn)
                save_topics_by_time(beta_event.cpu(), bundle.vocab, os.path.join(args.out_dir, f"event_topics_epoch_{ep:04d}.txt"), top_n=args.topn)
                payload = {
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "vocab": bundle.vocab,
                    "label_names": bundle.label_meta.get("label_names", []),
                    "vocab_size": len(bundle.vocab),
                    "num_time_steps": bundle.num_time_steps,
                    "used_label_dim": bundle.used_label_dim,
                    "alpha": alpha.cpu(),
                    "beta": beta.cpu(),
                    "beta_final": beta.cpu(),
                    "beta_event": beta_event.cpu(),
                    "beta_semantics": "final_global_topic: alpha plus theta-weighted stance-channel residuals",
                    "beta_event_semantics": "event_backbone: alpha only",
                    "model_ablation": {
                        "disable_stance": bool(args.disable_stance),
                        "stance_prior_type": str(args.stance_prior_type),
                        "stance_evidence_mode": str(args.stance_evidence_mode),
                        "stance_word_feature_type": str(args.stance_word_feature_type),
                        "stance_fusion_mode": str(args.stance_fusion_mode),
                        "stance_fusion_dim": int(args.stance_fusion_dim),
                        "stance_jump_label_weight": float(args.stance_jump_label_weight),
                        "w_label": float(args.stance_jump_label_weight),
                        "disable_label_drift_driver": bool(float(args.stance_jump_label_weight) <= 0.0),
                        "disable_residual_projection": bool(args.disable_residual_projection),
                        "residual_scale": float(args.residual_scale),
                        "cognition_label_control": str(args.cognition_label_control),
                        "cognition_label_control_seed": args.cognition_label_control_seed,
                        "stance_lowrank_dim": int(args.stance_lowrank_dim),
                    },
                    "final_topic": exported.final_topic.cpu(),
                    "final_residual": exported.final_residual.cpu(),
                    "stance": exported.stance.cpu(),
                    "stance_jump_prior": exported.stance_jump_prior.cpu(),
                    "stance_jump_posterior": exported.stance_jump_posterior.cpu(),
                    "cog_channel": model.normalized_cog_channels.detach().cpu(),
                    "cog_channel_raw": model.cog_channel_raw.detach().cpu(),
                    "stance_label_space": "pred_id_labels_0_to_C_minus_1",
                    "hard_label_ids": bundle.hard_label_ids.cpu(),
                    "time_cognition_prob_seq": bundle.time_cognition_prob_seq.cpu(),
                    "stance_obs_residual": obs_stats.obs_residual.detach().cpu(),
                    "stance_obs_weight": obs_stats.obs_weight.detach().cpu(),
                    "stance_obs_count": obs_stats.obs_count.detach().cpu(),
                    "stance_evidence_residual": obs_stats.obs_residual.detach().cpu(),
                    "stance_evidence_weight": obs_stats.obs_weight.detach().cpu(),
                    "stance_evidence_count": obs_stats.obs_count.detach().cpu(),
                    "label_dist": obs_stats.label_dist.detach().cpu(),
                    "label_driver": obs_stats.label_driver.detach().cpu(),
                    "app_driver": obs_stats.app_driver.detach().cpu(),
                    "doc_encoder_type": bundle.doc_encoder_type,
                    "sbert_meta": getattr(bundle, "sbert_meta", None),
                    "final_record": final_record,
                }
                torch.save(payload, os.path.join(args.out_dir, "last_joint.pt"))
                save_json(final_record, os.path.join(args.out_dir, "final_record.json"))
                if float(final_record.get("nll", rec["nll"])) <= best_score:
                    best_score = float(final_record.get("nll", rec["nll"]))
                    torch.save(payload, os.path.join(args.out_dir, "best_joint.pt"))
                    save_json(final_record, os.path.join(args.out_dir, "best_record.json"))
                save_json(history, os.path.join(args.out_dir, "training_history.json"))
    print(f"[Saved] {args.out_dir}/last_joint.pt and {args.out_dir}/best_joint.pt")


if __name__ == "__main__":
    main()
