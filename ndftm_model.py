#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Event-Cognition Disentangled Jump Dynamic Embedded Topic Model.

This implementation keeps only the modules required by the final methodology:

  alpha_{t,k}: smooth event semantic backbone, with a first-order Gaussian prior.
  h_t^hist:    deterministic causal history context from previous time-slice BoW.
  s_{t,k}:      non-smooth group stance state, with appearance/label driven Student-t prior.
  u_c:          cognition-label expression channel.
  B:           low-rank cognition-expression basis.
  P^perp:      structural projection that removes the current event backbone direction.

"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import StudentT


def safe_normalize_bow(bow: torch.Tensor) -> torch.Tensor:
    bow = bow.float()
    return bow / bow.sum(dim=-1, keepdim=True).clamp_min(1.0)


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor, training: bool) -> torch.Tensor:
    if training:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
    return mu


def gaussian_kl(q_mu: torch.Tensor, q_logvar: torch.Tensor, p_mu: torch.Tensor, p_logvar: torch.Tensor) -> torch.Tensor:
    q_logvar = q_logvar.clamp(-30.0, 20.0)
    p_logvar = p_logvar.clamp(-30.0, 20.0)
    q_var = q_logvar.exp()
    p_var = p_logvar.exp().clamp_min(1e-8)
    kl = 0.5 * (p_logvar - q_logvar + (q_var + (q_mu - p_mu).pow(2)) / p_var - 1.0)
    return torch.nan_to_num(kl, nan=0.0, posinf=1e6, neginf=0.0)


def normal_log_prob_diag(x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    logvar = logvar.clamp(-30.0, 20.0)
    return -0.5 * (math.log(2.0 * math.pi) + logvar + (x - mu).pow(2) / logvar.exp().clamp_min(1e-8))


def inv_softplus_scalar(value: float) -> float:
    value = max(float(value), 1e-8)
    return math.log(math.expm1(value))


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], output_dim: int, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = int(input_dim)
        for h in hidden_dims:
            h = int(h)
            layers.extend([nn.Linear(d, h), nn.GELU()])
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            d = h
        layers.append(nn.Linear(d, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EvolutionTrackingContrastive(nn.Module):
    def __init__(self, num_times: int, temperature: float, weight_neg: float, weight_pos: float):
        super().__init__()
        self.num_times = int(num_times)
        self.temperature = float(max(temperature, 1e-8))
        self.weight_neg = float(weight_neg)
        self.weight_pos = float(weight_pos)

    def compute_loss(
        self,
        anchor_feature: torch.Tensor,
        contrast_feature: torch.Tensor,
        self_contrast: bool = False,
        only_pos: bool = False,
        all_neg: bool = False,
    ) -> torch.Tensor:
        anchor_dot_contrast = torch.matmul(
            F.normalize(anchor_feature, dim=1, eps=1e-8),
            F.normalize(contrast_feature, dim=1, eps=1e-8).t(),
        ) / self.temperature
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        pos_mask = torch.eye(anchor_dot_contrast.shape[0], device=anchor_dot_contrast.device, dtype=anchor_dot_contrast.dtype)

        if not self_contrast:
            if all_neg:
                exp_logits = torch.exp(logits)
                sum_exp_logits = exp_logits.sum(1)
                log_prob = -torch.log(sum_exp_logits + 1e-12)
                return -log_prob.sum() / float(max(1, logits.shape[0] * logits.shape[1]))
            if only_pos:
                return -(logits * pos_mask).sum() / pos_mask.sum().clamp_min(1e-12)
            exp_logits = torch.exp(logits)
            sum_exp_logits = exp_logits.sum(1)
            log_prob = -torch.log(sum_exp_logits + 1e-12)
            return -log_prob.mean()

        exp_logits = torch.exp(logits) * (1.0 - pos_mask)
        sum_exp_logits = exp_logits.sum(1)
        log_prob = -torch.log(sum_exp_logits + 1e-12)
        return -log_prob.sum() / (1.0 - pos_mask).sum().clamp_min(1e-12)

    def forward(self, topic_embeddings: torch.Tensor, valid_time: Optional[torch.Tensor] = None) -> torch.Tensor:
        if valid_time is None:
            valid_time = torch.ones(topic_embeddings.size(0), device=topic_embeddings.device, dtype=torch.bool)
        else:
            valid_time = valid_time.to(device=topic_embeddings.device, dtype=torch.bool)
        zero = topic_embeddings.sum() * 0.0
        loss_neg = zero
        loss_pos = zero
        cnt_neg = 0
        cnt_pos = 0

        if self.weight_neg != 0.0:
            for t in range(int(topic_embeddings.size(0))):
                if bool(valid_time[t]):
                    loss_neg = loss_neg + self.compute_loss(topic_embeddings[t], topic_embeddings[t], self_contrast=True)
                    cnt_neg += 1
            if cnt_neg > 0:
                loss_neg = loss_neg * (self.weight_neg / float(cnt_neg))

        if self.weight_pos != 0.0:
            for t in range(1, int(topic_embeddings.size(0))):
                if bool(valid_time[t]) and bool(valid_time[t - 1]):
                    loss_pos = loss_pos + self.compute_loss(topic_embeddings[t], topic_embeddings[t - 1].detach(), only_pos=True)
                    cnt_pos += 1
            if cnt_pos > 0:
                loss_pos = loss_pos * (self.weight_pos / float(cnt_pos))

        return loss_neg + loss_pos


class UnassociatedWordExclusion(nn.Module):
    def __init__(self, etc_module: EvolutionTrackingContrastive, num_times: int, weight_uwe: float, neg_topk: int):
        super().__init__()
        self.ETC = etc_module
        self.num_times = int(num_times)
        self.weight_uwe = float(weight_uwe)
        self.neg_topk = int(max(1, neg_topk))

    def get_topk_indices(self, beta: torch.Tensor) -> torch.Tensor:
        k = min(self.neg_topk, int(beta.size(-1)))
        return torch.topk(beta, k=k, dim=-1).indices.flatten(start_dim=1)

    def forward(
        self,
        time_wordcount: torch.Tensor,
        beta_topic_word: torch.Tensor,
        topic_embeddings: torch.Tensor,
        word_embeddings: torch.Tensor,
        valid_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.weight_uwe == 0.0:
            return topic_embeddings.sum() * 0.0
        if valid_time is None:
            valid_time = torch.ones(topic_embeddings.size(0), device=topic_embeddings.device, dtype=torch.bool)
        else:
            valid_time = valid_time.to(device=topic_embeddings.device, dtype=torch.bool)

        topk_indices = self.get_topk_indices(beta_topic_word)
        loss_uwe = topic_embeddings.sum() * 0.0
        cnt_valid = 0
        for t in range(int(topic_embeddings.size(0))):
            if not bool(valid_time[t]):
                continue
            neg_idx = torch.where(time_wordcount[t] <= 0)[0]
            if int(neg_idx.numel()) == 0:
                continue
            candidate = topk_indices[t]
            keep = (candidate.view(-1, 1) == neg_idx.view(1, -1)).any(dim=1)
            neg_idx = candidate[keep].unique()
            if int(neg_idx.numel()) == 0:
                continue
            time_neg_we = word_embeddings.index_select(0, neg_idx)
            loss_uwe = loss_uwe + self.ETC.compute_loss(topic_embeddings[t], time_neg_we, all_neg=True)
            cnt_valid += 1
        if cnt_valid > 0:
            loss_uwe = loss_uwe * (self.weight_uwe / float(cnt_valid))
        return loss_uwe


class NDFTMFinal(nn.Module):
    """Final minimal model with the previous class name kept for script compatibility."""

    def __init__(
        self,
        vocab_dim: int,
        num_topics: int,
        num_times: int,
        topic_embedding_dim: int,
        topic_word_init: torch.Tensor,
        train_word_embeddings: bool = False,
        hidden_dims: Sequence[int] = (250, 250),
        dropout: float = 0.1,
        delta: float = 0.005,
        cognition_dim: int = 0,
        no_distortion_label_id: int = 0,
        theta_prior_std: float = 1.0,
        alpha_init_std: float = 1.0,
        alpha_transition_std: float = 0.05,
        stance_lowrank_dim: int = 16,
        stance_init_std: float = 0.10,
        stance_base_scale: float = 0.05,
        stance_min_scale: float = 1e-3,
        stance_app_weight: float = 1.0,
        stance_label_weight: float = 2.0,
        stance_student_df: float = 3.0,
        stance_spike_std: float = 0.03,
        stance_slab_scale: float = 0.50,
        stance_jump_logit_bias: float = -3.0,
        stance_jump_label_weight: float = 2.0,
        stance_jump_lex_weight: float = 1.0,
        stance_prior_type: str = "spike_slab",
        stance_smooth_transition_std: float = 0.05,
        stance_evidence_mode: str = "full",
        stance_word_feature_type: str = "embedding_residual",
        stance_fusion_mode: str = "concat",
        stance_fusion_dim: int = 256,
        disable_stance: bool = False,
        residual_scale: float = 1.0,
        disable_residual_projection: bool = False,
        projection_eps: float = 1e-4,
        logit_scale_init: float = 1.0,
        logit_scale_max: float = 10.0,
        doc_encoder_type: str = "bow",
        doc_embedding_dim: int = 0,
        sbert_project_dim: int = 256,
        time_bow_project_dim: int = 128,
        time_lstm_dim: int = 128,
        time_bow_seq: Optional[torch.Tensor] = None,
        final_contrast_temperature: float = 0.1,
        final_etc_weight_neg: float = 0.0,
        final_etc_weight_pos: float = 0.0,
        final_uwe_weight: float = 0.0,
        final_uwe_topk: int = 15,
        **unused,
    ):
        super().__init__()
        self.vocab_dim = int(vocab_dim)
        self.num_topics = int(num_topics)
        self.num_times = int(num_times)
        self.embedding_dim = int(topic_embedding_dim)
        self.cognition_dim = int(cognition_dim)
        self.no_distortion_label_id = int(no_distortion_label_id)
        self.theta_prior_logvar = math.log(max(float(theta_prior_std) ** 2, 1e-8))
        self.alpha_init_logvar = math.log(max(float(alpha_init_std) ** 2, 1e-8))
        self.alpha_transition_logvar = math.log(max(float(alpha_transition_std) ** 2, 1e-8))
        self.stance_lowrank_dim = int(max(1, stance_lowrank_dim))
        self.stance_init_std = float(max(stance_init_std, 1e-8))
        self.stance_spike_std = float(max(stance_spike_std, 1e-8))
        self.stance_slab_scale = float(max(stance_slab_scale, self.stance_spike_std * 1.01))
        self.stance_student_df = float(max(stance_student_df, 1.1))
        self.stance_prior_type = str(stance_prior_type or "spike_slab").lower().strip()
        if self.stance_prior_type not in {"spike_slab", "gaussian"}:
            raise ValueError("stance_prior_type must be 'spike_slab' or 'gaussian'.")
        self.stance_smooth_transition_std = float(max(stance_smooth_transition_std, 1e-8))
        self.stance_evidence_mode = str(stance_evidence_mode or "full").lower().strip()
        if self.stance_evidence_mode not in {"full", "label_only"}:
            raise ValueError("stance_evidence_mode must be 'full' or 'label_only'.")
        word_feature_aliases = {
            "embedding": "embedding_residual",
            "embed": "embedding_residual",
            "embed_residual": "embedding_residual",
            "vector_residual": "embedding_residual",
            "word_distribution": "distribution",
            "word_dist": "distribution",
            "dist": "distribution",
            "direct_distribution": "distribution",
            "distribution_delta": "distribution_residual",
            "word_distribution_residual": "distribution_residual",
            "dist_residual": "distribution_residual",
        }
        self.stance_word_feature_type = str(stance_word_feature_type or "embedding_residual").lower().strip()
        self.stance_word_feature_type = word_feature_aliases.get(self.stance_word_feature_type, self.stance_word_feature_type)
        if self.stance_word_feature_type not in {"embedding_residual", "distribution_residual", "distribution"}:
            raise ValueError("stance_word_feature_type must be embedding_residual, distribution_residual, or distribution.")
        fusion_aliases = {
            "direct_concat": "concat",
            "cat": "concat",
            "add": "project_add",
            "sum": "project_add",
            "project_sum": "project_add",
            "gate": "gated",
            "label_gated": "gated",
            "label_film": "film",
            "word": "word_only",
            "label_only": "cognition_only",
            "cog_only": "cognition_only",
        }
        self.stance_fusion_mode = str(stance_fusion_mode or "concat").lower().strip()
        self.stance_fusion_mode = fusion_aliases.get(self.stance_fusion_mode, self.stance_fusion_mode)
        if self.stance_fusion_mode not in {"concat", "project_add", "gated", "film", "word_only", "cognition_only"}:
            raise ValueError("stance_fusion_mode must be concat, project_add, gated, film, word_only, or cognition_only.")
        self.stance_fusion_dim = int(max(1, stance_fusion_dim))
        self.stance_word_feature_dim = self.embedding_dim if self.stance_word_feature_type == "embedding_residual" else self.vocab_dim
        self.stance_aux_dim = 3
        self.disable_stance = bool(disable_stance)
        self.residual_scale = float(residual_scale)
        self.runtime_residual_scale = 1.0
        self.disable_residual_projection = bool(disable_residual_projection)
        self.projection_eps = float(max(projection_eps, 1e-8))
        self.logit_scale_max = float(max(logit_scale_max, 1e-6))
        self.num_docs_for_global_kl = 1
        self.final_etc_weight_neg = float(final_etc_weight_neg)
        self.final_etc_weight_pos = float(final_etc_weight_pos)
        self.final_uwe_weight = float(final_uwe_weight)

        init = topic_word_init.float()
        if tuple(init.shape) != (self.vocab_dim, self.embedding_dim):
            raise ValueError(f"topic_word_init must be [V,E]={self.vocab_dim,self.embedding_dim}, got {tuple(init.shape)}")
        self.rho = nn.Parameter(init.clone(), requires_grad=bool(train_word_embeddings))

        rho_seed = F.normalize(init.clone(), dim=-1, eps=1e-8)
        if self.vocab_dim >= self.num_topics:
            seed_ids = torch.randperm(self.vocab_dim)[: self.num_topics]
        else:
            seed_ids = torch.randint(0, self.vocab_dim, (self.num_topics,))
        alpha_base = rho_seed[seed_ids]
        alpha_steps = torch.randn(self.num_times, self.num_topics, self.embedding_dim) * max(float(delta), 1e-4)
        alpha_init = alpha_base.unsqueeze(0) + torch.cumsum(alpha_steps, dim=0)
        self.mu_q_alpha = nn.Parameter(alpha_init)
        self.logvar_q_alpha = nn.Parameter(torch.full((self.num_times, self.num_topics, self.embedding_dim), math.log(max(float(delta) ** 2, 1e-8))))

        if self.cognition_dim <= 1:
            raise ValueError("cognition_dim must be at least 2 with label 0 as the normal class.")
        self.stance_word_projector = None
        self.stance_cognition_projector = None
        self.stance_fusion_gate = None
        self.stance_fusion_film = None
        if self.stance_fusion_mode == "concat":
            stance_evidence_dim = self.stance_word_feature_dim + self.cognition_dim + self.stance_aux_dim
        elif self.stance_fusion_mode == "word_only":
            stance_evidence_dim = self.stance_word_feature_dim + self.stance_aux_dim
        elif self.stance_fusion_mode == "cognition_only":
            stance_evidence_dim = self.cognition_dim + self.stance_aux_dim
        else:
            self.stance_word_projector = nn.Sequential(
                nn.LayerNorm(self.stance_word_feature_dim),
                nn.Linear(self.stance_word_feature_dim, self.stance_fusion_dim),
                nn.GELU(),
            )
            self.stance_cognition_projector = nn.Sequential(
                nn.LayerNorm(self.cognition_dim),
                nn.Linear(self.cognition_dim, self.stance_fusion_dim),
                nn.GELU(),
            )
            if self.stance_fusion_mode == "gated":
                self.stance_fusion_gate = nn.Linear(self.cognition_dim, self.stance_fusion_dim)
            elif self.stance_fusion_mode == "film":
                self.stance_fusion_film = nn.Linear(self.cognition_dim, 2 * self.stance_fusion_dim)
            stance_evidence_dim = self.stance_fusion_dim + self.stance_aux_dim
        self.stance_encoder = MLP(stance_evidence_dim, hidden_dims, 2 * self.stance_lowrank_dim, dropout=dropout)
        self.cog_channel_raw = nn.Parameter(torch.randn(self.cognition_dim, self.stance_lowrank_dim) * 0.02)
        self.cognition_basis_raw = nn.Parameter(torch.randn(self.embedding_dim, self.stance_lowrank_dim) * 0.02)

        # Spike-and-slab stance jump prior:
        # pi_tk = sigmoid(a0 + a_label * D_label_tk + a_lex * D_lex_tk).
        # Old stance_base/scale arguments are accepted by the constructor for
        # checkpoint/script compatibility, but no longer define the transition.
        self.disable_label_drift_driver = float(stance_jump_label_weight) <= 0.0
        self.disable_lex_drift_driver = float(stance_jump_lex_weight) <= 0.0
        self.stance_jump_logit_bias = nn.Parameter(torch.tensor(float(stance_jump_logit_bias), dtype=torch.float32))
        self.stance_jump_label_weight_raw = nn.Parameter(torch.tensor(inv_softplus_scalar(stance_jump_label_weight), dtype=torch.float32))
        self.stance_jump_lex_weight_raw = nn.Parameter(torch.tensor(inv_softplus_scalar(stance_jump_lex_weight), dtype=torch.float32))

        self.doc_encoder_type = str(doc_encoder_type or "bow").lower().strip()
        if self.doc_encoder_type in {"sentence_bert", "sentence-bert", "contextual"}:
            self.doc_encoder_type = "sbert"
        if self.doc_encoder_type not in {"bow", "sbert"}:
            raise ValueError(f"Unsupported doc_encoder_type={self.doc_encoder_type!r}; use bow or sbert.")
        self.doc_embedding_dim = int(doc_embedding_dim)
        self.sbert_project_dim = int(max(1, sbert_project_dim))
        self.time_bow_project_dim = int(max(1, time_bow_project_dim))
        self.time_lstm_dim = int(max(1, time_lstm_dim))
        self.register_buffer("time_bow_seq", self._coerce_time_bow_sequence(time_bow_seq), persistent=True)
        self.time_bow_projector = nn.Sequential(
            nn.Linear(self.vocab_dim, self.time_bow_project_dim),
            nn.GELU(),
        )
        self.time_lstm = nn.LSTM(
            input_size=self.time_bow_project_dim,
            hidden_size=self.time_lstm_dim,
            batch_first=True,
        )
        if self.doc_encoder_type == "sbert":
            if self.doc_embedding_dim <= 0:
                raise ValueError("doc_encoder_type=sbert requires doc_embedding_dim > 0.")
            self.doc_context_projector = nn.Sequential(
                nn.LayerNorm(self.doc_embedding_dim),
                nn.Linear(self.doc_embedding_dim, self.sbert_project_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            doc_feature_dim = self.sbert_project_dim
        else:
            self.doc_context_projector = None
            doc_feature_dim = self.vocab_dim
        theta_input_dim = doc_feature_dim + self.time_lstm_dim
        self.theta_encoder = MLP(theta_input_dim, hidden_dims, 2 * self.num_topics, dropout=dropout)
        self.z_prior_net = MLP(self.time_lstm_dim, hidden_dims, 2 * self.num_topics, dropout=0.0)
        self.final_etc = EvolutionTrackingContrastive(
            self.num_times,
            temperature=float(final_contrast_temperature),
            weight_neg=float(final_etc_weight_neg),
            weight_pos=float(final_etc_weight_pos),
        )
        self.final_uwe = UnassociatedWordExclusion(
            self.final_etc,
            self.num_times,
            weight_uwe=float(final_uwe_weight),
            neg_topk=int(final_uwe_topk),
        )

        frac = max(1e-4, min(1.0 - 1e-4, float(logit_scale_init) / self.logit_scale_max))
        self.logit_scale_raw = nn.Parameter(torch.tensor(math.log(frac) - math.log(1.0 - frac), dtype=torch.float32))

        mask = torch.ones(self.cognition_dim, dtype=torch.float32)
        self.register_buffer("active_cognition_mask", mask, persistent=True)

    def _coerce_time_bow_sequence(self, time_bow_seq: Optional[torch.Tensor]) -> torch.Tensor:
        if time_bow_seq is None:
            return torch.zeros(self.num_times, self.vocab_dim, dtype=torch.float32)
        seq = time_bow_seq.detach().float()
        if seq.dim() == 3 and seq.size(0) == 1:
            seq = seq[0]
        if seq.dim() != 2 or seq.size(0) != self.num_times or seq.size(1) != self.vocab_dim:
            raise ValueError(f"time_bow_seq must be [T,V] or [1,T,V]={self.num_times,self.vocab_dim}, got {tuple(seq.shape)}")
        return safe_normalize_bow(seq).contiguous()

    def set_time_bow_sequence(self, time_bow_seq: torch.Tensor) -> None:
        seq = self._coerce_time_bow_sequence(time_bow_seq).to(device=self.time_bow_seq.device, dtype=self.time_bow_seq.dtype)
        self.time_bow_seq.copy_(seq)

    def set_num_docs_for_global_kl(self, n: int) -> None:
        self.num_docs_for_global_kl = max(1, int(n))

    def set_cognitive_stance_runtime_scale(self, value: float) -> None:
        self.runtime_residual_scale = float(value)

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.logit_scale_max * torch.sigmoid(self.logit_scale_raw)

    @property
    def normalized_cognition_basis(self) -> torch.Tensor:
        return F.normalize(self.cognition_basis_raw, dim=0, eps=1e-8)

    @property
    def normalized_cog_channels(self) -> torch.Tensor:
        return F.normalize(self.cog_channel_raw, dim=-1, eps=1e-8)

    def q_alpha(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = reparameterize(self.mu_q_alpha, self.logvar_q_alpha, self.training)
        p0_mu = torch.zeros_like(self.mu_q_alpha[:1])
        p0_logvar = torch.full_like(self.logvar_q_alpha[:1], self.alpha_init_logvar)
        kl0 = gaussian_kl(self.mu_q_alpha[:1], self.logvar_q_alpha[:1], p0_mu, p0_logvar).sum()
        if self.num_times > 1:
            p_mu = self.mu_q_alpha[:-1]
            p_logvar = torch.full_like(self.logvar_q_alpha[1:], self.alpha_transition_logvar)
            kl_dyn = gaussian_kl(self.mu_q_alpha[1:], self.logvar_q_alpha[1:], p_mu, p_logvar).sum()
        else:
            kl_dyn = kl0 * 0.0
        kl = (kl0 + kl_dyn) / float(self.num_docs_for_global_kl)
        return alpha, self.mu_q_alpha, self.logvar_q_alpha, kl

    def _coerce_label_driver(self, label_driver: Optional[torch.Tensor]) -> torch.Tensor:
        zeros = torch.zeros(self.num_times, self.num_topics, device=self.rho.device, dtype=self.rho.dtype)
        if label_driver is None:
            return zeros
        d = label_driver.to(device=self.rho.device, dtype=self.rho.dtype).float()
        if d.dim() == 3 and d.size(0) == 1:
            d = d[0]
        if d.dim() == 1 and d.size(0) == self.num_times:
            return d.view(self.num_times, 1).expand(self.num_times, self.num_topics).clamp_min(0.0)
        if d.dim() == 2 and d.size(0) == self.num_times and d.size(1) == self.num_topics:
            return d.clamp_min(0.0)
        return zeros

    def _coerce_app_driver(self, app_driver: Optional[torch.Tensor]) -> torch.Tensor:
        zeros = torch.zeros(self.num_times, self.num_topics, device=self.rho.device, dtype=self.rho.dtype)
        if app_driver is None:
            return zeros
        d = app_driver.to(device=self.rho.device, dtype=self.rho.dtype).float()
        if d.dim() == 3 and d.size(0) == 1:
            d = d[0]
        if d.dim() == 2 and d.size(0) == self.num_times and d.size(1) == self.num_topics:
            return d.clamp_min(0.0)
        return zeros

    def _coerce_obs_residual(self, obs_residual: Optional[torch.Tensor]) -> torch.Tensor:
        zeros = torch.zeros(self.num_times, self.num_topics, self.stance_word_feature_dim, device=self.rho.device, dtype=self.rho.dtype)
        if obs_residual is None:
            return zeros
        d = obs_residual.to(device=self.rho.device, dtype=self.rho.dtype).float()
        if d.dim() == 4 and d.size(0) == 1:
            d = d[0]
        if d.dim() == 3 and d.size(0) == self.num_times and d.size(1) == self.num_topics and d.size(2) == self.stance_word_feature_dim:
            return d
        return zeros

    def _coerce_label_dist(self, label_dist: Optional[torch.Tensor]) -> torch.Tensor:
        uniform = torch.full(
            (self.num_times, self.num_topics, self.cognition_dim),
            1.0 / float(max(1, self.cognition_dim)),
            device=self.rho.device,
            dtype=self.rho.dtype,
        )
        if label_dist is None:
            return uniform
        d = label_dist.to(device=self.rho.device, dtype=self.rho.dtype).float().clamp_min(0.0)
        if d.dim() == 4 and d.size(0) == 1:
            d = d[0]
        if d.dim() == 3 and d.size(0) == self.num_times and d.size(1) == self.num_topics and d.size(2) == self.cognition_dim:
            return d / d.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return uniform

    def _coerce_obs_count(self, obs_count: Optional[torch.Tensor]) -> torch.Tensor:
        zeros = torch.zeros(self.num_times, self.num_topics, device=self.rho.device, dtype=self.rho.dtype)
        if obs_count is None:
            return zeros
        d = obs_count.to(device=self.rho.device, dtype=self.rho.dtype).float()
        if d.dim() == 3 and d.size(0) == 1:
            d = d[0]
        if d.dim() == 2 and d.size(0) == self.num_times and d.size(1) == self.num_topics:
            return d.clamp_min(0.0)
        return zeros

    def _combine_stance_evidence(self, obs: torch.Tensor, labels: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        if self.stance_fusion_mode == "concat":
            return torch.cat([obs, labels, scalars], dim=-1)
        if self.stance_fusion_mode == "word_only":
            return torch.cat([obs, scalars], dim=-1)
        if self.stance_fusion_mode == "cognition_only":
            return torch.cat([labels, scalars], dim=-1)

        if self.stance_word_projector is None or self.stance_cognition_projector is None:
            raise RuntimeError(f"Missing fusion projectors for stance_fusion_mode={self.stance_fusion_mode}.")
        word_h = self.stance_word_projector(obs)
        cog_h = self.stance_cognition_projector(labels)
        if self.stance_fusion_mode == "project_add":
            fused = word_h + cog_h
        elif self.stance_fusion_mode == "gated":
            if self.stance_fusion_gate is None:
                raise RuntimeError("Missing stance_fusion_gate for gated fusion.")
            gate = torch.sigmoid(self.stance_fusion_gate(labels))
            fused = gate * word_h + (1.0 - gate) * cog_h
        elif self.stance_fusion_mode == "film":
            if self.stance_fusion_film is None:
                raise RuntimeError("Missing stance_fusion_film for FiLM fusion.")
            scale, shift = self.stance_fusion_film(labels).chunk(2, dim=-1)
            fused = word_h * (1.0 + torch.tanh(scale)) + shift
        else:
            raise RuntimeError(f"Unsupported stance_fusion_mode={self.stance_fusion_mode}.")
        return torch.cat([fused, scalars], dim=-1)

    def stance_evidence(
        self,
        obs_residual: Optional[torch.Tensor],
        label_dist: Optional[torch.Tensor],
        label_driver: Optional[torch.Tensor],
        app_driver: Optional[torch.Tensor],
        obs_count: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = self._coerce_obs_residual(obs_residual)
        labels = self._coerce_label_dist(label_dist)
        label = self._coerce_label_driver(label_driver)
        app = self._coerce_app_driver(app_driver)
        count = self._coerce_obs_count(obs_count)
        if self.stance_evidence_mode == "label_only":
            obs = torch.zeros_like(obs)
            app = torch.zeros_like(app)
        if self.stance_fusion_mode == "word_only":
            labels = torch.zeros_like(labels)
            label = torch.zeros_like(label)
        elif self.stance_fusion_mode == "cognition_only":
            obs = torch.zeros_like(obs)
            app = torch.zeros_like(app)
        log_count = torch.log1p(count).unsqueeze(-1)
        scalars = torch.cat([app.unsqueeze(-1), label.unsqueeze(-1), log_count], dim=-1)
        evidence = self._combine_stance_evidence(obs, labels, scalars)
        return evidence, label, app, labels, count

    def stance_jump_prior_probability(self, label_driver: Optional[torch.Tensor], app_driver: Optional[torch.Tensor]) -> torch.Tensor:
        label = self._coerce_label_driver(label_driver)
        app = self._coerce_app_driver(app_driver)
        bias = self.stance_jump_logit_bias.to(device=label.device, dtype=label.dtype)
        if self.disable_label_drift_driver:
            w_label = torch.zeros((), device=label.device, dtype=label.dtype)
        else:
            w_label = F.softplus(self.stance_jump_label_weight_raw).to(device=label.device, dtype=label.dtype)
        if self.disable_lex_drift_driver:
            w_lex = torch.zeros((), device=label.device, dtype=label.dtype)
        else:
            w_lex = F.softplus(self.stance_jump_lex_weight_raw).to(device=label.device, dtype=label.dtype)
        logits = bias + w_label * label + w_lex * app
        return torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)

    def stance_increment_mixture_log_prob(self, inc: torch.Tensor, jump_prior: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        spike = torch.distributions.Normal(
            loc=torch.zeros_like(inc),
            scale=torch.full_like(inc, self.stance_spike_std),
        ).log_prob(inc).sum(dim=-1)
        slab = StudentT(
            df=torch.tensor(self.stance_student_df, device=inc.device, dtype=inc.dtype),
            loc=torch.zeros_like(inc),
            scale=torch.full_like(inc, self.stance_slab_scale),
        ).log_prob(inc).sum(dim=-1)
        pi = jump_prior.to(device=inc.device, dtype=inc.dtype).clamp(1e-6, 1.0 - 1e-6)
        log_spike = torch.log1p(-pi) + spike
        log_slab = torch.log(pi) + slab
        log_mix = torch.logaddexp(log_spike, log_slab)
        jump_posterior = torch.exp(log_slab - log_mix).clamp(0.0, 1.0)
        return log_mix, jump_posterior

    def q_stance(
        self,
        obs_residual: Optional[torch.Tensor],
        label_dist: Optional[torch.Tensor],
        label_driver: Optional[torch.Tensor],
        app_driver: Optional[torch.Tensor],
        obs_count: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        evidence, label, app, _, _ = self.stance_evidence(obs_residual, label_dist, label_driver, app_driver, obs_count)
        stats = self.stance_encoder(evidence)
        mu, logvar = stats.chunk(2, dim=-1)
        stance = reparameterize(mu, logvar, self.training)
        jump_prior = self.stance_jump_prior_probability(label, app)
        jump_posterior = torch.zeros_like(jump_prior)
        log_q = normal_log_prob_diag(stance, mu, logvar).sum()
        p0 = torch.distributions.Normal(loc=torch.zeros_like(stance[0]), scale=torch.full_like(stance[0], self.stance_init_std))
        log_p = p0.log_prob(stance[0]).sum()
        if self.num_times > 1:
            inc = stance[1:] - stance[:-1]
            if self.stance_prior_type == "gaussian":
                smooth = torch.distributions.Normal(
                    loc=torch.zeros_like(inc),
                    scale=torch.full_like(inc, self.stance_smooth_transition_std),
                )
                log_p = log_p + smooth.log_prob(inc).sum()
                jump_prior = torch.zeros_like(jump_prior)
            else:
                log_mix, post = self.stance_increment_mixture_log_prob(inc, jump_prior[1:])
                log_p = log_p + log_mix.sum()
                jump_posterior = jump_posterior.clone()
                jump_posterior[1:] = post
        kl = (log_q - log_p) / float(self.num_docs_for_global_kl)
        jump_prior = jump_prior.clone()
        if self.num_times > 0:
            jump_prior[0] = 0.0
        return stance, mu, logvar, torch.nan_to_num(kl, nan=0.0, posinf=1e6, neginf=0.0), label, app, jump_prior, jump_posterior

    def document_cognition(self, hard_label: torch.Tensor, target_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = hard_label.long().view(-1)
        valid = (y >= 0) & (y < self.cognition_dim)
        if target_valid is not None:
            valid = valid & (target_valid.float().view(-1) > 0.5)
        normal = torch.full_like(y, int(max(0, min(self.no_distortion_label_id, self.cognition_dim - 1))))
        return torch.where(valid, y.clamp(0, self.cognition_dim - 1), normal)

    def _project_residual(self, alpha_t: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha_norm = alpha_t.norm(dim=-1)
        residual_norm = residual.norm(dim=-1)
        if self.disable_residual_projection:
            denom = alpha_norm.clamp_min(1e-8) * residual_norm.clamp_min(1e-8)
            align = (residual * alpha_t).sum(dim=-1).abs() / denom
            align = torch.where(residual_norm > 1e-8, align, torch.zeros_like(align))
            return residual, align.mean()
        denom = alpha_t.pow(2).sum(dim=-1, keepdim=True) + self.projection_eps
        coeff = (residual * alpha_t).sum(dim=-1, keepdim=True) / denom
        proj = coeff * alpha_t
        out = residual - proj
        orth = (out * alpha_t).sum(dim=-1).abs() / (alpha_norm.clamp_min(1e-8) * residual_norm.clamp_min(1e-8))
        orth = torch.where(residual_norm > 1e-8, orth, torch.zeros_like(orth))
        return out, orth.mean()

    def _aggregate_final_topics_by_time(self, final_topic: torch.Tensor, time_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = time_idx.long().clamp(0, self.num_times - 1)
        out = final_topic.new_zeros(self.num_times, self.num_topics, self.embedding_dim)
        counts = final_topic.new_zeros(self.num_times, 1, 1)
        out.index_add_(0, t, final_topic)
        ones = final_topic.new_ones(final_topic.size(0), 1, 1)
        counts.index_add_(0, t, ones)
        valid = counts.view(self.num_times) > 0
        out = out / counts.clamp_min(1.0)
        return out, valid

    def final_topic_regularizers(self, alpha: torch.Tensor, time_idx: Optional[torch.Tensor] = None, runtime_weight: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        runtime_weight = float(runtime_weight)
        if runtime_weight <= 0.0 or (self.final_etc_weight_neg == 0.0 and self.final_etc_weight_pos == 0.0 and self.final_uwe_weight == 0.0):
            zero = alpha.sum() * 0.0
            return zero, zero, zero, zero.detach()
        h_time = alpha
        valid = torch.ones(self.num_times, device=alpha.device, dtype=torch.bool)
        logits = self.logit_scale * torch.matmul(h_time, self.rho.t())
        beta_time = torch.softmax(logits, dim=-1)
        time_wordcount = self.time_bow_seq.to(device=h_time.device, dtype=h_time.dtype)
        etc_loss = self.final_etc(h_time, valid) * runtime_weight
        uwe_loss = self.final_uwe(time_wordcount, beta_time, h_time, self.rho, valid) * runtime_weight
        total = etc_loss + uwe_loss
        return total, etc_loss, uwe_loss, valid.float().sum()

    def beta_for_documents(self, alpha: torch.Tensor, stance: torch.Tensor, time_idx: torch.Tensor, hard_label: torch.Tensor, target_valid: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        t = time_idx.long().clamp(0, self.num_times - 1)
        alpha_t = alpha[t]
        stance_t = stance[t]
        channel_idx = self.document_cognition(hard_label, target_valid)
        if self.disable_stance or float(self.residual_scale) == 0.0 or float(self.runtime_residual_scale) == 0.0:
            raw_residual = torch.zeros_like(alpha_t)
            residual = torch.zeros_like(alpha_t)
            orth_err = alpha_t.sum() * 0.0
        else:
            u_y = self.normalized_cog_channels.index_select(0, channel_idx)
            interaction = stance_t * u_y[:, None, :]
            B = self.normalized_cognition_basis
            raw_residual = torch.einsum("er,bkr->bke", B, interaction)
            residual, orth_err = self._project_residual(alpha_t, raw_residual)
            residual = residual * float(self.residual_scale) * float(self.runtime_residual_scale)
        h = alpha_t + residual
        logits = self.logit_scale * torch.matmul(h, self.rho.t())
        beta = torch.softmax(logits, dim=-1)
        non_normal = (channel_idx != int(max(0, min(self.no_distortion_label_id, self.cognition_dim - 1)))).float()
        if self.disable_stance:
            non_normal = torch.zeros_like(non_normal)
        diag = {
            "final_topic": h,
            "doc_cognition_strength_mean": non_normal.mean(),
            "doc_cognition_strength_max": non_normal.max(),
            "residual_norm": residual.norm(dim=-1).mean(),
            "raw_residual_norm": raw_residual.norm(dim=-1).mean(),
            "projection_orth_error": orth_err,
        }
        return beta, diag

    def encode_time_history(self) -> torch.Tensor:
        bow_seq = self.time_bow_seq.to(device=self.rho.device, dtype=self.rho.dtype)
        e = self.time_bow_projector(bow_seq)
        hist = e.new_zeros(self.num_times, self.time_lstm_dim)
        if self.num_times > 1:
            out, _ = self.time_lstm(e[:-1].unsqueeze(0))
            hist[1:] = out.squeeze(0)
        return hist

    def infer_theta(self, batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = batch.time_idx.long().clamp(0, self.num_times - 1)
        hist_t = self.encode_time_history()[t]
        if self.doc_encoder_type == "sbert":
            if batch.doc_embedding is None:
                raise ValueError("doc_encoder_type=sbert but batch.doc_embedding is None.")
            x = self.doc_context_projector(batch.doc_embedding.float())
        else:
            x = safe_normalize_bow(batch.bow)
        enc = torch.cat([x, hist_t], dim=-1)
        stats = self.theta_encoder(enc)
        mu, logvar = stats.chunk(2, dim=-1)
        z = reparameterize(mu, logvar, self.training)
        theta = torch.softmax(z, dim=-1)
        p_stats = self.z_prior_net(hist_t)
        p_mu, p_logvar = p_stats.chunk(2, dim=-1)
        p_logvar = p_logvar + self.theta_prior_logvar
        doc_kl = gaussian_kl(mu, logvar, p_mu, p_logvar).sum(dim=-1).mean()
        return theta, z, doc_kl

    def infer_theta_only(self, batch) -> torch.Tensor:
        theta, _, _ = self.infer_theta(batch)
        return theta

    def forward(
        self,
        batch,
        obs_residual: Optional[torch.Tensor] = None,
        obs_embed: Optional[torch.Tensor] = None,
        obs_weight: Optional[torch.Tensor] = None,
        obs_count: Optional[torch.Tensor] = None,
        label_dist: Optional[torch.Tensor] = None,
        label_driver: Optional[torch.Tensor] = None,
        app_driver: Optional[torch.Tensor] = None,
        lex_driver: Optional[torch.Tensor] = None,
        final_regularizer_weight: float = 1.0,
        **unused,
    ) -> Dict[str, torch.Tensor]:
        alpha, _, _, alpha_kl = self.q_alpha()
        if obs_residual is None:
            obs_residual = obs_embed
        if app_driver is None:
            app_driver = lex_driver
        if obs_count is None:
            obs_count = obs_weight
        if self.disable_stance:
            stance = alpha.new_zeros(self.num_times, self.num_topics, self.stance_lowrank_dim)
            stance_kl = alpha.sum() * 0.0
            label = alpha.new_zeros(self.num_times, self.num_topics)
            app = alpha.new_zeros(self.num_times, self.num_topics)
            jump_prior = alpha.new_zeros(self.num_times, self.num_topics)
            jump_posterior = alpha.new_zeros(self.num_times, self.num_topics)
        else:
            stance, _, _, stance_kl, label, app, jump_prior, jump_posterior = self.q_stance(obs_residual, label_dist, label_driver, app_driver, obs_count)
        theta, _, doc_kl = self.infer_theta(batch)
        hard_label = batch.hard_label if getattr(batch, "hard_label", None) is not None else batch.doc_target.argmax(dim=-1)
        beta_doc, beta_diag = self.beta_for_documents(alpha, stance, batch.time_idx, hard_label, batch.target_valid)
        final_topic = beta_diag.pop("final_topic")
        final_contrast_loss, final_etc_loss, final_uwe_loss, final_contrast_time_count = self.final_topic_regularizers(alpha, batch.time_idx, runtime_weight=final_regularizer_weight)

        p_w = (theta.unsqueeze(-1) * beta_doc).sum(dim=1).clamp_min(1e-12)
        target = batch.recon_bow if batch.recon_bow is not None else batch.bow
        target = target.float()
        nll_per_doc = -(target * p_w.log()).sum(dim=-1) / target.sum(dim=-1).clamp_min(1.0)
        nll = nll_per_doc.mean()

        theta_entropy = -(theta * theta.clamp_min(1e-12).log()).sum(dim=-1).mean()
        theta_max = theta.max(dim=-1).values.mean()
        eff_theta = torch.exp(theta_entropy)
        if self.num_times > 1:
            stance_step = (stance[1:] - stance[:-1]).norm(dim=-1).mean()
            stance_jump = stance_step
            stance_jump_max = (stance[1:] - stance[:-1]).norm(dim=-1).max()
        else:
            stance_step = stance.norm() * 0.0
            stance_jump = stance_step
            stance_jump_max = stance_step

        zero = nll * 0.0
        return {
            "nll": nll,
            "doc_kl": doc_kl,
            "alpha_kl": alpha_kl,
            "stance_kl": stance_kl,
            "final_contrast_loss": final_contrast_loss,
            "final_etc_loss": final_etc_loss,
            "final_uwe_loss": final_uwe_loss,
            "time_kl": alpha_kl,
            "kl_alpha_per_doc": alpha_kl.detach(),
            "kl_stance_per_doc": stance_kl.detach(),
            "theta_entropy": theta_entropy.detach(),
            "theta_max_mean": theta_max.detach(),
            "effective_theta_topics_mean": eff_theta.detach(),
            "stance_step_norm": stance_step.detach(),
            "stance_jump_mean": stance_jump.detach(),
            "stance_jump_max": stance_jump_max.detach(),
            "label_driver_mean": label.mean().detach(),
            "app_driver_mean": app.mean().detach(),
            "stance_jump_prior_mean": jump_prior.mean().detach(),
            "stance_jump_posterior_mean": jump_posterior.mean().detach(),
            "stance_scale_mean": jump_prior.mean().detach(),
            "final_contrast_time_count": final_contrast_time_count.detach(),
            "logit_scale_mean": self.logit_scale.detach(),
            "topic_div_penalty": zero,
            **{k: v.detach() if torch.is_tensor(v) else v for k, v in beta_diag.items()},
        }

    @torch.no_grad()
    def export_alpha_beta(self, **unused) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = self.mu_q_alpha.detach()
        logits = self.logit_scale.detach() * torch.matmul(alpha, self.rho.detach().t())
        beta = torch.softmax(logits, dim=-1)
        return alpha, beta

    @torch.no_grad()
    def export_cognitive_shift_scores(self, label_id: int) -> torch.Tensor:
        """Return rho^T P^perp B(u_c * s_{t,k}) scores with shape [T,K,V]."""
        c = int(label_id)
        if not (0 <= c < self.cognition_dim):
            raise ValueError(f"label_id must be in cognition labels [0,{self.cognition_dim - 1}], got {label_id}")
        alpha = self.mu_q_alpha.detach()
        stance, _, _, _, _, _, _, _ = self.q_stance(None, None, None, None, None)
        channel = self.normalized_cog_channels.detach()[c]
        B = self.normalized_cognition_basis.detach()
        raw = torch.einsum("er,tkr->tke", B, stance * channel.view(1, 1, -1))
        projected, _ = self._project_residual(alpha, raw)
        return torch.matmul(projected, self.rho.detach().t())
