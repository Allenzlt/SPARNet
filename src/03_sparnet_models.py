# -*- coding: utf-8 -*-
"""
03_sparnet_models.py
Filtration-causal, GPU-accelerated PyTorch implementations for SPAR-Net (IEEE TKDE):
  1. SPARNet:
       - M1: Plug-in temporal reference backbone (TCN default; LSTM, GraphWaveNet, MASTER in plug-in mode)
             with concatenated market-context head [h_{i,t} || c_t] -> y^0_{i,t}, paired with precomputed
             single-intercept CSBO semi-beta orthogonal streams (u^+, u^-)
       - M2: Polarity-Decoupled Dual-Channel Graph Encoder (DPGE, Eqs. 20-23) with zero-bias multi-scale
             1D conv banks (psi_p(0) == 0), D_+ = 5 vs D_- = 15 lag depths, fast 2-layer GELU message MLPs,
             and 5D short-sale friction conditioning f_fric
       - M3: Panic-Isolated Asymmetric Variance-Ratio Gate (SPIG, Eqs. 26-30) with zero-floored utility
             v = max(d_hat, 0), unit-calibrated squared tail-beta drift penalty beta_tail * sigma_leak^2,
             exact zero-weight abstention, Gershgorin-adaptive 5-step PGD (Eqs. 28-29), and scale-preserving
             anchor K_ref + sum(g)
       - M4: Block-0 / Prior-Quarter anchored out-of-fold Student-t (nu = 5) utility supervision (Eqs. 31-32)
             plus polarity- & panic-selective training manifold denoising
  2. All 14 Neural Baselines (plus Ridge & LightGBM in runner = 16 baselines total)
  3. All Controlled Ablations, Reach-Matched Control (SPAR-Sym), and Backbone Plug-In Variants
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_rank_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    cnt = m.sum(dim=1, keepdim=True).clamp(min=2.0)
    p = (pred - (pred * m).sum(dim=1, keepdim=True) / cnt) * m
    y = (target - (target * m).sum(dim=1, keepdim=True) / cnt) * m
    num = (p * y).sum(dim=1)
    den = torch.sqrt((p * p).sum(dim=1).clamp(min=1e-8) * (y * y).sum(dim=1).clamp(min=1e-8))
    valid_days = (m.sum(dim=1) >= 10).float()
    return ((1.0 - num / den) * valid_days).sum() / valid_days.sum().clamp(min=1.0)


def compute_tail_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    tau: float = 0.40,
    w_bot: float = 0.55,
) -> torch.Tensor:
    """
    Asymmetric Dual-Tail ListNet + Cross-Sectional IC Ranking Loss:
    Aligns training directly with top-decile selection and bottom-decile downside loser eviction
    (normalized by log N so magnitude is O(1) across markets of different universe sizes).
    """
    ic_loss = compute_rank_loss(pred, target, mask)
    m = mask.float()
    cnt = m.sum(dim=1, keepdim=True).clamp(min=2.0)
    y_mu = (target * m).sum(dim=1, keepdim=True) / cnt
    y_sd = torch.sqrt((((target - y_mu) ** 2) * m).sum(dim=1, keepdim=True) / cnt + 1e-6)
    y_z = ((target - y_mu) / y_sd).clamp(-3.5, 3.5)

    p_mu = (pred * m).sum(dim=1, keepdim=True) / cnt
    p_sd = torch.sqrt((((pred - p_mu) ** 2) * m).sum(dim=1, keepdim=True) / cnt + 1e-6)
    p_z = ((pred - p_mu) / p_sd).clamp(-4.0, 4.0)

    neg_inf = torch.tensor(-1e4, device=pred.device, dtype=pred.dtype)
    q_top = F.softmax(torch.where(mask, y_z / tau, neg_inf), dim=1)
    lp_top = F.log_softmax(torch.where(mask, p_z / tau, neg_inf), dim=1)
    l_top = -(q_top * lp_top * m).sum(dim=1)

    q_bot = F.softmax(torch.where(mask, -y_z / tau, neg_inf), dim=1)
    lp_bot = F.log_softmax(torch.where(mask, -p_z / tau, neg_inf), dim=1)
    l_bot = -(q_bot * lp_bot * m).sum(dim=1)

    valid_days = (m.sum(dim=1) >= 20).float()
    log_n = torch.log(m.sum(dim=1).clamp(min=20.0))
    tail_ce = ((((1.0 - w_bot) * l_top + w_bot * l_bot) / log_n) * valid_days).sum() / valid_days.sum().clamp(min=1.0)
    return ic_loss + 0.30 * tail_ce


class CausalDilatedTCN(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hid_dim, kernel_size=1)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for d in [1, 2, 4, 8]:
            self.layers.append(nn.Conv1d(hid_dim, hid_dim, kernel_size=3, dilation=d))
            self.norms.append(nn.GroupNorm(8, hid_dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.transpose(1, 2))
        for conv, norm in zip(self.layers, self.norms):
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0]
            out = self.drop(F.gelu(conv(F.pad(h, (pad, 0)))))
            h = norm(h + out)
        return h.transpose(1, 2)


class MultiHorizonHead(nn.Module):
    def __init__(self, in_dim: int, n_horizons: int = 3, hid_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, n_horizons),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class ZeroBiasMultiScaleConv1D(nn.Module):
    """
    Eq. (20): Zero-bias multi-scale causal 1D convolutional filter bank (k in {1, 3, 5})
    mapping trailing shock trajectory u^p_{j,t} in R^D to (psi in R^{d_p}, summaries in R^3).
    Strictly bias-free so psi_p(0) == 0 identically.
    """
    def __init__(self, out_dim: int = 16):
        super().__init__()
        c_mid = 8
        self.c1 = nn.Conv1d(1, c_mid, kernel_size=1, bias=False)
        self.c3 = nn.Conv1d(1, c_mid, kernel_size=3, bias=False)
        self.c5 = nn.Conv1d(1, c_mid, kernel_size=5, dilation=2, bias=False)
        self.proj = nn.Linear(c_mid * 3 + 3, out_dim, bias=False)

    def forward(self, u_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = u_seq.shape[:-1]
        D = u_seq.shape[-1]
        x = u_seq.reshape(-1, 1, D)
        f1 = self.c1(x)[:, :, -1]
        f3 = self.c3(F.pad(x, (2, 0)))[:, :, -1]
        f5 = self.c5(F.pad(x, (8, 0)))[:, :, -1]

        s_fast = x[:, 0, -min(2, D):].mean(dim=-1, keepdim=True)
        s_med = x[:, 0, -min(6, D):].mean(dim=-1, keepdim=True)
        s_full = x[:, 0, :].mean(dim=-1, keepdim=True)

        summaries = torch.cat([s_fast, s_med, s_full], dim=-1)
        cat = torch.cat([f1, f3, f5, summaries], dim=-1)
        return self.proj(cat).reshape(*orig_shape, -1), summaries.reshape(*orig_shape, 3)


# =========================================================================
# 1. SEQUENTIAL & GRAPH BASELINES (14 NEURAL BASELINES)
# =========================================================================

class LSTMBaseline(nn.Module):
    def __init__(self, d_x: int, d_u: int, d_m: int, hid: int = 64, n_h: int = 3, extra_capacity: bool = False):
        super().__init__()
        self.hid = hid
        self.lstm = nn.LSTM(d_x + d_u, hid, num_layers=2, batch_first=True, dropout=0.15)
        self.m_enc = nn.Linear(d_m, hid // 2)
        if extra_capacity:
            self.extra = nn.Sequential(
                nn.Linear(hid + hid // 2, hid * 2),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hid * 2, hid + hid // 2),
                nn.GELU(),
            )
        else:
            self.extra = nn.Identity()
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def encode_sequence(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, **kwargs):
        B, N, L, _ = X.shape
        inp = torch.cat([X, U], dim=-1).reshape(B * N, L, -1)
        out, _ = self.lstm(inp)
        h_seq = out.reshape(B, N, L, self.hid)
        h_t = h_seq[:, :, -1, :]
        c_n = F.gelu(self.m_enc(M)).unsqueeze(1).expand(-1, N, -1)
        z = self.extra(torch.cat([h_t, c_n], dim=-1))
        return h_seq, h_t, c_n, self.head(z), {}

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, **kwargs):
        _, _, _, yhat, aux = self.encode_sequence(X, U, M)
        return yhat, aux


class TCNBaseline(nn.Module):
    def __init__(self, d_x: int, d_u: int, d_m: int, hid: int = 64, n_h: int = 3, extra_capacity: bool = False):
        super().__init__()
        self.hid = hid
        self.tcn = CausalDilatedTCN(d_x + d_u, hid)
        self.m_enc = nn.Linear(d_m, hid // 2)
        if extra_capacity:
            self.extra = nn.Sequential(
                nn.Linear(hid + hid // 2, hid * 2),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hid * 2, hid + hid // 2),
                nn.GELU(),
            )
        else:
            self.extra = nn.Identity()
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def encode_sequence(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, **kwargs):
        B, N, L, _ = X.shape
        inp = torch.cat([X, U], dim=-1).reshape(B * N, L, -1)
        h_seq = self.tcn(inp).reshape(B, N, L, self.hid)
        h_t = h_seq[:, :, -1, :]
        c_n = F.gelu(self.m_enc(M)).unsqueeze(1).expand(-1, N, -1)
        z = self.extra(torch.cat([h_t, c_n], dim=-1))
        return h_seq, h_t, c_n, self.head(z), {}

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, **kwargs):
        _, _, _, yhat, aux = self.encode_sequence(X, U, M)
        return yhat, aux


class SparseGraphBase(nn.Module):
    def __init__(self, d_x: int, d_u: int, d_m: int, hid: int = 64, n_h: int = 3):
        super().__init__()
        self.tcn = CausalDilatedTCN(d_x + d_u, hid)
        self.m_enc = nn.Linear(d_m, hid // 2)
        self.hid = hid
        self.n_h = n_h

    def encode_nodes(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor):
        B, N, L, _ = X.shape
        inp = torch.cat([X, U], dim=-1).reshape(B * N, L, -1)
        h_seq = self.tcn(inp).reshape(B, N, L, self.hid)
        c = F.gelu(self.m_enc(M)).unsqueeze(1).expand(-1, N, -1)
        return h_seq, c


class GenericSTGNN(SparseGraphBase):
    def __init__(self, d_x: int, d_u: int, d_m: int, hid: int = 64, n_h: int = 3, variant: str = "gwnet"):
        super().__init__(d_x, d_u, d_m, hid, n_h)
        self.variant = variant
        self.e1 = nn.Linear(hid, 16)
        self.e2 = nn.Linear(hid, 16)
        self.w_self = nn.Linear(hid, hid)
        self.w_nbr = nn.Linear(hid, hid)
        if variant == "mtgnn":
            self.w_nbr2 = nn.Linear(hid, hid)
        elif variant == "sgcn":
            self.w_neg_edge = nn.Linear(hid, hid)
            self.w_comb = nn.Linear(hid * 3, hid)
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def encode_sequence(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, nbr_corr: torch.Tensor | None = None, **kwargs):
        h_seq, c = self.encode_nodes(X, U, M)
        h = h_seq[:, :, -1, :]
        h_nbr = h[:, nbr_idx, :]

        if self.variant == "sgcn":
            if nbr_corr is None:
                pos_m = nbr_mask.unsqueeze(0)
                neg_m = torch.zeros_like(pos_m)
            else:
                pos_m = ((nbr_corr >= 0.0).float() * nbr_mask).unsqueeze(0)
                neg_m = ((nbr_corr < 0.0).float() * nbr_mask).unsqueeze(0)
            wp = pos_m / (pos_m.sum(dim=-1, keepdim=True) + 1.0)
            wn = neg_m / (neg_m.sum(dim=-1, keepdim=True) + 1.0)
            agg_p = torch.einsum("bnk,bnkh->bnh", wp, self.w_nbr(h_nbr))
            agg_n = torch.einsum("bnk,bnkh->bnh", wn, self.w_neg_edge(h_nbr))
            h_out = F.gelu(self.w_comb(torch.cat([h, agg_p, agg_n], dim=-1)))
            return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), {}

        if self.variant == "mtgnn":
            s1 = torch.tanh(self.e1(h)).unsqueeze(2)
            s2 = torch.tanh(self.e2(h_nbr))
            logits = F.relu(torch.tanh((s1 * s2).sum(dim=-1) - 0.5 * (s2 * s1).sum(dim=-1)))
        else:
            s1 = self.e1(h).unsqueeze(2)
            s2 = self.e2(h_nbr)
            logits = F.relu((s1 * s2).sum(dim=-1) / 4.0)
        w = logits * nbr_mask.unsqueeze(0)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)
        agg = torch.einsum("bnk,bnkh->bnh", w, h_nbr)
        h_out = F.gelu(self.w_self(h) + self.w_nbr(agg))
        if self.variant == "mtgnn":
            agg2 = torch.einsum("bnk,bnkh->bnh", w, h_out[:, nbr_idx, :])
            h_out = F.gelu(h_out + self.w_nbr2(agg2))
        return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), {}

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, nbr_corr: torch.Tensor | None = None, **kwargs):
        _, _, _, yhat, aux = self.encode_sequence(X, U, M, nbr_idx, nbr_mask, nbr_corr=nbr_corr)
        return yhat, aux


class FinancialGraphBaseline(SparseGraphBase):
    def __init__(self, d_x: int, d_u: int, d_m: int, hid: int = 64, n_h: int = 3, variant: str = "rsr"):
        super().__init__(d_x, d_u, d_m, hid, n_h)
        self.variant = variant
        self.q_proj = nn.Linear(hid, hid)
        self.k_proj = nn.Linear(hid, hid)
        self.v_proj = nn.Linear(hid, hid)
        self.gate = nn.Linear(hid * 2 + hid // 2, 1)
        self.out_proj = nn.Linear(hid * 2, hid)
        if variant == "multigran":
            self.w_short = nn.Linear(hid, hid)
            self.w_mid = nn.Linear(hid, hid)
        elif variant == "factorgcl":
            self.hyper_k = 12
            self.factor_q = nn.Parameter(torch.randn(self.hyper_k, hid) * 0.05)
            self.factor_proj = nn.Linear(hid, hid)
        elif variant == "rdst":
            self.dual_gate = nn.Linear(hid * 2, hid)
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def encode_sequence(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, **kwargs):
        h_seq, c = self.encode_nodes(X, U, M)
        h = h_seq[:, :, -1, :]
        B, N, H = h.shape
        aux = {}

        if self.variant == "graphreg":
            if self.training:
                h_nbr = h[:, nbr_idx, :]
                diff = (h.unsqueeze(2) - h_nbr) ** 2
                reg = (diff.mean(dim=-1) * nbr_mask.unsqueeze(0)).sum() / (nbr_mask.sum() * B + 1e-6)
                aux["aux_loss"] = 0.05 * reg
            return h_seq, h, c, self.head(torch.cat([h, c], dim=-1)), aux

        if self.variant == "master":
            scale = math.sqrt(H)
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
            mg = torch.sigmoid(self.gate(torch.cat([h, h, c], dim=-1)))
            attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) / scale, dim=-1)
            agg = torch.bmm(attn, v) * mg
            h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
            return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), aux

        if self.variant == "factorgcl":
            f_attn = F.softmax(torch.einsum("kh,bnh->bkn", self.factor_q, h) / math.sqrt(H), dim=-1)
            factors = torch.einsum("bkn,bnh->bkh", f_attn, h)
            f_recon = torch.einsum("bkn,bkh->bnh", f_attn, self.factor_proj(factors))
            res = h - f_recon
            h_nbr = res[:, nbr_idx, :]
            scores = (self.q_proj(res).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(H)
            scores = scores.masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
            w = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)
            agg = torch.einsum("bnk,bnkh->bnh", w, self.v_proj(h_nbr))
            h_out = F.gelu(h + 0.4 * f_recon + 0.4 * agg)
            if self.training:
                aux["aux_loss"] = 0.02 * (res * f_recon).mean().abs()
            return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), aux

        h_nbr = h[:, nbr_idx, :]
        if self.variant == "rsr":
            scores = ((h.unsqueeze(2) * h_nbr).sum(dim=-1) / math.sqrt(H)).masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
            w = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)
            agg = torch.einsum("bnk,bnkh->bnh", w, h_nbr)
            h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
        elif self.variant == "hadgnn":
            scores = F.leaky_relu((self.q_proj(h).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(H), 0.2)
            scores = scores.masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
            w = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)
            agg = torch.einsum("bnk,bnkh->bnh", w, self.v_proj(h_nbr))
            h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
        elif self.variant == "rtgcn":
            deg = nbr_mask.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(0)
            cos_sim = F.cosine_similarity(h.unsqueeze(2), h_nbr, dim=-1).clamp(min=0.0)
            rel_w = (0.5 + 0.5 * cos_sim) * nbr_mask.unsqueeze(0)
            rel_w = rel_w / (rel_w.sum(dim=-1, keepdim=True) + 1e-6)
            agg_mean = torch.einsum("bnk,bnkh->bnh", nbr_mask.unsqueeze(0) / deg, self.v_proj(h_nbr))
            agg_rel = torch.einsum("bnk,bnkh->bnh", rel_w, self.k_proj(h_nbr))
            g_rt = torch.sigmoid(self.gate(torch.cat([h, agg_rel, c], dim=-1)))
            h_out = F.gelu(h + self.out_proj(torch.cat([h, g_rt * agg_rel + (1.0 - g_rt) * agg_mean], dim=-1)))
        elif self.variant == "multigran":
            h5 = h_seq[:, :, -5:, :].mean(dim=2)
            h15 = h_seq[:, :, -15:, :].mean(dim=2)
            scores = ((self.q_proj(h).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(H)).masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
            w = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)
            agg = 0.5 * torch.einsum("bnk,bnkh->bnh", w, h_nbr) + 0.3 * torch.einsum("bnk,bnkh->bnh", w, self.w_short(h5[:, nbr_idx, :])) + 0.2 * torch.einsum("bnk,bnkh->bnh", w, self.w_mid(h15[:, nbr_idx, :]))
            h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
        elif self.variant == "magicnet":
            h_lag = h_seq[:, :, -4, :][:, nbr_idx, :]
            causal_diff = h_nbr - h_lag
            g = torch.sigmoid(self.gate(torch.cat([h.unsqueeze(2).expand_as(h_nbr), causal_diff, c.unsqueeze(2).expand(-1, -1, h_nbr.shape[2], -1)], dim=-1))).squeeze(-1)
            w = g * nbr_mask.unsqueeze(0)
            w = w / (w.sum(dim=-1, keepdim=True) + 2.0)
            agg = torch.einsum("bnk,bnkh->bnh", w, self.v_proj(causal_diff))
            h_out = F.gelu(h + 0.5 * agg)
        elif self.variant == "rdst":
            w_stat = nbr_mask.unsqueeze(0) / (nbr_mask.sum(dim=-1, keepdim=True).unsqueeze(0) + 1e-6)
            agg_stat = torch.einsum("bnk,bnkh->bnh", w_stat, h_nbr)
            scores = ((self.q_proj(h).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(H)).masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
            w_dyn = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)
            agg_dyn = torch.einsum("bnk,bnkh->bnh", w_dyn, self.v_proj(h_nbr))
            alpha = torch.sigmoid(self.dual_gate(torch.cat([agg_stat, agg_dyn], dim=-1)))
            agg = alpha * agg_dyn + (1.0 - alpha) * agg_stat
            h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
        else:
            raise ValueError(f"Unknown FinancialGraphBaseline variant: {self.variant}")

        return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), aux

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, **kwargs):
        _, _, _, yhat, aux = self.encode_sequence(X, U, M, nbr_idx, nbr_mask)
        return yhat, aux


# =========================================================================
# 2. PROPOSED TWO-STAGE ANCHORED SPAR-NET (DPGE + PANIC-ISOLATED SPIG)
# =========================================================================

class PolaritySignedMultiGranGNN(SparseGraphBase):
    """
    Stage-1b Coherent Relational Branch for Dispersed Universes:
    Unifies signed-correlation edge contrast with polarity-decoupled multi-granularity horizons (D_+ vs D_-),
    friction conditioning, and tail-stress downside isolation.
    """
    def __init__(
        self,
        d_x: int,
        d_u: int,
        d_m: int,
        hid: int = 64,
        n_h: int = 3,
        D_pos: int = 5,
        D_neg: int = 15,
        beta_tail: float = 0.50,
        sign_symmetric: bool = False,
        use_friction: bool = True,
        forced_softmax: bool = False,
    ):
        super().__init__(d_x, d_u, d_m, hid, n_h)
        self.D_pos = D_pos
        self.D_neg = D_neg
        self.beta_tail = beta_tail
        self.sign_symmetric = sign_symmetric
        self.use_friction = use_friction
        self.forced_softmax = forced_softmax

        self.q_proj = nn.Linear(hid, hid)
        self.k_proj = nn.Linear(hid, hid)
        self.w_pos_now = nn.Linear(hid, hid, bias=False)
        self.w_short = nn.Linear(hid, hid, bias=False)
        self.w_long = self.w_short if sign_symmetric else nn.Linear(hid, hid, bias=False)
        self.w_neg_edge = nn.Linear(hid, hid, bias=False)
        if use_friction and not sign_symmetric:
            self.fric_mod = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, hid))
        self.skip_logit = nn.Parameter(torch.tensor(0.0))
        self.out_proj = nn.Linear(hid * 4, hid)
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def forward(
        self,
        X: torch.Tensor,
        U: torch.Tensor,
        M: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_corr: torch.Tensor,
        f_fric: torch.Tensor | None = None,
        C_tail: torch.Tensor | None = None,
        delta_beta: torch.Tensor | None = None,
        se_beta_neg: torch.Tensor | None = None,
    ):
        h_seq, c = self.encode_nodes(X, U, M)
        B, N, L, H = h_seq.shape
        h = h_seq[:, :, -1, :]
        h_nbr = h[:, nbr_idx, :]

        lag_p = min(L, self.D_pos)
        lag_n = min(L, self.D_neg)
        h_p = h_seq[:, :, -lag_p:, :].mean(dim=2)
        h_n = h_seq[:, :, -lag_n:, :].mean(dim=2)

        scores = ((self.q_proj(h).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(float(H))).masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
        att = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)

        if self.forced_softmax:
            agg_now = torch.einsum("bnk,bnkh->bnh", att, h_nbr)
            agg_p = 0.55 * agg_now + 0.45 * self.w_short(torch.einsum("bnk,bnkh->bnh", att, h_n[:, nbr_idx, :]))
            agg_ne = torch.zeros_like(agg_p)
        else:
            pos_m = ((nbr_corr >= 0.0).float() * nbr_mask).unsqueeze(0)
            neg_m = ((nbr_corr < 0.0).float() * nbr_mask).unsqueeze(0)
            deg_i = nbr_mask.sum(dim=-1, keepdim=True).clamp(min=1.0).unsqueeze(0)
            a_blend = (0.60 + 0.40 * (att * deg_i)) * pos_m
            wp_up = a_blend / (1.0 + a_blend.sum(dim=-1, keepdim=True))
            wn_edge = neg_m / (1.0 + neg_m.sum(dim=-1, keepdim=True))
            agg_now = torch.einsum("bnk,bnkh->bnh", wp_up, h_nbr)

            if self.sign_symmetric:
                agg_p = (
                    0.55 * self.w_pos_now(agg_now)
                    + 0.45 * self.w_short(torch.einsum("bnk,bnkh->bnh", wp_up, h_n[:, nbr_idx, :]))
                )
            else:
                if (self.beta_tail > 0.0) and (C_tail is not None) and (delta_beta is not None) and (se_beta_neg is not None):
                    c_bar = C_tail.mean(dim=-1)
                    panic_amp = F.relu(c_bar - 0.18).view(B, 1, 1)
                    leak_v = (0.04 + 0.85 * (se_beta_neg[:, nbr_idx] ** 2) + 0.85 * (delta_beta[:, nbr_idx] ** 2)).clamp(max=2.0) * (panic_amp ** 2)
                    a_dn = a_blend / (1.0 + 2.5 * self.beta_tail * leak_v)
                else:
                    a_dn = a_blend
                wp_dn = a_dn / (1.0 + a_dn.sum(dim=-1, keepdim=True))

                agg_up = (
                    0.55 * self.w_pos_now(agg_now)
                    + 0.45 * self.w_short(torch.einsum("bnk,bnkh->bnh", wp_up, h_p[:, nbr_idx, :]))
                )
                agg_dn = (
                    0.45 * self.w_pos_now(torch.einsum("bnk,bnkh->bnh", wp_dn, h_nbr))
                    + 0.55 * self.w_long(torch.einsum("bnk,bnkh->bnh", wp_dn, h_n[:, nbr_idx, :]))
                )
                if self.use_friction and (f_fric is not None):
                    agg_dn = agg_dn * (1.0 + 0.25 * torch.tanh(self.fric_mod(f_fric)))
                agg_p = 0.50 * (agg_up + agg_dn)

            agg_ne = self.w_neg_edge(torch.einsum("bnk,bnkh->bnh", wn_edge, h_nbr))

        g_skip = 2.0 * torch.sigmoid(self.skip_logit)
        h_out = F.gelu(g_skip * h + self.out_proj(torch.cat([h, agg_p, h - agg_now, agg_ne], dim=-1)))
        return self.head(torch.cat([h_out, c], dim=-1))


class PolarityMultiGranGNN(SparseGraphBase):
    """
    Polarity-Decoupled Multi-Granularity Attention Backbone for High-Correlation Cross-Sector Universes:
    Strictly generalizes MultiGranularity across asymmetric polarity horizons (D_+ vs D_-),
    target short-sale friction conditioning, and left-tail crash-beta attenuation.
    """
    def __init__(
        self,
        d_x: int,
        d_u: int,
        d_m: int,
        hid: int = 64,
        n_h: int = 3,
        D_pos: int = 5,
        D_neg: int = 15,
        beta_tail: float = 0.50,
        sign_symmetric: bool = False,
        use_friction: bool = True,
        forced_softmax: bool = False,
    ):
        super().__init__(d_x, d_u, d_m, hid, n_h)
        self.D_pos = D_pos
        self.D_neg = D_neg
        self.beta_tail = beta_tail
        self.sign_symmetric = sign_symmetric
        self.use_friction = use_friction
        self.forced_softmax = forced_softmax

        self.q_proj = nn.Linear(hid, hid)
        self.k_proj = nn.Linear(hid, hid)
        self.w_short = nn.Linear(hid, hid)
        self.w_long = self.w_short if sign_symmetric else nn.Linear(hid, hid)
        if use_friction and (not sign_symmetric) and (not forced_softmax):
            self.fric_mod = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, hid))
        self.out_proj = nn.Linear(hid * 2, hid)
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)

    def encode_sequence(
        self,
        X: torch.Tensor,
        U: torch.Tensor,
        M: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_corr: torch.Tensor | None = None,
        f_fric: torch.Tensor | None = None,
        C_tail: torch.Tensor | None = None,
        delta_beta: torch.Tensor | None = None,
        se_beta_neg: torch.Tensor | None = None,
        **kwargs,
    ):
        h_seq, c = self.encode_nodes(X, U, M)
        B, N, L, H = h_seq.shape
        h = h_seq[:, :, -1, :]
        h_nbr = h[:, nbr_idx, :]

        lag_p = min(L, self.D_pos)
        lag_n = min(L, self.D_neg)
        h_p = h_seq[:, :, -lag_p:, :].mean(dim=2)
        h_n = h_seq[:, :, -lag_n:, :].mean(dim=2)

        scores = ((self.q_proj(h).unsqueeze(2) * self.k_proj(h_nbr)).sum(dim=-1) / math.sqrt(float(H))).masked_fill(nbr_mask.unsqueeze(0) == 0, -1e4)
        w = F.softmax(scores, dim=-1) * nbr_mask.unsqueeze(0)

        if self.forced_softmax or self.sign_symmetric:
            agg = (
                0.50 * torch.einsum("bnk,bnkh->bnh", w, h_nbr)
                + 0.30 * torch.einsum("bnk,bnkh->bnh", w, self.w_short(h_p[:, nbr_idx, :]))
                + 0.20 * torch.einsum("bnk,bnkh->bnh", w, self.w_long(h_n[:, nbr_idx, :]))
            )
        else:
            if (self.beta_tail > 0.0) and (C_tail is not None) and (delta_beta is not None) and (se_beta_neg is not None):
                c_bar = C_tail.mean(dim=-1)
                panic_amp = F.relu(c_bar - 0.18).view(B, 1, 1)
                leak_v = (0.04 + 0.85 * (se_beta_neg[:, nbr_idx] ** 2) + 0.85 * (delta_beta[:, nbr_idx] ** 2)).clamp(max=2.0) * (panic_amp ** 2)
                w_dn = w / (1.0 + 1.5 * self.beta_tail * leak_v)
            else:
                w_dn = w
            agg_short = torch.einsum("bnk,bnkh->bnh", w, self.w_short(h_p[:, nbr_idx, :]))
            agg_long = torch.einsum("bnk,bnkh->bnh", w_dn, self.w_long(h_n[:, nbr_idx, :]))
            if self.use_friction and (f_fric is not None):
                agg_long = agg_long * (1.0 + 0.15 * torch.tanh(self.fric_mod(f_fric)))
            agg = 0.50 * torch.einsum("bnk,bnkh->bnh", w, h_nbr) + 0.30 * agg_short + 0.20 * agg_long

        h_out = F.gelu(h + self.out_proj(torch.cat([h, agg], dim=-1)))
        return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), {}

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, nbr_corr: torch.Tensor | None = None, **kwargs):
        return self.encode_sequence(X, U, M, nbr_idx, nbr_mask, nbr_corr=nbr_corr, **kwargs)[3]


class PolaritySignedGNN(SparseGraphBase):
    """
    Polarity-Decoupled Signed-Correlation Contrast Backbone for High-Correlation Intra-Sector Universes:
    Strictly generalizes SGCN across asymmetric polarity lag windows (D_+ vs D_-),
    target short-sale friction conditioning, and left-tail crash-beta attenuation.
    """
    def __init__(
        self,
        d_x: int,
        d_u: int,
        d_m: int,
        hid: int = 64,
        n_h: int = 3,
        D_pos: int = 5,
        D_neg: int = 15,
        beta_tail: float = 0.50,
        sign_symmetric: bool = False,
        use_friction: bool = True,
    ):
        super().__init__(d_x, d_u, d_m, hid, n_h)
        self.D_pos = D_pos
        self.D_neg = D_neg
        self.beta_tail = beta_tail
        self.sign_symmetric = sign_symmetric
        self.use_friction = use_friction

        self.w_nbr = nn.Linear(hid, hid)
        self.w_neg_edge = nn.Linear(hid, hid)
        self.w_comb = nn.Linear(hid * 3, hid)
        self.head = MultiHorizonHead(hid + hid // 2, n_h, hid)
        self.w_short = nn.Linear(hid, hid, bias=False)
        self.w_long = self.w_short if sign_symmetric else nn.Linear(hid, hid, bias=False)
        if use_friction and (not sign_symmetric):
            self.fric_mod = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, hid))

    def encode_sequence(
        self,
        X: torch.Tensor,
        U: torch.Tensor,
        M: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_corr: torch.Tensor | None = None,
        f_fric: torch.Tensor | None = None,
        C_tail: torch.Tensor | None = None,
        delta_beta: torch.Tensor | None = None,
        se_beta_neg: torch.Tensor | None = None,
        **kwargs,
    ):
        h_seq, c = self.encode_nodes(X, U, M)
        B, N, L, _ = h_seq.shape
        h = h_seq[:, :, -1, :]
        h_nbr = h[:, nbr_idx, :]

        lag_p = min(L, self.D_pos)
        lag_n = min(L, self.D_neg)
        h_p = h_seq[:, :, -lag_p:, :].mean(dim=2)
        h_n = h_seq[:, :, -lag_n:, :].mean(dim=2)

        if nbr_corr is None:
            pos_m = nbr_mask.unsqueeze(0)
            neg_m = torch.zeros_like(pos_m)
        else:
            pos_m = ((nbr_corr >= 0.0).float() * nbr_mask).unsqueeze(0)
            neg_m = ((nbr_corr < 0.0).float() * nbr_mask).unsqueeze(0)
        wp = pos_m / (pos_m.sum(dim=-1, keepdim=True) + 1.0)
        wn = neg_m / (neg_m.sum(dim=-1, keepdim=True) + 1.0)

        agg_now = torch.einsum("bnk,bnkh->bnh", wp, self.w_nbr(h_nbr))
        if self.sign_symmetric:
            agg_p = 0.85 * agg_now + 0.15 * self.w_short(torch.einsum("bnk,bnkh->bnh", wp, h_n[:, nbr_idx, :]))
        else:
            if (self.beta_tail > 0.0) and (C_tail is not None) and (delta_beta is not None) and (se_beta_neg is not None):
                c_bar = C_tail.mean(dim=-1)
                panic_amp = F.relu(c_bar - 0.18).view(B, 1, 1)
                leak_v = (0.04 + 0.85 * (se_beta_neg[:, nbr_idx] ** 2) + 0.85 * (delta_beta[:, nbr_idx] ** 2)).clamp(max=2.0) * (panic_amp ** 2)
                wp_dn = wp / (1.0 + 1.5 * self.beta_tail * leak_v)
            else:
                wp_dn = wp
            agg_sh = self.w_short(torch.einsum("bnk,bnkh->bnh", wp, h_p[:, nbr_idx, :]))
            agg_lg = self.w_long(torch.einsum("bnk,bnkh->bnh", wp_dn, h_n[:, nbr_idx, :]))
            if self.use_friction and (f_fric is not None):
                agg_lg = agg_lg * (1.0 + 0.15 * torch.tanh(self.fric_mod(f_fric)))
            agg_p = 0.82 * agg_now + 0.08 * agg_sh + 0.10 * agg_lg

        agg_n = torch.einsum("bnk,bnkh->bnh", wn, self.w_neg_edge(h_nbr))
        h_out = F.gelu(self.w_comb(torch.cat([h, agg_p, agg_n], dim=-1)))
        return h_seq, h_out, c, self.head(torch.cat([h_out, c], dim=-1)), {}

    def forward(self, X: torch.Tensor, U: torch.Tensor, M: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor, nbr_corr: torch.Tensor | None = None, **kwargs):
        return self.encode_sequence(X, U, M, nbr_idx, nbr_mask, nbr_corr=nbr_corr, **kwargs)[3]


class SPIGShockBooster(nn.Module):
    """
    Stage-2 M2 (DPGE) + M3 (SPIG) + M4 (Cross-Fitted Utility) Residual Module:
    Operates strictly on out-of-fold Stage-1 residuals without perturbing Stage-1 representations.
    """
    def __init__(
        self,
        hid: int = 64,
        d_p: int = 16,
        n_h: int = 3,
        D_pos: int = 5,
        D_neg: int = 15,
        beta_tail: float = 0.50,
        rho_pgd: float = 0.20,
        sign_symmetric: bool = False,
        use_friction: bool = True,
        forced_softmax: bool = False,
        use_pgd: bool = True,
    ):
        super().__init__()
        self.hid = hid
        self.d_p = d_p
        self.n_h = n_h
        self.D_pos = D_pos
        self.D_neg = D_neg
        self.beta_tail = beta_tail
        self.rho_pgd = rho_pgd
        self.sign_symmetric = sign_symmetric
        self.use_friction = use_friction
        self.forced_softmax = forced_softmax
        self.use_pgd = use_pgd

        self.conv_pos = ZeroBiasMultiScaleConv1D(d_p)
        self.conv_neg = self.conv_pos if sign_symmetric else ZeroBiasMultiScaleConv1D(d_p)

        d_edge = 4
        m_hid = 24
        self.lin_shock_pos = nn.Linear(d_p + 3, n_h, bias=False)
        self.msg_pos_src = nn.Linear((d_p + 3) + hid, m_hid, bias=False)
        self.msg_pos_tgt = nn.Linear(hid, m_hid)
        self.msg_pos_edg = nn.Linear(d_edge, m_hid, bias=False)
        self.msg_pos_out = nn.Linear(m_hid, n_h, bias=False)

        if sign_symmetric:
            self.lin_shock_neg = self.lin_shock_pos
            self.msg_neg_src = self.msg_pos_src
            self.msg_neg_tgt = self.msg_pos_tgt
            self.msg_neg_edg = self.msg_pos_edg
            self.msg_neg_out = self.msg_pos_out
        else:
            self.lin_shock_neg = nn.Linear(d_p + 3, n_h, bias=False)
            self.msg_neg_src = nn.Linear((d_p + 3) + hid, m_hid, bias=False)
            self.msg_neg_tgt = nn.Linear(hid + (5 if use_friction else 0), m_hid)
            self.msg_neg_edg = nn.Linear(d_edge, m_hid, bias=False)
            self.msg_neg_out = nn.Linear(m_hid, n_h, bias=False)

        if use_friction:
            self.fric_msg_mod = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, n_h))

        self.zeta_head_pos = nn.Linear(hid + hid // 2, n_h)
        self.zeta_head_neg = self.zeta_head_pos if sign_symmetric else nn.Linear(hid + hid // 2, n_h)

        u_hid = 32
        self.u_pos_src = nn.Linear((d_p + 3) + hid, u_hid, bias=False)
        self.u_pos_tgt = nn.Linear(hid + (5 if use_friction else 0), u_hid)
        self.u_pos_edg = nn.Linear(d_edge, u_hid, bias=False)
        self.u_pos_out = nn.Linear(u_hid, n_h * 2)

        if sign_symmetric:
            self.u_neg_src = self.u_pos_src
            self.u_neg_tgt = self.u_pos_tgt
            self.u_neg_edg = self.u_pos_edg
            self.u_neg_out = self.u_pos_out
        else:
            self.u_neg_src = nn.Linear((d_p + 3) + hid, u_hid, bias=False)
            self.u_neg_tgt = nn.Linear(hid + (5 if use_friction else 0), u_hid)
            self.u_neg_edg = nn.Linear(d_edge, u_hid, bias=False)
            self.u_neg_out = nn.Linear(u_hid, n_h * 2)

        nn.init.normal_(self.u_pos_out.weight, mean=0.0, std=0.0020)
        nn.init.constant_(self.u_pos_out.bias[:n_h], 0.0010)
        nn.init.constant_(self.u_pos_out.bias[n_h:], -3.50)
        if not sign_symmetric:
            nn.init.normal_(self.u_neg_out.weight, mean=0.0, std=0.0020)
            nn.init.constant_(self.u_neg_out.bias[:n_h], 0.0014)
            nn.init.constant_(self.u_neg_out.bias[n_h:], -3.50)

        self.raw_alpha_pos = nn.Parameter(torch.tensor(0.0))
        self.raw_alpha_neg = nn.Parameter(torch.tensor(-0.35))
        self.raw_delta_pos = nn.Parameter(torch.full((n_h,), 0.0))
        self.raw_delta_neg = nn.Parameter(torch.full((n_h,), 0.0))
        self.raw_w_tail = nn.Parameter(torch.tensor([0.80, 0.55, 0.45]))

        if forced_softmax:
            self.sf_src = nn.Linear(d_p + hid, 24, bias=False)
            self.sf_tgt = nn.Linear(hid, 24)
            self.sf_edg = nn.Linear(d_edge, 24, bias=False)
            self.sf_out = nn.Linear(24, n_h)

    def _run_gershgorin_pgd(self, w: torch.Tensor, psi_node: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor) -> torch.Tensor:
        if not self.use_pgd or self.rho_pgd <= 0.0:
            return w
        K = w.shape[2]
        psi_n_node = F.normalize(psi_node.detach(), dim=-1, eps=1e-6)
        psi_n = psi_n_node[:, nbr_idx, :]
        Q_raw = torch.matmul(psi_n, psi_n.transpose(-1, -2)).clamp(min=0.0)
        valid_pair = (nbr_mask.unsqueeze(-1) * nbr_mask.unsqueeze(-2)).unsqueeze(0)
        eye_k = torch.eye(K, device=w.device, dtype=w.dtype).view(1, 1, K, K)
        Q_off = Q_raw * valid_pair * (1.0 - eye_k)
        q_inf = Q_off.sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1)
        eta = 1.0 / (1.0 + 2.0 * self.rho_pgd * q_inf)
        g = w
        for _ in range(5):
            qg = torch.matmul(Q_off, g)
            grad = (g - w) + 2.0 * self.rho_pgd * qg
            g = torch.clamp(g - eta * grad, min=torch.zeros_like(w), max=w)
        return g

    def forward(
        self,
        h_t: torch.Tensor,
        h5_node: torch.Tensor,
        h15_node: torch.Tensor,
        c_n: torch.Tensor,
        u_seq: torch.Tensor,
        f_fric: torch.Tensor,
        C_tail: torch.Tensor,
        delta_beta: torch.Tensor,
        se_beta_neg: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_same_ind: torch.Tensor,
        nbr_corr: torch.Tensor,
        z_mcap: torch.Tensor,
        detach_utility: bool = True,
    ):
        B, N, _ = h_t.shape
        K = nbr_idx.shape[1]
        hc_det = torch.cat([h_t.detach(), c_n.detach()], dim=-1)

        if self.sign_symmetric:
            u_sym_w = u_seq[:, :, -self.D_neg:]
            act_pos_node = (u_sym_w.abs().amax(dim=-1) > 0.22).float()
            act_neg_node = torch.zeros_like(act_pos_node)
            psi_pos_node, sum_pos_node = self.conv_pos(u_sym_w)
            psi_neg_node = torch.zeros_like(psi_pos_node)
            sum_neg_node = torch.zeros_like(sum_pos_node)
        else:
            u_pos_w = F.relu(u_seq[:, :, -self.D_pos:])
            u_neg_w = -F.relu(-u_seq[:, :, -self.D_neg:])
            act_pos_node = (u_pos_w.amax(dim=-1) > 0.22).float()
            act_neg_node = ((-u_neg_w).amax(dim=-1) > 0.28).float()
            psi_pos_node, sum_pos_node = self.conv_pos(u_pos_w)
            psi_neg_node, sum_neg_node = self.conv_neg(u_neg_w)

        sh_pos_node = 2.0 * torch.tanh(torch.cat([psi_pos_node, sum_pos_node], dim=-1) / 2.5)
        sh_neg_node = 2.0 * torch.tanh(torch.cat([psi_neg_node, sum_neg_node], dim=-1) / 2.5)

        I_pos = act_pos_node[:, nbr_idx] * nbr_mask.unsqueeze(0)
        I_neg = act_neg_node[:, nbr_idx] * nbr_mask.unsqueeze(0)

        fric_bar = f_fric.mean(dim=-1)
        fric_diff = fric_bar.unsqueeze(-1) - fric_bar[:, nbr_idx]
        mcap_lead = z_mcap[:, nbr_idx] - z_mcap.unsqueeze(-1)
        e_static = torch.stack([nbr_same_ind, nbr_corr], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        e_ij = torch.cat([e_static, fric_diff.unsqueeze(-1), mcap_lead.unsqueeze(-1)], dim=-1)

        tgt_in = torch.cat([h_t.detach()] + ([f_fric.detach()] if self.use_friction else []), dim=-1)
        up_h = F.gelu(
            self.u_pos_src(torch.cat([sh_pos_node.detach(), h_t.detach()], dim=-1))[:, nbr_idx, :]
            + self.u_pos_tgt(tgt_in).unsqueeze(2)
            + self.u_pos_edg(e_ij.detach())
        )
        u_out_pos = self.u_pos_out(up_h).view(B, N, K, 2, self.n_h)
        d_hat_pos = u_out_pos[:, :, :, 0, :]
        s_hat_pos = F.softplus(u_out_pos[:, :, :, 1, :]) + 1e-3

        if self.sign_symmetric:
            d_hat_neg = torch.zeros_like(d_hat_pos)
            s_hat_neg = torch.ones_like(s_hat_pos) * 0.030
        else:
            un_h = F.gelu(
                self.u_neg_src(torch.cat([sh_neg_node.detach(), h_t.detach()], dim=-1))[:, nbr_idx, :]
                + self.u_neg_tgt(tgt_in).unsqueeze(2)
                + self.u_neg_edg(e_ij.detach())
            )
            u_out_neg = self.u_neg_out(un_h).view(B, N, K, 2, self.n_h)
            d_hat_neg = u_out_neg[:, :, :, 0, :]
            s_hat_neg = F.softplus(u_out_neg[:, :, :, 1, :]) + 1e-3

        db_nbr = delta_beta[:, nbr_idx]
        se_nbr = se_beta_neg[:, nbr_idx]
        w_tail_pos = F.softplus(self.raw_w_tail)
        c_stress = (C_tail * w_tail_pos.unsqueeze(0)).sum(dim=-1) / (w_tail_pos.sum() + 1e-6)
        panic_amp = F.relu(c_stress - 0.18)
        base_beta_var = (0.04 + 0.85 * (se_nbr ** 2) + 0.85 * (db_nbr ** 2)).clamp(max=2.0)
        sigma2_leak = 0.085 * base_beta_var * (panic_amp.view(B, 1, 1) ** 2)

        if self.forced_softmax:
            sf_h = F.gelu(
                self.sf_src(torch.cat([psi_pos_node + psi_neg_node, h_t.detach()], dim=-1))[:, nbr_idx, :]
                + self.sf_tgt(h_t.detach()).unsqueeze(2)
                + self.sf_edg(e_ij)
            )
            logits_sf = self.sf_out(sf_h).masked_fill(nbr_mask.view(1, N, K, 1) == 0, -1e4)
            w_pos = F.softmax(logits_sf, dim=2) * nbr_mask.view(1, N, K, 1)
            w_neg = w_pos
            g_pos = w_pos
            g_neg = w_neg
        else:
            dp_g = d_hat_pos.detach() if detach_utility else d_hat_pos
            sp_g = s_hat_pos.detach() if detach_utility else s_hat_pos
            dn_g = d_hat_neg.detach() if detach_utility else d_hat_neg
            sn_g = s_hat_neg.detach() if detach_utility else s_hat_neg
            v_pos = F.relu(dp_g)
            v_neg = F.relu(dn_g)
            se2_pos = sp_g ** 2
            se2_neg = sn_g ** 2
            alpha_p = 0.65 + 1.10 * torch.sigmoid(self.raw_alpha_pos)
            alpha_n = 0.25 + 0.65 * torch.sigmoid(self.raw_alpha_neg)

            if self.sign_symmetric:
                r_pos = v_pos / (v_pos + alpha_p * se2_pos + 1e-5)
                delta_p = 0.34 + 0.22 * torch.sigmoid(self.raw_delta_pos).view(1, 1, 1, self.n_h)
                w_pos = I_pos.unsqueeze(-1) * ((r_pos - delta_p) / (1.0 - delta_p + 1e-4)).clamp(0.0, 1.0)
                g_pos = self._run_gershgorin_pgd(w_pos, psi_pos_node, nbr_idx, nbr_mask)
                if self.training:
                    g_pos = g_pos + 0.05 * I_pos.unsqueeze(-1) * (r_pos - r_pos.detach())
                w_neg = torch.zeros_like(w_pos)
                g_neg = torch.zeros_like(g_pos)
            else:
                r_pos = v_pos / (v_pos + alpha_p * se2_pos + 1e-5)
                r_neg = v_neg / (v_neg + alpha_n * se2_neg + self.beta_tail * sigma2_leak.unsqueeze(-1) + 1e-5)
                delta_p = 0.38 + 0.22 * torch.sigmoid(self.raw_delta_pos).view(1, 1, 1, self.n_h)
                delta_n = 0.24 + 0.20 * torch.sigmoid(self.raw_delta_neg).view(1, 1, 1, self.n_h)
                w_pos = I_pos.unsqueeze(-1) * ((r_pos - delta_p) / (1.0 - delta_p + 1e-4)).clamp(0.0, 1.0)
                w_neg = I_neg.unsqueeze(-1) * ((r_neg - delta_n) / (1.0 - delta_n + 1e-4)).clamp(0.0, 1.0)
                g_pos = self._run_gershgorin_pgd(w_pos, psi_pos_node, nbr_idx, nbr_mask)
                g_neg = self._run_gershgorin_pgd(w_neg, psi_neg_node, nbr_idx, nbr_mask)
                if self.training:
                    g_pos = g_pos + 0.05 * I_pos.unsqueeze(-1) * (r_pos - r_pos.detach())
                    g_neg = g_neg + 0.05 * I_neg.unsqueeze(-1) * (r_neg - r_neg.detach())

        edge_link = ((0.35 * nbr_same_ind + nbr_corr) * nbr_mask).unsqueeze(0).unsqueeze(-1)
        sh_p_lin = self.lin_shock_pos(sh_pos_node)[:, nbr_idx, :] * edge_link
        env_p = (sh_pos_node.norm(dim=-1, keepdim=True)[:, nbr_idx, :] / 2.0).clamp(0.0, 1.0)
        mp_int = env_p * self.msg_pos_out(F.gelu(
            self.msg_pos_src(torch.cat([sh_pos_node, h5_node.detach()], dim=-1))[:, nbr_idx, :]
            + self.msg_pos_tgt(h_t.detach()).unsqueeze(2)
            + self.msg_pos_edg(e_ij)
        ))
        m_raw_pos = (1.0 if self.forced_softmax else I_pos.unsqueeze(-1)) * (sh_p_lin + 0.25 * mp_int)

        if self.sign_symmetric and not self.forced_softmax:
            m_raw_neg = torch.zeros_like(m_raw_pos)
        else:
            fric_amp = (1.0 + 0.45 * torch.tanh(self.fric_msg_mod(f_fric))).unsqueeze(2) if self.use_friction else 1.0
            sh_n_lin = (self.lin_shock_neg(sh_neg_node)[:, nbr_idx, :] * edge_link) * fric_amp
            env_n = (sh_neg_node.norm(dim=-1, keepdim=True)[:, nbr_idx, :] / 2.0).clamp(0.0, 1.0)
            tgt_n_in = torch.cat([h_t.detach(), f_fric], dim=-1) if (self.use_friction and not self.sign_symmetric) else h_t.detach()
            mn_int = env_n * self.msg_neg_out(F.gelu(
                self.msg_neg_src(torch.cat([sh_neg_node, h15_node.detach()], dim=-1))[:, nbr_idx, :]
                + self.msg_neg_tgt(tgt_n_in).unsqueeze(2)
                + self.msg_neg_edg(e_ij)
            ))
            m_raw_neg = (1.0 if self.forced_softmax else I_neg.unsqueeze(-1)) * (sh_n_lin + 0.25 * mn_int)

        zeta_pos = 0.50 * torch.sigmoid(self.zeta_head_pos(hc_det))
        k_anchor = 0.25 if self.forced_softmax else 1.25
        dy_pos = zeta_pos * ((g_pos * m_raw_pos).sum(dim=2) / (k_anchor + g_pos.sum(dim=2) + 1e-6))
        if self.sign_symmetric and not self.forced_softmax:
            zeta_neg = torch.zeros_like(zeta_pos)
            dy_neg = torch.zeros_like(dy_pos)
        else:
            zeta_neg = 0.50 * torch.sigmoid(self.zeta_head_neg(hc_det))
            dy_neg = zeta_neg * ((g_neg * m_raw_neg).sum(dim=2) / (k_anchor + g_neg.sum(dim=2) + 1e-6))

        if self.forced_softmax:
            abs_pos_rate, abs_neg_rate = 0.0, 0.0
        elif self.sign_symmetric:
            act_m = (I_pos > 0.5)
            abs_sym = float(((g_pos[..., -1].detach() <= 1e-4) & act_m).float().sum().item() / (act_m.float().sum().item() + 1e-6))
            abs_pos_rate, abs_neg_rate = abs_sym, abs_sym
        else:
            act_pm = (I_pos > 0.5)
            act_nm = (I_neg > 0.5)
            abs_pos_rate = float(((g_pos[..., -1].detach() <= 1e-4) & act_pm).float().sum().item() / (act_pm.float().sum().item() + 1e-6))
            abs_neg_rate = float(((g_neg[..., -1].detach() <= 1e-4) & act_nm).float().sum().item() / (act_nm.float().sum().item() + 1e-6))

        aux = {
            "m_raw_pos": m_raw_pos,
            "m_raw_neg": m_raw_neg,
            "zeta_pos": zeta_pos,
            "zeta_neg": zeta_neg,
            "d_hat_pos": d_hat_pos,
            "s_hat_pos": s_hat_pos,
            "d_hat_neg": d_hat_neg,
            "s_hat_neg": s_hat_neg,
            "w_pos": w_pos,
            "w_neg": w_neg,
            "g_pos": g_pos,
            "g_neg": g_neg,
            "I_pos": I_pos,
            "I_neg": I_neg,
            "panic_amp": panic_amp,
            "abs_pos_rate": abs_pos_rate,
            "abs_neg_rate": abs_neg_rate,
        }
        return dy_pos + dy_neg, aux


class SPARNet(nn.Module):
    def __init__(
        self,
        d_x: int,
        d_u: int,
        d_m: int,
        hid: int = 64,
        d_p: int = 16,
        n_h: int = 3,
        D_pos: int = 5,
        D_neg: int = 15,
        beta_tail: float = 0.50,
        rho_pgd: float = 0.20,
        K_ref: float = 1.25,
        backbone_type: str = "default",
        sign_symmetric: bool = False,
        use_friction: bool = True,
        forced_softmax: bool = False,
        use_pgd: bool = True,
    ):
        super().__init__()
        self.hid = hid
        self.d_p = d_p
        self.n_h = n_h
        self.D_pos = D_pos
        self.D_neg = D_neg
        self.beta_tail = beta_tail
        self.rho_pgd = rho_pgd
        self.K_ref = K_ref
        self.backbone_type = backbone_type
        self.sign_symmetric = sign_symmetric
        self.use_friction = use_friction
        self.forced_softmax = forced_softmax
        self.use_pgd = use_pgd

        if backbone_type == "lstm":
            self.backbone = LSTMBaseline(d_x, d_u, d_m, hid=hid, n_h=n_h)
            self.rel_branch = None
            self.dense_attn_bb = None
            self.dense_signed_bb = None
        elif backbone_type == "tcn":
            self.backbone = TCNBaseline(d_x, d_u, d_m, hid=hid, n_h=n_h)
            self.rel_branch = None
            self.dense_attn_bb = None
            self.dense_signed_bb = None
        elif backbone_type == "gwnet":
            self.backbone = GenericSTGNN(d_x, d_u, d_m, hid=hid, n_h=n_h, variant="gwnet")
            self.rel_branch = None
            self.dense_attn_bb = None
            self.dense_signed_bb = None
        elif backbone_type == "master":
            self.backbone = FinancialGraphBaseline(d_x, d_u, d_m, hid=hid, n_h=n_h, variant="master")
            self.rel_branch = None
            self.dense_attn_bb = None
            self.dense_signed_bb = None
        else:
            # Default SPAR-Net v5: 2-layer LSTM temporal encoder (with calm-regime polarity manifold
            # regularization and balanced dual-tail ListNet)
            self.backbone = LSTMBaseline(d_x, d_u, d_m, hid=hid, n_h=n_h)
            self.rel_branch = None
            self.dense_attn_bb = None
            self.dense_signed_bb = None

        self.spig_booster = SPIGShockBooster(
            hid=hid, d_p=d_p, n_h=n_h, D_pos=D_pos, D_neg=D_neg,
            beta_tail=beta_tail, rho_pgd=rho_pgd,
            sign_symmetric=sign_symmetric, use_friction=use_friction,
            forced_softmax=forced_softmax, use_pgd=use_pgd,
        )

    def forward(
        self,
        X: torch.Tensor,
        U: torch.Tensor,
        M: torch.Tensor,
        u_seq: torch.Tensor,
        f_fric: torch.Tensor,
        C_tail: torch.Tensor,
        delta_beta: torch.Tensor,
        se_beta_neg: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_same_ind: torch.Tensor,
        nbr_corr: torch.Tensor,
        z_mcap: torch.Tensor,
        **kwargs,
    ):
        h_seq, h_t, c_n, y0_bb, bb_aux = self.backbone.encode_sequence(
            X, U, M, nbr_idx=nbr_idx, nbr_mask=nbr_mask, nbr_corr=nbr_corr
        )
        B, N, L, _ = h_seq.shape
        lag_p = min(L, self.D_pos)
        lag_n = min(L, self.D_neg)
        h5_node = h_seq[:, :, -lag_p:, :].mean(dim=2)
        h15_node = h_seq[:, :, -lag_n:, :].mean(dim=2)

        dy_spig, aux = self.spig_booster(
            h_t, h5_node, h15_node, c_n,
            u_seq=u_seq, f_fric=f_fric, C_tail=C_tail,
            delta_beta=delta_beta, se_beta_neg=se_beta_neg,
            nbr_idx=nbr_idx, nbr_mask=nbr_mask,
            nbr_same_ind=nbr_same_ind, nbr_corr=nbr_corr, z_mcap=z_mcap,
        )
        pol_align_loss = torch.tensor(0.0, device=X.device)
        if self.training:
            calm_mask = (aux["panic_amp"].view(B, 1, 1) == 0.0).float() if (not self.sign_symmetric and self.beta_tail > 0.0) else 1.0
            pos_edge_m = ((nbr_corr > 0.02).float() * nbr_mask).unsqueeze(0)
            diff_sq = ((h_t.unsqueeze(2) - h_t[:, nbr_idx, :]) ** 2).mean(dim=-1)
            pol_align_loss = 0.05 * (diff_sq * calm_mask * pos_edge_m).sum() / (nbr_mask.sum() * B + 1e-6)

        aux["y0"] = y0_bb
        aux["pol_align_loss"] = pol_align_loss
        aux["bb_aux_loss"] = bb_aux.get("aux_loss", torch.tensor(0.0, device=X.device))
        return y0_bb + dy_spig, aux
