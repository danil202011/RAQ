"""RAQ Studio 24kHz Neural Audio Codec — Direct Haar-200D + Multi-Rank Stiefel RAQ + v3 Cavity Search.

MIT Licensed (commercial use, modification, and redistribution permitted).
Encode any 24kHz/48kHz audio file into rate-scalable .raq bitstreams (1.5 / 3.0 / 6.0 / 12.0 kbps)
and decode back to studio 24kHz WAV without VQ centroids, FSQ grids, or lossy bottleneck autoencoders.

CLI Usage:
    python raq_codec_24k.py compress input.wav out.raq --kbps 12 --recon out_12k.wav
    python raq_codec_24k.py decompress out.raq decoded.wav
"""
import argparse
import math
import struct
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from vocos import Vocos

SR = 24000
RATES = [4, 8, 16, 32]  # 1.5, 3.0, 6.0, 12.0 kbps
KBPS_TO_STAGES = {1.5: 4, 3.0: 8, 6.0: 16, 12.0: 32, 12: 32, 6: 16, 3: 8}
MAGIC = b'RAQ2'


def smooth_min_gate(a, b, beta=12.0):
    return -(1.0 / beta) * torch.logaddexp(-beta * a, -beta * b)


def qr_stiefel(V):
    Q, R = torch.linalg.qr(V)
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return Q * sign.unsqueeze(-2)


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim, hidden, k=7, dilation=1):
        super().__init__()
        pad = (k // 2) * dilation
        self.dw = nn.Conv1d(dim, dim, k, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x):
        res = x
        x = self.dw(x).transpose(1, 2)
        x = self.pw2(F.gelu(self.pw1(self.norm(x)))) * self.gamma
        return res + x.transpose(1, 2)


class SingleRAQString(nn.Module):
    """8-bit Multi-Rank Stiefel Hyperplane String (D=8, r in {3,5,7} + r=8 shocks) + Block-Thomas Cholesky."""
    def __init__(self, D=8, n_sheet=223, n_shock=32, r_max=7, n_bands=4, eps0=1e-2):
        super().__init__()
        self.D = D
        self.n_sheet = n_sheet
        self.n_shock = n_shock
        self.n_codes = 1 + n_sheet + n_shock
        self.r_max = r_max
        self.n_bands = n_bands
        self.eps0 = eps0

        rm = torch.zeros(n_sheet, r_max)
        rm[:74, :3] = 1.0
        rm[74:148, :5] = 1.0
        rm[148:, :7] = 1.0
        self.register_buffer('rank_mask', rm)
        self.register_buffer('pde_basis', self._make_pde_basis(D, n_bands))

        self.V_sheet = nn.Parameter(torch.randn(n_sheet, D, r_max) * 0.5)
        self.tau_sheet = nn.Parameter(torch.randn(n_sheet, r_max) * 0.4)
        self.raw_kappa_sheet = nn.Parameter(torch.zeros(n_sheet))
        self.raw_gate_sheet = nn.Parameter(torch.full((n_sheet, 2), 1.5))
        self.delta_sheet = nn.Parameter(torch.zeros(n_sheet, n_bands))

        self.V_shock = nn.Parameter(torch.randn(n_shock, D, D) * 0.5)
        self.tau_shock = nn.Parameter(torch.randn(n_shock, D) * 0.4)
        self.raw_kappa_shock = nn.Parameter(torch.zeros(n_shock))
        self.raw_gate_shock = nn.Parameter(torch.full((n_shock, 2), -1.0))
        self.delta_shock = nn.Parameter(torch.zeros(n_shock, n_bands))

        self.raw_omega = nn.Parameter(torch.full((D,), 0.8))
        self.raw_omega_scale = nn.Parameter(torch.full((self.n_codes,), math.log(math.e - 1.0)))
        self.raw_beta_bend = nn.Parameter(torch.tensor(-0.5))

    @staticmethod
    def _make_pde_basis(D, n_bands=4):
        B = torch.zeros(n_bands, D, D)
        edges = torch.linspace(0, D - 1, n_bands + 1)
        for b in range(n_bands):
            i0 = int(edges[b].item())
            i1 = max(i0 + 1, int(edges[b + 1].item()))
            for i in range(i0, min(i1, D - 1)):
                B[b, i, i] -= 0.5
                B[b, i + 1, i] += 0.5
                B[b, i, i + 1] -= 0.5
                B[b, i + 1, i + 1] += 0.5
        return B

    def compile_dict(self):
        dev, dt = self.V_sheet.device, self.V_sheet.dtype
        D = self.D
        I_D = torch.eye(D, device=dev, dtype=dt)

        U_sh = qr_stiefel(self.V_sheet) * self.rank_mask.unsqueeze(1)
        tau_sh = self.tau_sheet * self.rank_mask
        kap_sh = 5.0 + 10.0 * torch.sigmoid(self.raw_kappa_sheet)
        gate_sh = torch.sigmoid(self.raw_gate_sheet)
        Lam_sh = self.eps0 * I_D.unsqueeze(0) + kap_sh.view(-1, 1, 1) * torch.bmm(U_sh, U_sh.transpose(1, 2))
        h_sh = kap_sh.unsqueeze(1) * torch.bmm(U_sh, tau_sh.unsqueeze(2)).squeeze(2)

        U_sk = qr_stiefel(self.V_shock)
        kap_sk = 6.0 + 12.0 * torch.sigmoid(self.raw_kappa_shock)
        gate_sk = torch.sigmoid(self.raw_gate_shock)
        eps_sk = self.eps0 + 4.0 * ((1.0 - 0.5 * (gate_sk[:, 0] + gate_sk[:, 1])) ** 2)
        Lam_sk = eps_sk.view(-1, 1, 1) * I_D.unsqueeze(0) + kap_sk.view(-1, 1, 1) * torch.bmm(U_sk, U_sk.transpose(1, 2))
        h_sk = kap_sk.unsqueeze(1) * torch.bmm(U_sk, self.tau_shock.unsqueeze(2)).squeeze(2)

        Lambda = torch.cat([(100.0 * I_D).unsqueeze(0), Lam_sh, Lam_sk], dim=0)
        h_force = torch.cat([torch.zeros((1, D), device=dev, dtype=dt), h_sh, h_sk], dim=0)
        delta = torch.cat([torch.zeros((1, self.n_bands), device=dev, dtype=dt), self.delta_sheet, self.delta_shock], dim=0)
        flux = torch.einsum('kb,bij->kij', 0.25 * torch.tanh(delta), self.pde_basis)
        T_all = I_D.unsqueeze(0) + flux
        gates = torch.cat([torch.zeros((1, 2), device=dev, dtype=dt), gate_sh, gate_sk], dim=0)
        omega0 = F.softplus(self.raw_omega)
        om_s = F.softplus(self.raw_omega_scale).clamp(0.1, 4.0)
        Tt_Om_T = torch.matmul(T_all.transpose(-1, -2), omega0.view(1, D, 1) * T_all)

        return dict(
            Lambda=Lambda, h_force=h_force, T_all=T_all, Tt_Om_T=Tt_Om_T,
            gates=gates, omega0=omega0, om_s=om_s,
            U_sh=U_sh, tau_sh=tau_sh, kap_sh=kap_sh, U_sk=U_sk, kap_sk=kap_sk
        )

    @torch.no_grad()
    def encode(self, x, comp, k_sieve=24, hyst_weight=0.001, mod_weight=0.45):
        B, T, D = x.shape
        dev, dt = x.device, x.dtype
        energy = (x * x).sum(dim=-1)
        is_sil = energy <= 1e-6

        U_sh, tau_sh, kap_sh = comp['U_sh'], comp['tau_sh'], comp['kap_sh']
        U_sk, kap_sk = comp['U_sk'], comp['kap_sk']
        x_flat = x.reshape(B * T, D)
        u_proj = torch.einsum('nd,kdr->nkr', x_flat, U_sh)
        proj_sh = u_proj - tau_sh.unsqueeze(0)
        unmeas = (energy.reshape(-1, 1) - (u_proj * u_proj).sum(dim=-1)).clamp_min(0.0)
        dist_sh = kap_sh.unsqueeze(0) * (proj_sh * proj_sh).sum(dim=-1) + 0.35 * unmeas
        proj_sk = torch.einsum('nd,kdr->nkr', x_flat, U_sk) - self.tau_shock.unsqueeze(0)
        dist_sk = 0.50 * kap_sk.unsqueeze(0) * (proj_sk * proj_sk).sum(dim=-1)
        raw_dist = torch.cat([dist_sh, dist_sk], dim=1)

        k_sh = min(k_sieve - 4, self.n_sheet)
        _, top_sh = torch.topk(raw_dist[:, :self.n_sheet], k=k_sh, dim=1, largest=False)
        _, top_sk = torch.topk(raw_dist[:, self.n_sheet:], k=min(4, self.n_shock), dim=1, largest=False)
        cand_grid = torch.cat([top_sh + 1, top_sk + 1 + self.n_sheet], dim=1).reshape(B, T, -1)
        K0 = cand_grid.shape[2]

        Lam_all, h_all, T_all, Tt_Om_T = comp['Lambda'], comp['h_force'], comp['T_all'], comp['Tt_Om_T']
        gates_all, omega0, om_s_all = comp['gates'], comp['omega0'], comp['om_s']
        Om_mat = torch.diag(omega0).unsqueeze(0).expand(B, D, D)
        I_D = torch.eye(D, device=dev, dtype=dt).unsqueeze(0)

        codes = torch.zeros((B, T), dtype=torch.long, device=dev)
        P_prev = (100.0 * I_D).repeat(B, 1, 1)
        x_est_prev = torch.zeros((B, D), device=dev, dtype=dt)
        b_prev = torch.zeros((B,), dtype=torch.long, device=dev)

        for t in range(T):
            sil_t = is_sil[:, t]
            cands = cand_grid[:, t]
            x_true_t = x[:, t]

            g_edge = smooth_min_gate(gates_all[b_prev, 1].unsqueeze(1), gates_all[cands, 0])
            g_edge = torch.where((b_prev == 0).unsqueeze(1), torch.zeros_like(g_edge), g_edge)
            om_edge = g_edge * 0.5 * (om_s_all[b_prev].unsqueeze(1) + om_s_all[cands])

            T_step = 0.5 * (T_all[b_prev].unsqueeze(1) + T_all[cands])
            x_pred = torch.matmul(T_step, x_est_prev.unsqueeze(1).unsqueeze(-1)).squeeze(-1)

            P_inv = torch.linalg.solve(P_prev + Om_mat, Om_mat)
            P_tb = Om_mat - torch.bmm(Om_mat, P_inv)
            P_prior = om_edge.view(B, K0, 1, 1) * P_tb.unsqueeze(1)
            f_prior = torch.matmul(P_prior, x_pred.unsqueeze(-1)).squeeze(-1)

            P_post = P_prior + Lam_all[cands]
            f_post = f_prior + h_all[cands]

            if t + 1 < T:
                g_next = gates_all[cands, 1] * (~is_sil[:, t + 1]).float().unsqueeze(1) * om_s_all[cands]
                P_look = P_post + g_next.view(B, K0, 1, 1) * Tt_Om_T[cands]
                Tt_Om = T_all[cands].transpose(-1, -2) * omega0.view(1, 1, D, 1)
                f_look = f_post + g_next.unsqueeze(-1) * torch.matmul(Tt_Om, x[:, t + 1].unsqueeze(1).unsqueeze(-1)).squeeze(-1)
                x_cand = torch.linalg.solve(P_look, f_look.unsqueeze(-1)).squeeze(-1)
            else:
                x_cand = torch.linalg.solve(P_post, f_post.unsqueeze(-1)).squeeze(-1)

            diff = x_cand - x_true_t.unsqueeze(1)
            cost = (diff * diff).sum(dim=-1)
            if t > 0:
                dv_hat = x_cand - x_est_prev.unsqueeze(1)
                dv_true = (x_true_t - x[:, t - 1]).unsqueeze(1)
                cost = cost + mod_weight * ((dv_hat - dv_true) ** 2).sum(dim=-1) + hyst_weight * (cands != b_prev.unsqueeze(1)).float()

            best_idx = cost.argmin(dim=1)
            chosen = torch.where(sil_t, torch.zeros_like(best_idx), cands.gather(1, best_idx.unsqueeze(1)).squeeze(1))
            codes[:, t] = chosen

            P_sel = P_post.gather(1, best_idx.view(B, 1, 1, 1).expand(B, 1, D, D)).squeeze(1)
            f_sel = f_post.gather(1, best_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)
            x_sel = torch.linalg.solve(P_sel, f_sel.unsqueeze(-1)).squeeze(-1)
            P_prev = torch.where(sil_t.view(B, 1, 1), 100.0 * I_D, P_sel)
            x_est_prev = torch.where(sil_t.view(B, 1), torch.zeros_like(x_sel), x_sel)
            b_prev = chosen
        return codes

    def decode(self, codes, comp):
        B, T = codes.shape
        D = self.D
        c = codes.long()
        Lam, h, T_tok = comp['Lambda'][c], comp['h_force'][c], comp['T_all'][c]
        gates, omega0, om_s = comp['gates'][c], comp['omega0'], comp['om_s'][c]

        g_link = torch.where(
            (c[:, :-1] == 0) | (c[:, 1:] == 0),
            torch.zeros(B, T - 1, device=c.device),
            smooth_min_gate(gates[:, :-1, 1], gates[:, 1:, 0])
        )
        Om_vec = (g_link * 0.5 * (om_s[:, :-1] + om_s[:, 1:])).unsqueeze(-1) * omega0.view(1, 1, D)
        T_mat = 0.5 * (T_tok[:, :-1] + T_tok[:, 1:])
        H_sub = -Om_vec.unsqueeze(-1) * T_mat
        H_diag = Lam.clone()
        H_diag[:, :-1] = H_diag[:, :-1] + torch.matmul(T_mat.transpose(-1, -2), -H_sub)
        H_diag[:, 1:] = H_diag[:, 1:] + torch.diag_embed(Om_vec)

        Ld, Ls, yl = [], [], []
        L0 = torch.linalg.cholesky(H_diag[:, 0])
        Ld.append(L0)
        yl.append(torch.linalg.solve_triangular(L0, h[:, 0].unsqueeze(-1), upper=False).squeeze(-1))
        for t in range(1, T):
            Lt_sub_T = torch.linalg.solve_triangular(Ld[t - 1], H_sub[:, t - 1].transpose(-1, -2), upper=False)
            Lt_sub = Lt_sub_T.transpose(-1, -2)
            St = H_diag[:, t] - torch.bmm(Lt_sub, Lt_sub_T)
            St = 0.5 * (St + St.transpose(-1, -2))
            Lt = torch.linalg.cholesky(St)
            yt = torch.linalg.solve_triangular(
                Lt, (h[:, t] - torch.bmm(Lt_sub, yl[t - 1].unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), upper=False
            ).squeeze(-1)
            Ld.append(Lt); Ls.append(Lt_sub); yl.append(yt)

        xl = [None] * T
        xl[T - 1] = torch.linalg.solve_triangular(Ld[T - 1].transpose(-1, -2), yl[T - 1].unsqueeze(-1), upper=True).squeeze(-1)
        for t in range(T - 2, -1, -1):
            rhs = yl[t] - torch.bmm(Ls[t].transpose(-1, -2), xl[t + 1].unsqueeze(-1)).squeeze(-1)
            xl[t] = torch.linalg.solve_triangular(Ld[t].transpose(-1, -2), rhs.unsqueeze(-1), upper=True).squeeze(-1)
        x = torch.stack(xl, dim=1)

        if T >= 3:
            beta = 0.30 * torch.sigmoid(self.raw_beta_bend)
            g_mid = (g_link[:, :-1] * g_link[:, 1:]).unsqueeze(-1)
            x = torch.cat([
                x[:, :1],
                x[:, 1:-1] + beta * g_mid * (0.5 * (x[:, :-2] + x[:, 2:]) - x[:, 1:-1]),
                x[:, -1:]
            ], dim=1)
        return torch.where((c == 0).unsqueeze(-1), torch.zeros_like(x), x)


def _links(c, a, b):
    gl, gr = c['gates'][a, 1], c['gates'][b, 0]
    g = -torch.logaddexp(-12.0 * gl, -12.0 * gr) / 12.0
    g = torch.where((a == 0) | (b == 0), torch.zeros_like(g), g)
    w = g * 0.5 * (c['om_s'][a] + c['om_s'][b])
    W = w[..., None] * c['omega0']
    T = 0.5 * (c['T_all'][a] + c['T_all'][b])
    WT = W[..., None] * T
    return T.mT @ WT, torch.diag_embed(W), WT


def _eliminate(K, F_rhs, C):
    eye = 1e-5 * torch.eye(K.shape[-1], device=K.device, dtype=K.dtype)
    rhs = torch.cat([C, F_rhs.expand(*K.shape[:-1], 1)], -1)
    sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(0.5 * (K + K.mT) + eye))
    return sol[..., :-1], sol[..., -1:]


def _scan(A, f, u, v, w):
    p, h = [A[:, 0]], [f[:, 0]]
    for i in range(A.shape[1] - 1):
        M, b = _eliminate(p[-1] + u[:, i], h[-1], w[:, i].mT)
        p.append(A[:, i + 1] + v[:, i] - w[:, i] @ M)
        h.append(f[:, i + 1] + w[:, i] @ b)
    return torch.stack(p, 1), torch.stack(h, 1)


@torch.no_grad()
def cavity_refine_string(q, comp, code, u_target, frame_w, n_passes=1):
    """Vectorized Exact Two-Sided 255-Code Cavity Elimination (`v3` search) with transient consonant weighting."""
    B, T = code.shape
    if T < 4:
        return code
    choices = torch.arange(1, 256, device=code.device)
    eye = 1e-5 * torch.eye(q.D, device=code.device, dtype=u_target.dtype)

    for _ in range(n_passes):
        for phase in (0, 1, 2):
            A, f = comp['Lambda'][code], comp['h_force'][code].unsqueeze(-1)
            u, v, w = _links(comp, code[:, :-1], code[:, 1:])
            P, h = _scan(A, f, u, v, w)
            R, l = [x.flip(1) for x in _scan(A.flip(1), f.flip(1), v.flip(1), u.flip(1), w.flip(1).mT)]
            x_base = q.decode(code, comp)

            pos_vec = torch.arange(phase, T, 3, device=code.device)
            M_pos = len(pos_vec)
            if M_pos == 0:
                continue
            row = torch.arange(B, device=code.device)[:, None].expand(B, M_pos).reshape(-1)
            pos = pos_vec[None, :].expand(B, M_pos).reshape(-1)
            Lp, Hp = (pos - 1).clamp(min=0), (pos + 1).clamp(max=T - 1)
            prev = torch.where(pos > 0, code[row, Lp], 0)[:, None]
            nxt = torch.where(pos < T - 1, code[row, Hp], 0)[:, None]

            a, b_m, d = _links(comp, prev, choices[None, :])
            e, r_m, s = _links(comp, choices[None, :], nxt)
            Ml, bl = _eliminate(P[row, Lp][:, None] + a, h[row, Lp][:, None], d.mT)
            Mr, br = _eliminate(R[row, Hp][:, None] + r_m, l[row, Hp][:, None], s)
            J = comp['Lambda'][choices][None] + b_m + e - d @ Ml - s.mT @ Mr
            y = comp['h_force'][choices][None, ..., None] + d @ bl + s.mT @ br
            mid = torch.cholesky_solve(y, torch.linalg.cholesky(0.5 * (J + J.mT) + eye)).squeeze(-1)

            err = (mid - u_target[row, pos][:, None, :]).pow(2).sum(-1) * frame_w[row, pos][:, None]
            xl = (Ml @ mid.unsqueeze(-1) + bl).squeeze(-1)
            xr = (Mr @ mid.unsqueeze(-1) + br).squeeze(-1)
            err = err + 0.5 * (pos > 0).float()[:, None] * (xl - u_target[row, Lp][:, None, :]).pow(2).sum(-1) * frame_w[row, Lp][:, None]
            err = err + 0.5 * (pos + 1 < T).float()[:, None] * (xr - u_target[row, Hp][:, None, :]).pow(2).sum(-1) * frame_w[row, Hp][:, None]

            best_c = (err.argmin(dim=-1) + 1).view(B, M_pos)
            new_code = code.clone()
            cur_slice = code[:, pos_vec]
            new_code[:, pos_vec] = torch.where(cur_slice == 0, cur_slice, best_c)

            x_new = q.decode(new_code, comp)
            old_loss = ((x_base - u_target).pow(2).sum(-1) * frame_w).sum(-1)
            new_loss = ((x_new - u_target).pow(2).sum(-1) * frame_w).sum(-1)
            code = torch.where((new_loss < old_loss)[:, None], new_code, code)
    return code


class DirectHaar200DRAQCodec(nn.Module):
    """Lossless Haar-200D Mel-Pair Transform + 32-String Kalman-Sieve/Cavity RAQ + Rate-Conditioned Residual PostNet."""
    def __init__(self, dim=200, D_sub=8, n_stages=32, hid=384):
        super().__init__()
        self.dim = dim
        self.D_sub = D_sub
        self.n_stages = n_stages

        self.register_buffer('feat_w', torch.ones(dim))
        self.register_buffer('P_sub', torch.zeros(n_stages, dim, D_sub))
        self.register_buffer('stage_mean', torch.zeros(n_stages, D_sub))
        self.register_buffer('stage_scale', torch.ones(n_stages, D_sub))
        self.qs = nn.ModuleList([SingleRAQString(D=D_sub, r_max=7, n_bands=4) for _ in range(n_stages)])

        self.post_in = nn.Conv1d(100, hid, 7, padding=3)
        self.rate_film = nn.Embedding(len(RATES), hid * 2)
        nn.init.zeros_(self.rate_film.weight)
        self.post_body = nn.Sequential(
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=1),
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=2),
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=4),
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=1),
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=2),
            ConvNeXtBlock1D(hid, hid * 2, 7, dilation=1),
        )
        self.post_norm = nn.LayerNorm(hid)
        self.post_out = nn.Linear(hid, 100)

        fw = torch.ones(200)
        fw[:30] = 1.35; fw[30:60] = 1.15
        fw[100:130] = 1.35; fw[130:160] = 1.15
        self.feat_w.copy_(fw)

    def mel_to_haar200(self, mel):
        mel_c = mel.clamp(-12.0, 6.0)
        orig_T = mel_c.shape[2]
        if orig_T % 2 == 1:
            mel_c = F.pad(mel_c, (0, 1), mode='replicate')
        mel_n = (mel_c + 5.0) / 3.5
        a = mel_n[:, :, 0::2].transpose(1, 2)
        b = mel_n[:, :, 1::2].transpose(1, 2)
        s2 = math.sqrt(0.5)
        x = torch.cat([(a + b) * s2, (b - a) * s2], dim=-1) * self.feat_w.view(1, 1, 200)
        return x.float(), orig_T

    def haar200_to_mel(self, x, target_T=None):
        xu = x.float() / self.feat_w.view(1, 1, 200)
        u, v = xu[..., :100], xu[..., 100:]
        s2 = math.sqrt(0.5)
        a, b = (u - v) * s2, (u + v) * s2
        B, T, _ = a.shape
        mel_n = torch.stack([a, b], dim=2).reshape(B, T * 2, 100).transpose(1, 2)
        mel = (mel_n * 3.5 - 5.0).clamp(-12.0, 6.0)
        return mel[:, :, :target_T] if target_T is not None else mel

    def refine_mel(self, mel_raq, rate_idx):
        B, _, _ = mel_raq.shape
        mel_n = (mel_raq + 5.0) / 3.5
        h = self.post_in(mel_n)
        r_t = torch.full((B,), rate_idx, dtype=torch.long, device=mel_raq.device)
        gamma, beta = self.rate_film(r_t).unsqueeze(2).chunk(2, dim=1)
        h = self.post_body(h * (1.0 + gamma) + beta).transpose(1, 2)
        delta = self.post_out(self.post_norm(h)).transpose(1, 2)
        return (mel_raq + delta).clamp(-12.0, 6.0)

    @torch.no_grad()
    def encode_bitstream(self, mel, n_stages=32, use_v3_cavity=True):
        x, orig_T = self.mel_to_haar200(mel)
        res = x.clone()
        v_flux = x[..., 100:].pow(2).mean(dim=-1).sqrt()
        fw = 1.0 + 2.5 * (v_flux / (v_flux.mean(dim=-1, keepdim=True) + 1e-4)).clamp(0.0, 2.5)
        codes = []
        for j in range(n_stages):
            Pj = self.P_sub[j]
            mu_j = self.stage_mean[j].view(1, 1, self.D_sub)
            sc_j = self.stage_scale[j].view(1, 1, self.D_sub)
            u_norm = (torch.matmul(res, Pj) - mu_j) / sc_j
            comp = self.qs[j].compile_dict()
            c_j = self.qs[j].encode(u_norm, comp, k_sieve=24, mod_weight=0.45)
            if use_v3_cavity and j < 12:
                c_j = cavity_refine_string(self.qs[j], comp, c_j, u_norm, fw, n_passes=1)
            uq = self.qs[j].decode(c_j, comp)
            res = res - torch.matmul(uq * sc_j + mu_j, Pj.T)
            codes.append(c_j.to(torch.uint8))
        return torch.stack(codes, dim=0), orig_T  # [n_stages, B, T_lat]

    @torch.no_grad()
    def decode_bitstream(self, codes, orig_T):
        n_stages, B, T_lat = codes.shape
        xq = torch.zeros((B, T_lat, self.dim), device=codes.device, dtype=torch.float32)
        for j in range(n_stages):
            Pj = self.P_sub[j]
            mu_j = self.stage_mean[j].view(1, 1, self.D_sub)
            sc_j = self.stage_scale[j].view(1, 1, self.D_sub)
            comp = self.qs[j].compile_dict()
            uq = self.qs[j].decode(codes[j].long(), comp)
            xq = xq + torch.matmul(uq * sc_j + mu_j, Pj.T)
        mel_q = self.haar200_to_mel(xq, target_T=orig_T)
        r_idx = min(range(len(RATES)), key=lambda i: abs(RATES[i] - n_stages))
        return self.refine_mel(mel_q, r_idx)


class RAQStudio24kPipeline:
    """End-to-end 24kHz WAV <-> .raq binary bitstream codec."""
    def __init__(self, ckpt_path=None, device=None):
        self.dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if ckpt_path is None:
            ckpt_path = Path(__file__).parent / 'checkpoints' / 'raq_haar200d_24k_32s.pt'
        self.vocos = Vocos.from_pretrained('charactr/vocos-mel-24khz').to(self.dev).eval()
        self.model = DirectHaar200DRAQCodec().to(self.dev).eval()
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        self.model.load_state_dict(ck['model'], strict=True)
        if 'vocos_gen' in ck:
            self.vocos.load_state_dict(ck['vocos_gen'], strict=True)

    @torch.no_grad()
    def compress_file(self, wav_in, raq_out, kbps=12.0, recon_out=None, use_v3=True):
        n_stages = KBPS_TO_STAGES[kbps]
        wav, _ = librosa.load(wav_in, sr=SR, mono=True)
        rms = float(np.sqrt(np.mean(wav ** 2)))
        wt = torch.from_numpy(wav).float().unsqueeze(0).to(self.dev)
        mel = self.vocos.feature_extractor(wt).clamp(-12.0, 6.0)
        codes, orig_T = self.model.encode_bitstream(mel, n_stages=n_stages, use_v3_cavity=use_v3)
        arr = codes[:, 0, :].cpu().numpy().astype(np.uint8)  # [n_stages, T_lat]
        header = struct.pack('<4sBHIf', MAGIC, n_stages, arr.shape[1], orig_T, rms)
        Path(raq_out).write_bytes(header + arr.tobytes())
        if recon_out is not None:
            self.decompress_file(raq_out, recon_out)
        return Path(raq_out).stat().st_size

    @torch.no_grad()
    def decompress_file(self, raq_in, wav_out):
        raw = Path(raq_in).read_bytes()
        magic, n_stages, t_lat, orig_T, rms = struct.unpack('<4sBHIf', raw[:15])
        assert magic == MAGIC, f'Invalid .raq file magic: {magic}'
        arr = np.frombuffer(raw[15:], dtype=np.uint8).reshape(n_stages, 1, t_lat)
        codes = torch.from_numpy(arr.copy()).to(self.dev)
        mel_hat = self.model.decode_bitstream(codes, orig_T=orig_T)
        w = self.vocos.decode(mel_hat)[0].cpu().numpy()
        w = w * (rms / (float(np.sqrt(np.mean(w ** 2))) + 1e-8))
        pk = float(np.max(np.abs(w))) + 1e-8
        if pk > 0.98:
            w = w * (0.98 / pk)
        sf.write(wav_out, w, SR)
        return w


def main():
    p = argparse.ArgumentParser(description='RAQ Studio 24kHz Neural Audio Codec')
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compress')
    c.add_argument('input_wav')
    c.add_argument('output_raq')
    c.add_argument('--kbps', type=float, default=12.0, choices=[1.5, 3.0, 6.0, 12.0])
    c.add_argument('--recon', default=None, help='Optional reconstructed WAV path')
    c.add_argument('--ckpt', default=None)

    d = sub.add_parser('decompress')
    d.add_argument('input_raq')
    d.add_argument('output_wav')
    d.add_argument('--ckpt', default=None)

    args = p.parse_args()
    pipe = RAQStudio24kPipeline(ckpt_path=args.ckpt)
    if args.cmd == 'compress':
        n_bytes = pipe.compress_file(args.input_wav, args.output_raq, kbps=args.kbps, recon_out=args.recon)
        print(f'[RAQ] Compressed {args.input_wav} -> {args.output_raq} ({n_bytes} bytes @ {args.kbps} kbps)')
    else:
        pipe.decompress_file(args.input_raq, args.output_wav)
        print(f'[RAQ] Decompressed {args.input_raq} -> {args.output_wav}')


if __name__ == '__main__':
    main()
