# ssm_switching_multiasset.py
# 关键模型训练部分 （多 horizon y 版本）

import math, os, argparse, itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

try:
    import utils.config as config
    FEATURE_NAMES = config.dataset["features_name"]
except Exception:
    FEATURE_NAMES = None

# 使用系统默认的英文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False

# ========= 多 horizon y 配置 =========
# 未来 1 / 5 / 10 / 20 天平均收益
Y_HORIZONS = [1, 5, 10, 20]
Y_WEIGHTS = [0.5, 0.2, 0.2, 0.1]


# ---------------- Utils ----------------

def build_X_and_multiY(df, feat_cols, window=240, horizons=None):
    """
    从原始 df 中构造:
      X_all:   (T, D)  因果归一化特征
      Y_all:   (T, M)  多个 horizon 的未来平均 log-return (与 horizons 一一对应)
      idx_all: DatetimeIndex
    注：y_t^{(h)} = (1/h) * log(adjopen_{t+h} / adjopen_t)
    """
    if horizons is None:
        horizons = Y_HORIZONS

    X = df[feat_cols].copy()
    price_all = df["adjopen"].copy()
    m = X.rolling(window, min_periods=1).mean().shift(1)
    s = X.rolling(window, min_periods=1).std(ddof=0).shift(1) + 1e-8
    m = m.ffill().fillna(0.0)
    s = s.ffill().fillna(1.0)
    Xn = (X - m) / s
    idx = Xn.dropna().index
    Xn = Xn.loc[idx]

    y_dict = {}
    for h in horizons:
        y_h = (np.log(df["adjopen"].shift(-h) / df["adjopen"]) / h).loc[idx]
        y_dict[h] = y_h

    Y_df = pd.DataFrame({f"h{h}": y_dict[h] for h in horizons}, index=idx)
    Y_df = Y_df.dropna()

    idx_final = Y_df.index
    Xn = Xn.loc[idx_final]

    X_all = Xn.values.astype(np.float32)
    Y_all = Y_df.values.astype(np.float32)

    price_all = price_all.loc[idx_final]
    return X_all, Y_all, idx_final, price_all.values.astype(np.float32)


class MultiAssetWindows(Dataset):
    """
    all_X, all_y: list，长度 = num_assets
    每条样本 = (X_seq, y_seq, asset_id)
    当数据长度小于 seq_len 时，直接返回整个数据集
    """

    def __init__(self, all_X, all_y, seq_len, stride=1):
        assert len(all_X) == len(all_y)
        self.seq_len = seq_len
        self.stride = stride
        self.X_list = [torch.tensor(X, dtype=torch.float32) for X in all_X]
        self.y_list = [torch.tensor(y, dtype=torch.float32) for y in all_y]

        self.samples = []  # (asset_id, start_idx)
        for a, y_a in enumerate(self.y_list):
            N = len(y_a)
            s = 0
            if N < seq_len:
                self.samples.append((a, 0))
            else:
                while s + seq_len <= N:
                    self.samples.append((a, s))
                    s += stride

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        a, s = self.samples[i]
        X_a, y_a = self.X_list[a], self.y_list[a]

        # 计算实际要取的长度
        actual_len = min(self.seq_len, len(X_a) - s)

        # 截取序列
        X_seq = X_a[s:s + actual_len]
        y_seq = y_a[s:s + actual_len]

        return X_seq, y_seq, a


# ===== S 正则：拉开 bull/bear 分布 =====

def effect_size_seq_sum(mu, sigma, eps=1e-6):
    """
    K=2 时的简单 effect size 正则：
      S_t = (mu_0 - mu_1) / sqrt(s0^2 + s1^2)
      对时间求和，再对 batch 取平均。
    mu, sigma: (B,T,K)
    """
    if mu.shape[-1] < 2:
        return torch.tensor(0.0, device=mu.device)

    mu0, mu1 = mu[..., 0], mu[..., 1]
    s0, s1 = sigma[..., 0], sigma[..., 1]
    denom = torch.sqrt(s0.pow(2) + s1.pow(2) + eps)
    S_bt = (mu0 - mu1) / denom    # (B,T)
    S_b = S_bt.sum(dim=1)         # (B,)
    return S_b.mean()


# ---------------- Switching SSM 模型 ----------------

class SwitchingSSM(nn.Module):
    """
    多资产输入驱动的 Switching SSM（对称 K 个 regime）：
      h_t = GRU([x_t, e_asset], h_{t-1})
      s_t ~ p(s_t | s_{t-1}, h_{t-1}, x_t, e_asset)
      y_t^{(m)} | (s_t, h_t) ~ N(μ_{t,s_t}^{(m)}, σ_{t,s_t}^{(m)2})

    多个 horizon 的 y 一起参与似然：
      log p({y^{(m)}_t}_m | s_t,h_t) ≈ Σ_m w_m log p(y^{(m)}_t | s_t,h_t)
    """

    def __init__(self, x_dim, h_dim=32, K=2,
                 num_assets=1,
                 asset_emb_dim=8,
                 kappa_sticky=2.0,
                 num_y_heads=None,
                 y_weights=None):
        super().__init__()
        self.K = K
        self.h_dim = h_dim
        self.x_dim = x_dim
        self.num_assets = num_assets

        # 多个 horizon 的 head 数
        if num_y_heads is None:
            num_y_heads = len(Y_HORIZONS)
        self.num_y_heads = num_y_heads

        # 各 head 权重
        if y_weights is None:
            self.y_weights = [1.0 / num_y_heads] * num_y_heads
        else:
            assert len(y_weights) == num_y_heads
            self.y_weights = list(map(float, y_weights))

        # 资产 embedding
        self.asset_emb = nn.Embedding(num_assets, asset_emb_dim)

        # h_t = GRU([x_t, e_asset])
        self.gru = nn.GRU(
            input_size=x_dim + asset_emb_dim,
            hidden_size=h_dim,
            batch_first=True
        )

        # 多 head 发射: 每个 horizon 一套 μ/σ
        self.emis_mu = nn.ModuleList(
            [nn.Linear(h_dim, K) for _ in range(self.num_y_heads)]
        )
        self.emis_rho = nn.ModuleList(
            [nn.Linear(h_dim, K) for _ in range(self.num_y_heads)]
        )

        # 初始分布和“基线”转移偏置
        self.logpi0 = nn.Parameter(torch.zeros(K))        # (K,)
        self.trans_bias = nn.Parameter(torch.zeros(K, K)) # (K,K)

        # 输入驱动转移网络：[h_{t-1}, x_t, e_asset] -> K*K logits
        self.trans_net = nn.Sequential(
            nn.Linear(h_dim + x_dim + asset_emb_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, K * K)
        )

        self.softplus = nn.Softplus()
        self.kappa_sticky = kappa_sticky

        # 轻微的“保持”先验（对称）
        with torch.no_grad():
            base = 0.2 * torch.eye(K) + 0.8 * (torch.ones(K, K) / K)
            self.trans_bias.data.copy_(base.log())

    def _emission_loglik(self, y, mu, sigma):
        """
        单一 horizon 的高斯 loglik:
          y:   (B,T) or (B,T,1)
          mu:  (B,T,K)
          sigma:(B,T,K)
        返回 (B,T,K)
        """
        if y.dim() == 2:
            y = y.unsqueeze(-1)
        ll = -0.5 * (math.log(2 * math.pi)
                     + 2 * torch.log(sigma)
                     + ((y - mu) / sigma) ** 2)
        return ll

    def forward_backward_tv(self, log_emiss, logpi0, logA_t):
        """
        时间变转移的 Forward-Backward（log-space）
        log_emiss: (B,T,K)
        logpi0:    (K,)
        logA_t:    (B,T-1,K,K)
        """
        B, T, K = log_emiss.shape
        logpi0 = logpi0.log_softmax(dim=-1)  # (K,)

        # ---- forward ----
        alpha_list = []
        a0 = logpi0.view(1, 1, K).expand(B, 1, K) + log_emiss[:, :1, :]  # (B,1,K)
        alpha_list.append(a0)
        for t in range(1, T):
            logA = logA_t[:, t - 1, :, :]  # (B,K,K)
            prev = alpha_list[-1].transpose(-1, -2)  # (B,K,1)
            trans = prev + logA  # (B,K,K)
            at = torch.logsumexp(trans, dim=1)  # (B,K)
            at = at.unsqueeze(1) + log_emiss[:, t:t + 1, :]
            alpha_list.append(at)

        alpha = torch.cat(alpha_list, dim=1)  # (B,T,K)
        logpy = torch.logsumexp(alpha[:, -1, :], dim=-1)  # (B,)

        # ---- backward ----
        beta_list = [torch.zeros(B, 1, K, device=log_emiss.device)]
        for t in range(T - 2, -1, -1):
            logA = logA_t[:, t, :, :]         # (B,K,K)
            le = log_emiss[:, t + 1:t + 2, :] # (B,1,K)
            bp = beta_list[-1]                # (B,1,K)
            tmp = logA + le + bp              # (B,K,K)
            bt = torch.logsumexp(tmp, dim=2).unsqueeze(1)  # (B,1,K)
            beta_list.append(bt)

        beta_list = list(reversed(beta_list))
        beta = torch.cat(beta_list, dim=1)  # (B,T,K)

        # ---- gamma ----
        gamma_log = alpha + beta
        gamma_log = gamma_log - torch.logsumexp(gamma_log, dim=-1, keepdim=True)
        gamma = torch.exp(gamma_log)  # (B,T,K)

        # ---- xi (vectorized) ----
        if T > 1:
            a = alpha[:, :-1, :]        # (B,T-1,K)
            b = beta[:, 1:, :]          # (B,T-1,K)
            e = log_emiss[:, 1:, :]     # (B,T-1,K)
            pair = a.unsqueeze(-1) + logA_t + (e + b).unsqueeze(2)  # (B,T-1,K,K)
            z = torch.logsumexp(torch.logsumexp(pair, dim=2), dim=2)  # (B,T-1)
            xi = torch.exp(pair - z.unsqueeze(-1).unsqueeze(-1))
        else:
            xi = torch.zeros(B, 0, K, K, device=log_emiss.device)

        return gamma, xi, logpy

    def forward(self, X, y, asset_id):
        """
        X:        (B,T,x_dim)
        y:        (B,T,M) 或旧版 (B,T) / (B,T,1)
        asset_id: (B,)
        Returns:
          nll:   scalar (平均负对数似然)
          gamma: (B,T,K)
          xi:    (B,T-1,K,K)
          mu:    (B,T,K)   # horizon=Y_HORIZONS[0] 的 μ（默认 1 日）
          sigma: (B,T,K)
        """
        B, T, _ = X.shape
        device = X.device

        e = self.asset_emb(asset_id)  # (B,E)

        e_seq = e.unsqueeze(1).expand(B, T, e.shape[-1])          # (B,T,E)
        inp_seq = torch.cat([X, e_seq], dim=-1).contiguous()      # (B,T,x_dim+E)
        h0 = torch.zeros(1, B, self.h_dim, device=device)         # (1,B,H)
        h, _ = self.gru(inp_seq, h0)                              # (B,T,H)

        if y.dim() == 2:
            y = y.unsqueeze(-1)    # (B,T,1)
        _, _, M = y.shape
        assert M == self.num_y_heads, f"y.shape[2]={M}, num_y_heads={self.num_y_heads}"

        log_emiss = 0.0
        mu_h1 = None
        sigma_h1 = None

        for m_idx in range(self.num_y_heads):
            y_m = y[:, :, m_idx]            # (B,T)
            mu_m = self.emis_mu[m_idx](h)   # (B,T,K)
            sigma_m = self.softplus(self.emis_rho[m_idx](h)) + 1e-4  # (B,T,K)

            log_emiss_m = self._emission_loglik(y_m, mu_m, sigma_m)  # (B,T,K)
            w_m = float(self.y_weights[m_idx])
            log_emiss = log_emiss + w_m * log_emiss_m

            if m_idx == 0:
                mu_h1, sigma_h1 = mu_m, sigma_m

        mu = mu_h1
        sigma = sigma_h1

        if T > 1:
            e_rep = e.unsqueeze(1).expand(B, T - 1, e.shape[-1])  # (B,T-1,E)
            hx = torch.cat([h[:, :-1, :], X[:, 1:, :], e_rep], dim=-1)  # (B,T-1,H+D+E)
            base = self.trans_net(hx).view(B, T - 1, self.K, self.K)
            base = base + self.trans_bias.view(1, 1, self.K, self.K)

            I = torch.eye(self.K, device=device).view(1, 1, self.K, self.K)
            base = base + self.kappa_sticky * I

            logA_t = torch.log_softmax(base, dim=-1)  # (B,T-1,K,K)
            gamma, xi, logpy = self.forward_backward_tv(log_emiss, self.logpi0, logA_t)
        else:
            logpi0 = self.logpi0.log_softmax(dim=-1)
            alpha = logpi0.view(1, 1, self.K) + log_emiss
            logpy = torch.logsumexp(alpha[:, 0, :], dim=-1)
            gamma_log = alpha - torch.logsumexp(alpha, dim=-1, keepdim=True)
            gamma = torch.exp(gamma_log)
            xi = torch.zeros(B, 0, self.K, self.K, device=device)

        nll = -logpy.mean()
        return nll, gamma, xi, mu, sigma

    def print_model_params(self):
        with torch.no_grad():
            A0 = self.trans_bias.log_softmax(dim=-1).exp().cpu().numpy()
            pi0 = self.logpi0.log_softmax(dim=-1).exp().cpu().numpy()
            print("\n===== Model Parameters (Multi-asset, symmetric) =====")
            print("Base transition matrix A0 (no input, rows=from, cols=to):")
            print(np.round(A0, 4))
            print("Initial distribution π0:")
            print(np.round(pi0, 4))


# ---------------- 训练 / 验证 Loop ----------------

def train_loop(model, loader, opt, device, lambda_switch=0.0):
    """
    loss = NLL - 0.01 * effect_size + lambda_switch * SwitchCost(目前未加)
    """
    model.train()
    total, ns = 0.0, 0
    for X, y, asset_id in loader:
        X = X.to(device)
        y = y.to(device)
        asset_id = asset_id.to(device)

        nll, gamma, xi, mu, sigma = model(X, y, asset_id)
        S_sum = effect_size_seq_sum(mu, sigma)
        loss = nll - 0.01 * S_sum

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item()
        ns += 1
    return total / max(ns, 1)


@torch.no_grad()
def eval_loop(model, loader, device):
    model.eval()
    total, ns = 0.0, 0
    for X, y, asset_id in loader:
        X = X.to(device)
        y = y.to(device)
        asset_id = asset_id.to(device)
        nll, gamma, xi, mu, sigma = model(X, y, asset_id)
        S_sum = effect_size_seq_sum(mu, sigma)
        loss = nll - 0.01 * S_sum
        total += loss.item()
        ns += 1
    return total / max(ns, 1)


# ---------------- 推断整段 gamma ----------------

@torch.no_grad()
def infer_full_gamma_asset(model, X_np, Y_np, asset_id, device):
    """
    对某个资产的完整序列推断 gamma/mu/sigma（batch=1）
    Y_np: (T,M) 多 horizon 的 y
    """
    X = torch.tensor(X_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,T,D)
    Y = torch.tensor(Y_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,T,M)
    a = torch.tensor([asset_id], dtype=torch.long, device=device)
    _, gamma, _, mu, sigma = model(X, Y, a)
    return (
        gamma.squeeze(0).cpu().numpy(),  # (T,K)
        mu.squeeze(0).cpu().numpy(),     # (T,K)
        sigma.squeeze(0).cpu().numpy(),  # (T,K)
    )


# ---------------- Bull/Bear 映射 ----------------

def compute_regime_ret_stats(y, gamma):
    """
    y:      (T,)  实际收益（单 horizon，一般是未来 1 日）
    gamma:  (T,K) 后验 P(s_t = k | y_1:T)
    返回: list[(mean_ret_k, std_ret_k)]
    """
    T, K = gamma.shape
    stats = []
    for k in range(K):
        w = gamma[:, k]
        w = w / (w.sum() + 1e-12)
        mean_k = float(np.sum(w * y))
        var_k = float(np.sum(w * (y - mean_k) ** 2))
        std_k = math.sqrt(max(var_k, 1e-12))
        stats.append((mean_k, std_k))
    return stats


def pick_bull_bear_from_stats(stats):
    """
    根据每个 regime 的 (mean,std)，挑选 bull/bear:
      score_k = mean_k / std_k
      score 越大越偏多头，越小越偏空头
    返回:
      bull_id, bear_id, means, stds, scores
    """
    K = len(stats)
    means = np.array([m for (m, s) in stats])
    stds = np.array([s for (m, s) in stats])
    scores = means / (stds + 1e-12)

    bull_id = int(scores.argmax())
    bear_id = int(scores.argmin())
    return bull_id, bear_id, means, stds, scores


def remap_regimes(labels, bull_id, bear_id):
    """
    将原始 label 映射到:
      0 -> bull_id,
      1 -> bear_id,
      其他保持原有次序排在后面
    """
    labels = np.asarray(labels)
    out = np.full_like(labels, -1)
    out[labels == bull_id] = 0
    out[labels == bear_id] = 1
    cur = 2
    for k in range(labels.max() + 1):
        if k in (bull_id, bear_id):
            continue
        out[labels == k] = cur
        cur += 1
    return out


def reorder_by_bull_bear(mu, sigma, gamma, bull, bear):
    """
    将 (T,K) 的 mu/sigma/gamma 列重新排列，使得:
      新 index 0 = bull, 1 = bear
    """
    order = [bull, bear] + [k for k in range(mu.shape[1]) if k not in (bull, bear)]
    mu_new = mu[:, order]
    sigma_new = sigma[:, order]
    gamma_new = gamma[:, order]
    return mu_new, sigma_new, gamma_new


# ---------------- Online Inference ----------------

@torch.no_grad()
def online_predict_regime_multi(model: SwitchingSSM,
                                x_t: np.ndarray,
                                asset_id: int,
                                h_prev: torch.Tensor,
                                alpha_prev: torch.Tensor | None,
                                device: torch.device):
    """
    单步预测先验：alpha_prior(s_t) = Σ_{s_{t-1}} alpha_prev(s_{t-1}) * A_{t-1}(s_{t-1}->s_t)
    只使用 x_t、h_{t-1} 和 asset embedding，不看未来 y。
    返回:
      h_t:           (1,H)
      alpha_prior:   (1,K)
      mu, sigma:     (K,), (K,) horizon=1 的发射参数
      regime_prior:  (K,)
    """
    m = model
    dev = device
    K = m.K

    # x: (1, D)
    x = torch.tensor(x_t, dtype=torch.float32, device=dev).view(1, -1)
    a = torch.tensor([asset_id], dtype=torch.long, device=dev)  # (1,)

    # 资产 embedding: (1, E)
    e = m.asset_emb(a)

    # 若无上一时刻 alpha，则用稳态分布初始化
    if alpha_prev is None:
        alpha_prev = m.logpi0.log_softmax(dim=-1).view(1, K)  # (1,K)

    # 由 (h_{t-1}, x_t, e) 生成当期转移矩阵
    hx = torch.cat([h_prev, x, e], dim=-1)                     # (1, H + D + E)
    base = m.trans_net(hx).view(1, K, K) + m.trans_bias.view(1, K, K)
    base = base + m.kappa_sticky * torch.eye(K, device=dev).view(1, K, K)
    logA = torch.log_softmax(base, dim=-1)                     # (1, K, K)

    # 先验 alpha_t|t-1
    alpha_prior = torch.logsumexp(alpha_prev.unsqueeze(-1) + logA, dim=1)  # (1,K)

    # GRU 流式递推 h_t，使用 seq_len=1 的输入
    inp1 = torch.cat([x, e], dim=-1).unsqueeze(1)              # (1,1,D+E)
    h0 = h_prev.unsqueeze(0)                                   # (1,1,H)
    _, h_new = m.gru(inp1, h0)                                 # h_new: (1,1,H)
    h_t = h_new[0]                                             # (1,H)

    # 发射参数：使用 horizon=1 对应 head（索引 0）
    mu = m.emis_mu[0](h_t).squeeze(0).cpu().numpy()                          # (K,)
    sigma = (m.softplus(m.emis_rho[0](h_t)) + 1e-4).squeeze(0).cpu().numpy() # (K,)

    return {
        "h_t": h_t,
        "alpha_prior": alpha_prior,
        "mu": mu,
        "sigma": sigma,
        "regime_prior": torch.softmax(alpha_prior, dim=-1).squeeze(0).cpu().numpy(),
    }

@torch.no_grad()
def online_update_with_y(model: SwitchingSSM,
                         y_t,
                         h_t: torch.Tensor,
                         alpha_prior: torch.Tensor):
    """
    用当期观测 y_t 对先验 alpha 做 Bayes 更新，得到后验 alpha_post。
    - y_t 可以是标量（只用 horizon=1），也可以是一维向量（多 horizon）。
    - posterior 的更新使用多 horizon 的加权 log-likelihood。
    """
    m = model
    dev = next(m.parameters()).device

    # 统一成 1D np.array 或标量
    if isinstance(y_t, (float, int, np.floating)):
        y_arr = np.array([float(y_t)], dtype=float)   # 只用第一个 head
    else:
        y_arr = np.asarray(y_t, dtype=float).ravel()  # (M,)

    log_emiss_total = 0.0

    # 遍历每个 horizon 的发射头
    for m_idx in range(m.num_y_heads):
        if m_idx >= len(y_arr):
            break
        y_val = float(y_arr[m_idx])

        mu_m = m.emis_mu[m_idx](h_t)                         # (1,K)
        sigma_m = m.softplus(m.emis_rho[m_idx](h_t)) + 1e-4  # (1,K)

        # 把 y_val broadcast 到 (1,K)
        y_tensor = torch.full_like(mu_m, y_val, device=dev)  # (1,K)

        log_emiss_m = -0.5 * (
            math.log(2 * math.pi)
            + 2 * torch.log(sigma_m)
            + ((y_tensor - mu_m) / sigma_m) ** 2
        )                                                   # (1,K)

        w_m = float(m.y_weights[m_idx]) if hasattr(m, "y_weights") else 1.0
        log_emiss_total = log_emiss_total + w_m * log_emiss_m

    a_post = alpha_prior + log_emiss_total                  # (1,K)
    gamma_t = torch.softmax(a_post, dim=-1).squeeze(0).cpu().numpy()  # (K,)
    return a_post, gamma_t



@torch.no_grad()
def infer_online_gamma_multi(model: SwitchingSSM,
                             X_np: np.ndarray,
                             y_np: np.ndarray,
                             asset_id: int,
                             device: torch.device,
                             bull_bear=None,
                             return_mu_sigma=False):
    """
    纯在线过滤版本：
      - t 从前往后；每步先用 x_t+h_{t-1} 得到先验，再用 y_t 更新得到后验（gamma_t）
      - 不看 t+1..T 的任何观测，避免未来泄露
    返回:
      gamma_online: (T,K)
      labels:       (T,)
    """
    dev = device
    K = model.K
    T, D = X_np.shape
    h_prev = torch.zeros(1, model.h_dim, device=dev)
    alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)

    gamma_list, mu_list, sig_list = [], [], []
    for t in range(T):
        step = online_predict_regime_multi(model, X_np[t], asset_id, h_prev, alpha_prev, dev)
        h_t, a_pr = step["h_t"], step["alpha_prior"]

        # 支持 y_np 为 1D (T,) 或 2D (T,M)
        y_t = y_np[t]
        if np.ndim(y_t) == 0:
            y_in = float(y_t)
        else:
            y_in = np.asarray(y_t, dtype=float)

        a_post, regime_post = online_update_with_y(model, y_in, h_t, a_pr)

        gamma_list.append(regime_post)
        if return_mu_sigma:
            mu_list.append(step["mu"])  # horizon=1 的 (K,)
            sig_list.append(step["sigma"])

        h_prev, alpha_prev = h_t, a_post

    gamma_online = np.vstack(gamma_list)            # (T,K)
    labels = gamma_online.argmax(axis=1)            # (T,)

    if bull_bear is not None:
        bull_id, bear_id = bull_bear
        mapped = np.full_like(labels, -1)
        mapped[labels == bull_id] = 0
        mapped[labels == bear_id] = 1
    else:
        mapped = labels

    if return_mu_sigma:
        mu_all = np.vstack(mu_list)
        sig_all = np.vstack(sig_list)
        return gamma_online, mapped, mu_all, sig_all
    else:
        return gamma_online, mapped


# ---------------- 画累计收益 + Regime 色块 ----------------

def plot_price_prior_post_regimes(
    dates,
    price,
    labels_prior01,
    labels_post01,
    title,
    outpath,
):
    """
    底图使用当天的后复权价格 adjopen。
    labels_*01: 0=牛, 1=熊
    """

    if len(price) == 0:
        return

    price = np.asarray(price, dtype=float)

    # 颜色区分：绿色(牛)、红色(熊)
    colors = {
        0: (0.1, 0.7, 0.1, 0.15),
        1: (0.9, 0.1, 0.1, 0.15),
    }

    def shade(ax, labs):
        if labs is None or len(labs) == 0:
            return
        cur = int(labs[0])
        start = 0
        for i in range(1, len(labs)):
            if int(labs[i]) != cur:
                if cur in colors:
                    ax.axvspan(dates[start], dates[i - 1],
                               color=colors[cur], linewidth=0)
                start = i
                cur = int(labs[i])
        if cur in colors:
            ax.axvspan(dates[start], dates[-1],
                       color=colors[cur], linewidth=0)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True
    )

    # 上：先验
    ax1.plot(dates, price, lw=1.3, color="black")
    shade(ax1, labels_prior01)
    ax1.set_title(title + " (Prior)")

    # 下：后验
    ax2.plot(dates, price, lw=1.3, color="black")
    shade(ax2, labels_post01)
    ax2.set_title(title + " (Posterior)")

    plt.tight_layout()
    if outpath is None:
        plt.show()
    else:
        plt.savefig(outpath, dpi=150)
        plt.close()


# ---------------- main: 读数据 + grid search + 训练 + 可视化 ----------------

def main(csv_paths,
         date_col="Date",
         feature_cols=FEATURE_NAMES,
         # 固定不搜索的超参数
         seq_len=256,
         K=2,
         lr=1e-3,
         batch_size=4096,
         epochs=10,
         # 要搜索的超参数的默认值
         stride=1,
         hidden_dim=32,
         asset_emb_dim=8,
         kappa_sticky=2.0,
         lambda_switch=1.0,
         # 其他
         out_dir="ssm_multi_outputs_K2",
         device_str="cuda",
         hyperparam_grid=None):

    train_start_date = config.train_start_date
    train_end_date = config.train_end_date
    val_start_date = getattr(config, "valid_start_date", config.valid_start_date)
    val_end_date = getattr(config, "valid_end_date", config.valid_end_date)
    test_start_date = config.test_start_date
    test_end_date = config.test_end_date

    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    num_assets = len(csv_paths)
    device = torch.device(device_str)
    os.makedirs(out_dir, exist_ok=True)


    all_X_tr, all_y_tr, all_idx_tr, all_price_tr = [], [], [], []
    all_X_va, all_y_va, all_idx_va, all_price_va = [], [], [], []
    all_X_te, all_y_te, all_idx_te, all_price_te = [], [], [], []
    asset_names = []

    # ---------- 1. 多资产读取 & 标准化 & 切 train/val/test ----------
    for a, csv_path in enumerate(csv_paths):
        df = pd.read_csv(csv_path, parse_dates=[date_col], index_col=date_col).sort_index()

        if feature_cols is None:
            feat_cols = [c for c in df.columns if c != "adjopen"]
        else:
            feat_cols = feature_cols
            # 2) 提取特征与 log-return 目标
            X_all, y_all, idx_all, price_all = build_X_and_multiY(
                df, feat_cols, window=config.outer_window
            )

            # 3) 根据 idx_all 切时间片
            mask_train = (idx_all >= train_start_date) & (idx_all <= train_end_date)
            mask_val = (idx_all >= val_start_date) & (idx_all <= val_end_date)
            mask_test = (idx_all >= test_start_date) & (idx_all <= test_end_date)

            X_tr, y_tr, idx_tr, price_tr = X_all[mask_train], y_all[mask_train], idx_all[mask_train], price_all[
                mask_train]
            X_va, y_va, idx_va, price_va = X_all[mask_val], y_all[mask_val], idx_all[mask_val], price_all[mask_val]
            X_te, y_te, idx_te, price_te = X_all[mask_test], y_all[mask_test], idx_all[mask_test], price_all[mask_test]

            # 5) 保存
            all_X_tr.append(X_tr)
            all_y_tr.append(y_tr)
            all_idx_tr.append(idx_tr)
            all_price_tr.append(price_tr)
            all_X_va.append(X_va)
            all_y_va.append(y_va)
            all_idx_va.append(idx_va)
            all_price_va.append(price_va)
            all_X_te.append(X_te)
            all_y_te.append(y_te)
            all_idx_te.append(idx_te)
            all_price_te.append(price_te)

            asset_names.append(os.path.basename(csv_path))

    # ---------- 2. 构造搜索空间（只含 4 个需要搜索的超参） ----------
    base_grid = {
        "hidden_dim": [hidden_dim],
        "asset_emb_dim": [asset_emb_dim],
        "kappa_sticky": [kappa_sticky],
        "lambda_switch": [lambda_switch],
    }

    if hyperparam_grid is not None:
        search_space = {}
        for k, v in base_grid.items():
            if k in hyperparam_grid:
                search_space[k] = hyperparam_grid[k]
            else:
                search_space[k] = v
        for k, v in hyperparam_grid.items():
            if k not in search_space:
                search_space[k] = v
    else:
        search_space = base_grid

    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]
    combos = [dict(zip(keys, vs)) for vs in itertools.product(*values)]

    print(f"[GridSearch] total combos = {len(combos)}")
    #
    # # ---------- 3. 对每个组合做一次多资产 joint 训练，取 val 上最优 ----------
    # best_val_nll = float("inf")
    # best_combo = None
    #
    # for hp in combos:
    #     print("\n[GridSearch] Try hyperparams:", hp)
    #
    #     model_hp = SwitchingSSM(
    #         x_dim=all_X_tr[0].shape[1],
    #         h_dim=int(hp["hidden_dim"]),
    #         K=K,
    #         num_assets=num_assets,
    #         asset_emb_dim=int(hp["asset_emb_dim"]),
    #         kappa_sticky=float(hp["kappa_sticky"]),
    #         num_y_heads=len(Y_HORIZONS),
    #         y_weights=Y_WEIGHTS,
    #     ).to(device)
    #
    #     opt_hp = torch.optim.Adam(model_hp.parameters(), lr=lr)
    #
    #     ds_tr = MultiAssetWindows(all_X_tr, all_y_tr, seq_len=seq_len, stride=stride)
    #     dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    #
    #     ds_va = MultiAssetWindows(all_X_va, all_y_va, seq_len=seq_len, stride=stride)
    #     dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False)
    #
    #     best_va_for_hp = float("inf")
    #     best_state_hp = None
    #
    #     for ep in range(1, epochs + 1):
    #         tr_loss = train_loop(model_hp, dl_tr, opt_hp, device,
    #                              lambda_switch=float(hp["lambda_switch"]))
    #         va_loss = eval_loop(model_hp, dl_va, device)
    #         if va_loss < best_va_for_hp:
    #             best_va_for_hp = va_loss
    #             best_state_hp = {k: v.detach().cpu().clone() for k, v in model_hp.state_dict().items()}
    #         print(f"[GridSearch] Epoch {ep:03d} | train {tr_loss:.6f} | valid {va_loss:.6f} | best_val_hp {best_va_for_hp:.6f}")
    #
    #     if best_va_for_hp < best_val_nll:
    #         best_val_nll = best_va_for_hp
    #         best_combo = hp
    #
    # if best_combo is None:
    #     raise RuntimeError("Grid search did not evaluate any hyperparameter combination.")
    # print(f"\n[GridSearch] Best hyperparams: {best_combo} with val NLL={best_val_nll:.6f}")
    for hp in combos:
        best_combo=hp


    # ---------- 4. 用 best_combo 重新训练模型，并保存 ----------
    best_path = os.path.join(out_dir, "best_multi.pth")

    hidden_dim_best = int(best_combo["hidden_dim"])
    asset_emb_best = int(best_combo["asset_emb_dim"])
    kappa_sticky_best = float(best_combo["kappa_sticky"])
    lambda_best = float(best_combo["lambda_switch"])

    model = SwitchingSSM(
        x_dim=all_X_tr[0].shape[1],
        h_dim=hidden_dim_best,
        K=K,
        num_assets=num_assets,
        asset_emb_dim=asset_emb_best,
        kappa_sticky=kappa_sticky_best,
        num_y_heads=len(Y_HORIZONS),
        y_weights=Y_WEIGHTS,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ds_tr_all = MultiAssetWindows(all_X_tr, all_y_tr, seq_len=seq_len, stride=stride)
    dl_tr_all = DataLoader(ds_tr_all, batch_size=batch_size, shuffle=True)

    ds_va_all = MultiAssetWindows(all_X_va, all_y_va, seq_len=seq_len, stride=stride)
    dl_va_all = DataLoader(ds_va_all, batch_size=batch_size, shuffle=False)

    best_val = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        tr_loss = train_loop(model, dl_tr_all, opt, device, lambda_switch=lambda_best)
        va_loss = eval_loop(model, dl_va_all, device)
        print(f"[FinalTrain] Epoch {ep:03d} | train {tr_loss:.6f} | valid {va_loss:.6f}")
        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save(model.state_dict(), best_path)
    print(f"[Save] best model saved to {best_path}")

    model.print_model_params()

    # ---------- 5. 每个资产单独做 bull/bear 映射 & 在线过滤可视化 ----------
    for a, name in enumerate(asset_names):
        print(f"\n========== Asset [{a}] {name} ==========")
        X_tr_a, y_tr_a, idx_tr_a, price_tr_a = all_X_tr[a], all_y_tr[a], all_idx_tr[a], all_price_tr[a]
        X_va_a, y_va_a, idx_va_a, price_va_a = all_X_va[a], all_y_va[a], all_idx_va[a], all_price_va[a]
        X_te_a, y_te_a, idx_te_a, price_te_a = all_X_te[a], all_y_te[a], all_idx_te[a], all_price_te[a]

        if len(y_tr_a) == 0 or len(y_va_a) == 0:
                print(f"[Skip] Asset {name} has empty train/val after split.")
                continue

        # horizon=1 的真实收益
        y_tr_1d = y_tr_a[:, 0]
        y_va_1d = y_va_a[:, 0]
        y_te_1d = y_te_a[:, 0] if len(y_te_a) > 0 else y_te_a

        # 1) 训练段推断（原始 K 模式）
        gamma_tr_raw, mu_tr_raw, sig_tr_raw = infer_full_gamma_asset(model, X_tr_a, y_tr_a, a, device)
        labels_tr_raw = gamma_tr_raw.argmax(axis=1)

        # 2) 用训练段收益 + γ 做 regime 统计，并决定 bull/bear
        stats_tr = compute_regime_ret_stats(y_tr_1d, gamma_tr_raw)
        bull_id, bear_id, means_tr, stds_tr, scores_tr = pick_bull_bear_from_stats(stats_tr)

        print("[Train] regime return stats (before mapping):")
        for k, (m, s) in enumerate(stats_tr):
            print(f"  Regime {k}: mean_ret={m:.6f}, std_ret={s:.6f}, score(mean/std)={scores_tr[k]:.6f}")
        print(f"[Mapping for {name}] bull_id={bull_id}, bear_id={bear_id}")

        # 排序：0=牛,1=熊
        mu_tr, sig_tr, gamma_tr = reorder_by_bull_bear(mu_tr_raw, sig_tr_raw, gamma_tr_raw, bull_id, bear_id)
        labels_tr = remap_regimes(labels_tr_raw, bull_id, bear_id)

        # 3) 验证段用同一映射
        gamma_va_raw, mu_va_raw, sig_va_raw = infer_full_gamma_asset(model, X_va_a, y_va_a, a, device)
        labels_va_raw = gamma_va_raw.argmax(axis=1)
        mu_va, sig_va, gamma_va = reorder_by_bull_bear(mu_va_raw, sig_va_raw, gamma_va_raw, bull_id, bear_id)
        labels_va = remap_regimes(labels_va_raw, bull_id, bear_id)

        if len(y_te_a) > 0:
            gamma_te_raw, mu_te_raw, sig_te_raw = infer_full_gamma_asset(model, X_te_a, y_te_a, a, device)
            labels_te_raw = gamma_te_raw.argmax(axis=1)
            mu_te, sig_te, gamma_te = reorder_by_bull_bear(mu_te_raw, sig_te_raw, gamma_te_raw, bull_id, bear_id)
            labels_te = remap_regimes(labels_te_raw, bull_id, bear_id)
        else:
            gamma_te = mu_te = sig_te = labels_te = None

        # 4) 在线过滤（先验/后验）
        def infer_online_prior_post_labels(X_np, y_np):
            """给定单资产的特征 X_np、horizon=1 的收益 y_np，返回：
            - labels_prior_raw:  在线先验标签（只用 x,h 递推得到的 regime_prior 的 argmax）
            - labels_post_raw:   在线后验标签（先验再用 y_t 做一次贝叶斯更新后的 argmax）
            调用方式保持不变，但内部逻辑与训练时使用的 online 过滤保持一致。
            """
            T_local = len(y_np)
            if T_local == 0:
                return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

            K = model.K
            dev = device

            # 初始化 h_{0}, alpha_{0}
            h_prev = torch.zeros(1, model.h_dim, device=dev)                     # (1,H)
            alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)            # (1,K)

            labels_prior_raw = np.zeros(T_local, dtype=np.int64)
            labels_post_raw = np.zeros(T_local, dtype=np.int64)

            for t in range(T_local):
                # 先验：只使用 x_t, h_{t-1}, e_asset
                step = online_predict_regime_multi(
                    model=model,
                    x_t=X_np[t],
                    asset_id=a,
                    h_prev=h_prev,
                    alpha_prev=alpha_prev,
                    device=dev,
                )
                regime_prior = step["regime_prior"]               # (K,)
                labels_prior_raw[t] = int(np.argmax(regime_prior))

                # 后验：融合当前多尺度 y_t
                y_t = y_np[t]
                if np.ndim(y_t) == 0:
                    y_in = float(y_t)
                else:
                    y_in = np.asarray(y_t, dtype=float)

                a_post, regime_post = online_update_with_y(
                    model, y_in, step["h_t"], step["alpha_prior"]
                )
                labels_post_raw[t] = int(np.argmax(regime_post))

                # 递推
                h_prev, alpha_prev = step["h_t"], a_post

            return labels_prior_raw, labels_post_raw

        # 改为用多 horizon y：
        tr_prior_raw, tr_post_raw = infer_online_prior_post_labels(X_tr_a, y_tr_a)
        va_prior_raw, va_post_raw = infer_online_prior_post_labels(X_va_a, y_va_a)

        tr_prior = remap_regimes(tr_prior_raw, bull_id, bear_id)
        tr_post = remap_regimes(tr_post_raw, bull_id, bear_id)
        va_prior = remap_regimes(va_prior_raw, bull_id, bear_id)
        va_post = remap_regimes(va_post_raw, bull_id, bear_id)

        plot_price_prior_post_regimes(
            idx_tr_a, price_tr_a, tr_prior, tr_post,
            title=f"train_cum_ret - {name}",
            outpath=os.path.join(out_dir, f"{name}_train_prior_post_regimes.png"),
        )
        plot_price_prior_post_regimes(
            idx_va_a, price_va_a, va_prior, va_post,
            title=f"val_cum_ret - {name}",
            outpath=os.path.join(out_dir, f"{name}_val_prior_post_regimes.png"),
        )

        # 5) 真实收益统计（映射后 0=牛,1=熊）
        def print_real_ret_stats_mapped(y, labels, tag):
            for k, lab in [(0, "BULL"), (1, "BEAR")]:
                idx = (labels == k)
                if idx.any():
                    print(f"[{tag}] {lab}: count={idx.sum()} "
                          f"mean_ret={y[idx].mean():.6f} std_ret={y[idx].std(ddof=0):.6f}")
                else:
                    print(f"[{tag}] {lab}: count=0")

        print_real_ret_stats_mapped(y_tr_1d, labels_tr, "Train")
        print_real_ret_stats_mapped(y_va_1d, labels_va, "Val")
        if len(y_te_1d) > 0:
            print_real_ret_stats_mapped(y_te_1d, labels_te, "Test")

            # 6) 预测 μ/σ（γ 加权）的统计（映射后）
        print("[0=Bull,1=Bear] Predicted emission statistics (gamma-weighted)")

        def print_mu_sigma_stats(mu, sigma, gamma, tag):
            if mu is None or sigma is None or gamma is None:
                print(f"[{tag}] (no mu/sigma stats: empty sequence)")
                return
            K_local = mu.shape[1]
            for k in range(min(2, K_local)):
                w = gamma[:, k]
                w = w / (w.sum() + 1e-12)
                mu_mean = float(np.sum(mu[:, k] * w))
                sig_mean = float(np.sum(sigma[:, k] * w))
                lab = "BULL" if k == 0 else "BEAR"
                print(
                    f"[{tag}] Regime {k} ({lab}) -> "
                    f"mu_mean={mu_mean:.6f} sigma_mean={sig_mean:.6f}"
                )

        print_mu_sigma_stats(mu_tr, sig_tr, gamma_tr, "Train")
        print_mu_sigma_stats(mu_va, sig_va, gamma_va, "Val")
        if len(y_te_a) > 0:
            gamma_te_raw, mu_te_raw, sig_te_raw = infer_full_gamma_asset(
                model, X_te_a, y_te_a, a, device
            )
            labels_te_raw = gamma_te_raw.argmax(axis=1)

            # 用训练段的 bull/bear 映射（保持 regime 含义一致）
            mu_te, sig_te, gamma_te = reorder_by_bull_bear(
                mu_te_raw, sig_te_raw, gamma_te_raw, bull_id, bear_id
            )
            labels_te = remap_regimes(labels_te_raw, bull_id, bear_id)

            # --- Test: 在线先验/后验 ---
            te_prior_raw, te_post_raw = infer_online_prior_post_labels(
                X_te_a, y_te_a
            )
            te_prior = remap_regimes(te_prior_raw, bull_id, bear_id)
            te_post = remap_regimes(te_post_raw, bull_id, bear_id)

            # --- Test: 先验/后验 regime 图 + 累计收益底图 ---
            plot_price_prior_post_regimes(
                idx_te_a, price_te_a,
                te_prior, te_post,
                title=f"test_cum_ret - {name}",
                outpath=os.path.join(out_dir, f"{name}_test_prior_post_regimes.png"),
            )

            # --- Test: 真实收益统计（映射后 0=牛,1=熊）---
            print_real_ret_stats_mapped(y_te_a, labels_te, "Test")

            # --- Test: 预测 μ/σ 的 γ 加权统计 ---
            print_mu_sigma_stats(mu_te, sig_te, gamma_te, "Test")
        else:
            print(f"[Skip Test] {name}: test set empty")
        print("\n[Info] Global model parameters:")
        model.print_model_params()

if __name__ == "__main__":
    path = 'Dataset/沪深数据/feature'
    with open('utils/SH_pool.txt') as f:
        stocks = [os.path.join(path, line.strip() + '.csv') for line in f.readlines()]

    hyperparam_grid = {
        "hidden_dim": [16],
        "asset_emb_dim": [8],
        "kappa_sticky": [0.0],
        "lambda_switch": [0.3],
    }

    main(stocks, hyperparam_grid=hyperparam_grid)
