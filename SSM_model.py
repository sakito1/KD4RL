# ssm_switching_multiasset.py
# 关键模型训练部分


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
# ---------------- Utils ----------------

def causal_rolling_normalize(df, feat_cols, window=240):
    X = df[feat_cols].copy()
    m = X.rolling(window, min_periods=1).mean().shift(1)
    s = X.rolling(window, min_periods=1).std(ddof=0).shift(1) + 1e-8
    m = m.ffill().fillna(0.0)
    s = s.ffill().fillna(1.0)
    Xn = (X - m) / s
    idx = Xn.dropna().index
    Xn = Xn.loc[idx]
    # 预测 next-day：y_t = log(adjopen_{t+1}/adjopen_t)
    y = np.log(df["adjopen"].shift(-1) / df["adjopen"]).loc[idx].fillna(0.0)
    return Xn.values.astype(np.float32), y.values.astype(np.float32), idx

class MultiAssetWindows(Dataset):
    """
    all_X, all_y: list，长度 = num_assets
    每条样本 = (X_seq, y_seq, asset_id)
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
            while s + seq_len <= N:
                self.samples.append((a, s))
                s += stride

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        a, s = self.samples[i]
        X_a, y_a = self.X_list[a], self.y_list[a]
        X_seq = X_a[s:s+self.seq_len]
        y_seq = y_a[s:s+self.seq_len]
        return X_seq, y_seq, a

def logsumexp(a, dim=-1, keepdim=True):
    m, _ = torch.max(a, dim=dim, keepdim=True)
    return m + torch.log(torch.clamp(torch.sum(torch.exp(a - m), dim=dim, keepdim=True), min=1e-30))

# ---------------- Core: Switching SSM（多资产，对称） ----------------

class SwitchingSSM(nn.Module):
    """
    多资产输入驱动的 Switching SSM（对称 K 个 regime）：
      h_t = GRUCell([x_t, e_asset], h_{t-1})
      s_t ~ p(s_t | s_{t-1}, h_{t-1}, x_t, e_asset)
      y_t | (s_t, h_t) ~ N(mu_{t,s_t}, sigma_{t,s_t}^2)

    训练时对各个 regime 完全对称，
    训练完后再按每个资产自己的收益 + γ 做 bull/bear 映射。
    """
    def __init__(self, x_dim, h_dim=32, K=2,
                 num_assets=1,
                 asset_emb_dim=8,
                 kappa_sticky=2.0):
        super().__init__()
        self.K = K
        self.h_dim = h_dim
        self.x_dim = x_dim
        self.num_assets = num_assets

        # 资产 embedding
        self.asset_emb = nn.Embedding(num_assets, asset_emb_dim)

        # h_t = GRUCell([x_t, e_asset], h_{t-1})
        self.gru_cell = nn.GRUCell(input_size=x_dim + asset_emb_dim,
                                   hidden_size=h_dim)

        # 对称的发射层：每个 regime 各有一套 μ、σ
        self.emis_mu = nn.Linear(h_dim, K)      # (B,T,K)
        self.emis_rho = nn.Linear(h_dim, K)     # (B,T,K) -> softplus -> σ

        # 初始分布和“基线”转移偏置
        self.logpi0 = nn.Parameter(torch.zeros(K))      # (K,)
        self.trans_bias = nn.Parameter(torch.zeros(K, K))  # (K,K)

        # 输入驱动转移网络：[h_{t-1}, x_t, e_asset] -> K*K logits
        self.trans_net = nn.Sequential(
            nn.Linear(h_dim + x_dim + asset_emb_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, K*K)
        )

        self.softplus = nn.Softplus()
        self.kappa_sticky = kappa_sticky

        # 轻微的“保持”先验（对称）
        with torch.no_grad():
            base = 0.5*torch.eye(K) + 0.5*(torch.ones(K,K)/K)
            self.trans_bias.data.copy_(base.log())

    def _emission_loglik(self, y, mu, sigma):
        # y: (B,T) or (B,T,1); mu/sigma: (B,T,K)
        y = y.unsqueeze(-1) if y.dim()==2 else y  # (B,T,1)
        ll = -0.5*(math.log(2*math.pi) + 2*torch.log(sigma) + ((y - mu)/sigma)**2)
        return ll  # (B,T,K)

    def forward_backward_tv(self, log_emiss, logpi0, logA_t):
        """
        时间变转移的 Forward-Backward（log-space）
        log_emiss: (B,T,K)
        logpi0:    (K,)
        logA_t:    (B,T-1,K,K)  t=1..T-1 存的是 p(s_t -> s_{t+1})
        """
        B,T,K = log_emiss.shape
        logpi0 = logpi0.log_softmax(dim=-1)  # (K,)

        # ---- forward ----
        alpha = []
        a0 = logpi0.view(1,1,K).expand(B,1,K) + log_emiss[:, :1, :]   # (B,1,K)
        alpha.append(a0)
        for t in range(1, T):
            logA = logA_t[:, t-1, :, :]               # (B,K,K)
            prev = alpha[-1].transpose(-1, -2)        # (B,K,1)
            trans = prev + logA                       # (B,K,K)
            at = torch.logsumexp(trans, dim=1)        # (B,K)
            at = at.unsqueeze(1) + log_emiss[:, t:t+1, :]
            alpha.append(at)
        alpha = torch.cat(alpha, dim=1)               # (B,T,K)
        logpy = torch.logsumexp(alpha[:, -1, :], dim=-1)  # (B,)

        # ---- backward ----
        beta = [torch.zeros(B,1,K, device=log_emiss.device)]
        for t in range(T-2, -1, -1):
            logA = logA_t[:, t, :, :]                 # (B,K,K)
            le  = log_emiss[:, t+1:t+2, :]            # (B,1,K)
            bp  = beta[-1]                            # (B,1,K)
            tmp = logA + le + bp                      # (B,K,K)
            bt  = torch.logsumexp(tmp, dim=2).unsqueeze(1)  # (B,1,K)
            beta.append(bt)
        beta = list(reversed(beta))
        beta = torch.cat(beta, dim=1)                 # (B,T,K)

        # ---- gamma ----
        gamma_log = alpha + beta
        gamma_log = gamma_log - logsumexp(gamma_log, dim=-1, keepdim=True)
        gamma = torch.exp(gamma_log)                  # (B,T,K)

        # ---- xi ----
        xi_list = []
        for t in range(T-1):
            logA = logA_t[:, t, :, :]                 # (B,K,K)
            a = alpha[:, t:t+1, :]                    # (B,1,Kj)
            b = beta[:, t+1:t+2, :]                   # (B,1,Kk)
            e = log_emiss[:, t+1:t+2, :]              # (B,1,Kk)
            pair = a.transpose(-1,-2) + logA + e + b  # (B,Kj,Kk)
            z = logsumexp(logsumexp(pair, dim=1), dim=-1, keepdim=True)  # (B,1,1)
            xi_t = torch.exp(pair - z)
            xi_list.append(xi_t)
        xi = torch.stack(xi_list, dim=1) if T>1 else torch.zeros(B,0,K,K, device=log_emiss.device)
        return gamma, xi, logpy

    def forward(self, X, y, asset_id):
        """
        X:        (B,T,x_dim)
        y:        (B,T) or (B,T,1)
        asset_id: (B,)
        Returns:
          nll:   scalar (平均负对数似然)
          gamma: (B,T,K)
          xi:    (B,T-1,K,K)
          mu:    (B,T,K)
          sigma: (B,T,K)
        """
        B,T,_ = X.shape
        device = X.device

        # 资产 embedding
        e = self.asset_emb(asset_id)   # (B,E)

        # 展开 GRUCell 得到 h_t
        h_t = torch.zeros(B, self.h_dim, device=device)
        h_list = []
        for t in range(T):
            inp = torch.cat([X[:, t, :], e], dim=-1)   # (B, x_dim + E)
            h_t = self.gru_cell(inp, h_t)
            h_list.append(h_t)
        h = torch.stack(h_list, dim=1)                # (B,T,H)

        # 对称发射
        mu = self.emis_mu(h)                          # (B,T,K)
        sigma = self.softplus(self.emis_rho(h)) + 1e-4
        log_emiss = self._emission_loglik(y, mu, sigma)  # (B,T,K)

        if T > 1:
            # 输入驱动转移：用 (h_{t-1}, x_t, e_asset) 生成 A_t
            e_rep = e.unsqueeze(1).expand(B, T-1, e.shape[-1])  # (B,T-1,E)
            hx = torch.cat([h[:, :-1, :], X[:, 1:, :], e_rep], dim=-1)  # (B,T-1,H+D+E)
            base = self.trans_net(hx).view(B, T-1, self.K, self.K)      # (B,T-1,K,K)
            base = base + self.trans_bias.view(1,1,self.K,self.K)

            # 粘性：对角增强（对称）
            I = torch.eye(self.K, device=device).view(1,1,self.K,self.K)
            base = base + self.kappa_sticky * I

            logA_t = torch.log_softmax(base, dim=-1)  # (B,T-1,K,K)

            gamma, xi, logpy = self.forward_backward_tv(log_emiss, self.logpi0, logA_t)
        else:
            logpi0 = self.logpi0.log_softmax(dim=-1)
            alpha = logpi0.view(1,1,self.K) + log_emiss
            logpy = torch.logsumexp(alpha[:, 0, :], dim=-1)
            gamma_log = alpha - logsumexp(alpha, dim=-1, keepdim=True)
            gamma = torch.exp(gamma_log)
            xi = torch.zeros(B,0,self.K,self.K, device=device)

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
            print("\nEmission heads (symmetric):")
            print("emis_mu weight:", self.emis_mu.weight.cpu().numpy().round(4))
            print("emis_mu bias:  ", self.emis_mu.bias.cpu().numpy().round(4))
            print("emis_rho weight:", self.emis_rho.weight.cpu().numpy().round(4))
            print("emis_rho bias:  ", self.emis_rho.bias.cpu().numpy().round(4))
            print(f"\n[Hyper] kappa_sticky={self.kappa_sticky}")
            print("==============================================\n")

# ---------------- Training ----------------

def train_loop(model, loader, opt, device,
               lambda_switch=0.0):
    """
    loss = NLL + lambda_switch * SwitchCost
    SwitchCost ≈ 平均切换概率（1 - sum_k xi_t(k,k)）
    """
    model.train()
    total, ns = 0.0, 0
    for X, y, asset_id in loader:
        X = X.to(device); y = y.to(device); asset_id = asset_id.to(device)
        nll, gamma, xi, mu, sigma = model(X, y, asset_id)

        if lambda_switch > 0.0 and xi.shape[1] > 0:
            stay = torch.diagonal(xi, dim1=2, dim2=3).sum(dim=-1)  # (B,T-1)
            switch = (1.0 - stay).mean()
            switch_cost = switch
        else:
            switch_cost = torch.tensor(0.0, device=device)

        loss = nll + lambda_switch * switch_cost

        opt.zero_grad()
        loss.backward()
        opt.step()

        total += loss.item(); ns += 1
    return total / max(ns,1)

@torch.no_grad()
def eval_loop(model, loader, device):
    model.eval()
    total, ns = 0.0, 0
    for X, y, asset_id in loader:
        X = X.to(device); y = y.to(device); asset_id = asset_id.to(device)
        nll, _, _, _, _ = model(X, y, asset_id)
        total += nll.item(); ns += 1
    return total / max(ns,1)

@torch.no_grad()
def infer_full_gamma_asset(model, X_np, y_np, asset_id, device):
    """对某个资产的完整序列推断 gamma/mu/sigma（batch=1）"""
    X = torch.tensor(X_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,T,D)
    y = torch.tensor(y_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1,T)
    a = torch.tensor([asset_id], dtype=torch.long, device=device)            # (1,)
    _, gamma, _, mu, sigma = model(X, y, a)
    return (gamma.squeeze(0).cpu().numpy(),   # (T,K)
            mu.squeeze(0).cpu().numpy(),      # (T,K)
            sigma.squeeze(0).cpu().numpy())   # (T,K)

# ---------------- Bull/Bear 映射（每个资产单独后处理） ----------------

def compute_regime_ret_stats(y, gamma):
    """
    y:      (T,)  实际收益
    gamma:  (T,K) 后验 P(s_t = k | y_1:T)
    返回: list[(mean_ret_k, std_ret_k)]
    """
    T, K = gamma.shape
    stats = []
    for k in range(K):
        w = gamma[:, k]
        w = w / (w.sum() + 1e-12)
        mean_k = float(np.sum(w * y))
        var_k  = float(np.sum(w * (y - mean_k)**2))
        std_k  = math.sqrt(max(var_k, 1e-12))
        stats.append((mean_k, std_k))
    return stats

def pick_bull_bear_from_stats(stats):
    """
    stats: list[(mean_ret_k, std_ret_k)]
    用 Sharpe-like score = mean / std 来决定牛熊：
      bull = argmax(mean/std), bear = 另一个（K=2 情况）
    """
    means = np.array([m for (m, s) in stats])
    stds  = np.array([s for (m, s) in stats])
    scores = means / (stds + 1e-8)
    bull = int(np.argmax(scores))
    if len(stats) == 2:
        bear = 1 - bull
    else:
        bear = int(np.argmin(scores))
    return bull, bear, means, stds, scores

def remap_regimes(labels, bull, bear):
    """
    labels: (T,) 原始 regime 编号 0..K-1
    返回: (T,) 映射后标签: 0=牛,1=熊，其他状态从 2 开始排
    """
    new = np.full_like(labels, fill_value=-1)
    new[labels == bull] = 0
    new[labels == bear] = 1
    other_ids = set(np.unique(labels)) - {bull, bear}
    for i, r in enumerate(sorted(other_ids), start=2):
        new[labels == r] = i
    return new

def reorder_by_bull_bear(mu, sigma, gamma, bull, bear):
    """
    将 (T,K) 的 mu/sigma/gamma 列重新排列，使得:
      新 index 0 = bull, 1 = bear
    """
    order = [bull, bear] + [k for k in range(mu.shape[1]) if k not in (bull, bear)]
    mu_new    = mu[:, order]
    sigma_new = sigma[:, order]
    gamma_new = gamma[:, order]
    return mu_new, sigma_new, gamma_new

# ---------------- Online Inference (Filtering, no future leakage) ----------------
@torch.no_grad()
def online_predict_regime_multi(model: SwitchingSSM,
                                x_t: np.ndarray,
                                asset_id: int,
                                h_prev: torch.Tensor,
                                alpha_prev: torch.Tensor | None,
                                device: torch.device):
    """
    单步预测先验：alpha_prior(s_t) = sum_{s_{t-1}} alpha_prev(s_{t-1}) * A_{t-1}(s_{t-1}->s_t)
    只使用 x_t、h_{t-1} 和 asset embedding，不看 y_{t+1:}。
    返回:
      h_t:           (1,H)     当前隐状态
      alpha_prior:   (1,K)     log 空间先验
      mu, sigma:     (K,), (K,) 发射参数的当前预测
      regime_prior:  (K,)      先验概率（softmax(alpha_prior)）
    """
    m = model; dev = device; K = m.K
    x = torch.tensor(x_t, dtype=torch.float32, device=dev).view(1, -1)
    a = torch.tensor([asset_id], dtype=torch.long, device=dev)

    # asset embedding
    e = m.asset_emb(a)  # (1,E)

    # 初始 alpha
    if alpha_prev is None:
        alpha_prev = m.logpi0.log_softmax(dim=-1).view(1, K)  # (1,K)

    # 转移：由 (h_{t-1}, x_t, e) 生成当期转移矩阵
    base = m.trans_net(torch.cat([h_prev, x, e], dim=-1)).view(1, K, K) + m.trans_bias  # (1,K,K)
    base = base + m.kappa_sticky * torch.eye(K, device=dev).view(1, K, K)
    logA = torch.log_softmax(base, dim=-1)  # (1,K,K)

    # 先验 alpha
    alpha_prior = torch.logsumexp(alpha_prev.unsqueeze(-1) + logA, dim=1)  # (1,K)

    # 递推 h_t
    h_t = m.gru_cell(torch.cat([x, e], dim=-1), h_prev)  # (1,H)

    # 发射参数预测
    mu = m.emis_mu(h_t).squeeze(0).cpu().numpy()                         # (K,)
    sigma = (m.softplus(m.emis_rho(h_t)) + 1e-4).squeeze(0).cpu().numpy()# (K,)

    return {
        "h_t": h_t,
        "alpha_prior": alpha_prior,
        "mu": mu,
        "sigma": sigma,
        "regime_prior": torch.softmax(alpha_prior, dim=-1).squeeze(0).cpu().numpy()
    }

@torch.no_grad()
def online_update_with_y(model: SwitchingSSM,
                         y_t: float,
                         h_t: torch.Tensor,
                         alpha_prior: torch.Tensor):
    """
    用当期观测 y_t 对先验 alpha 做 Bayes 更新，得到后验 alpha_post。
    仍不使用未来任何信息。
    返回:
      alpha_post:   (1,K)  log 空间后验
      regime_post:  (K,)   概率后验
    """
    m = model; dev = next(m.parameters()).device
    mu = m.emis_mu(h_t)                               # (1,K)
    sigma = m.softplus(m.emis_rho(h_t)) + 1e-4        # (1,K)
    y = torch.tensor([[y_t]], dtype=torch.float32, device=dev)  # (1,1)
    log_emiss = -0.5*(math.log(2*math.pi) + 2*torch.log(sigma) + ((y - mu)/sigma)**2)  # (1,K)
    a_post = alpha_prior + log_emiss                  # (1,K)
    a_post = a_post - torch.logsumexp(a_post, dim=-1, keepdim=True)
    regime_post = torch.softmax(a_post, dim=-1).squeeze(0).cpu().numpy()  # (K,)
    return a_post, regime_post

@torch.no_grad()
def infer_online_gamma_asset(model: SwitchingSSM,
                             X_np: np.ndarray,
                             y_np: np.ndarray,
                             asset_id: int,
                             device: torch.device,
                             bull_bear: tuple[int, int] | None = None,
                             return_mu_sigma: bool = True):
    """
    对单资产完整序列做“在线过滤”推断：
      - t 从前往后；每步先用 x_t+h_{t-1} 得到先验，再用 y_t 更新得到后验（gamma_t）
      - 不看 t+1..T 的任何观测，避免未来泄露
    返回:
      gamma_online: (T,K)  每步的后验
      labels:       (T,)   argmax(gamma_online)；若给了 bull_bear，则映射到 [0=牛,1=熊,2..]
      (可选) mu_all/sig_all: (T,K),(T,K)  每步发射参数
    """
    dev = device; K = model.K
    T, D = X_np.shape
    h_prev = torch.zeros(1, model.h_dim, device=dev)                 # (1,H)
    alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)         # (1,K)

    gamma_list, mu_list, sig_list = [], [], []
    for t in range(T):
        step = online_predict_regime_multi(model, X_np[t], asset_id, h_prev, alpha_prev, dev)
        h_t, a_pr = step["h_t"], step["alpha_prior"]
        a_post, regime_post = online_update_with_y(model, float(y_np[t]), h_t, a_pr)
        gamma_list.append(regime_post)
        if return_mu_sigma:
            mu_list.append(step["mu"])
            sig_list.append(step["sigma"])
        h_prev, alpha_prev = h_t, a_post

    gamma_online = np.vstack(gamma_list)            # (T,K)
    labels = gamma_online.argmax(axis=1)            # (T,)

    if bull_bear is not None:
        bull_id, bear_id = bull_bear
        mapped = np.full_like(labels, -1)
        mapped[labels == bull_id] = 0
        mapped[labels == bear_id] = 1
        others = [k for k in range(K) if k not in (bull_id, bear_id)]
        code = 2
        for k in others:
            mapped[labels == k] = code; code += 1
        labels = mapped

    if return_mu_sigma:
        return gamma_online, labels, np.vstack(mu_list), np.vstack(sig_list)
    else:
        return gamma_online, labels

# ---------------- Plot ----------------
def plot_cumret_with_regimes(dates, y, labels01, title, outpath):
    """
    绘制累计收益曲线，并按 labels01 (0=牛,1=熊) 以色块分段。
    """
    cum = np.exp(np.cumsum(y)) - 1.0
    fig, ax = plt.subplots(figsize=(14,5))
    ax.plot(dates, cum, lw=1.5, label='Cumulative return', color='black')

    colors = {0:(0.1,0.7,0.1,0.15), 1:(0.9,0.1,0.1,0.15)}
    if len(labels01)>0:
        cur = labels01[0]; start = 0
        for i in range(1, len(labels01)):
            if labels01[i] != cur:
                if cur in colors:
                    ax.axvspan(dates[start], dates[i-1], color=colors[cur], linewidth=0)
                start = i; cur = labels01[i]
        if cur in colors:
            ax.axvspan(dates[start], dates[-1], color=colors[cur], linewidth=0)

    ax.set_title(title)
    ax.set_ylabel('Cumulative Return')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    plt.tight_layout()
    if outpath:
        os.makedirs(os.path.dirname(outpath), exist_ok=True)
        plt.savefig(outpath, dpi=200)
        plt.close()
    else:
        plt.show()


@torch.no_grad()
def generate_bull_bear_labels(model: SwitchingSSM,
                               X_np: np.ndarray,
                               y_np: np.ndarray,
                               asset_id: int,
                               device: torch.device,
                               bull_bear: tuple[int, int] | None = None):
    """
    生成牛熊市场的标签（0=牛，1=熊），基于在线推断的后验概率。
    在线推断过程从第一个时间步开始，逐步推断每个时刻的市场状态。

    参数:
    - model: 已训练好的 SwitchingSSM 模型
    - X_np: (T, D) 特征序列（T: 时间步长，D: 特征维度）
    - y_np: (T,) 真实收益序列
    - asset_id: 资产的 ID，用于查找资产的嵌入
    - device: 设备 (例如 'cuda' 或 'cpu')
    - bull_bear: 可选参数，指定牛熊市场的标签映射

    返回:
    - labels: (T,) 预测的牛熊标签（0=牛，1=熊）
    """
    dev = device
    T, D = X_np.shape
    K = model.K  # Regimes count (牛市和熊市为 K=2)

    h_prev = torch.zeros(1, model.h_dim, device=dev)  # 初始化隐状态
    alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)  # 初始化 alpha（先验）

    gamma_list = []  # 存储每个时间步的后验概率
    for t in range(T):
        step = online_predict_regime_multi(model, X_np[t], asset_id, h_prev, alpha_prev, dev)
        h_t, a_pr = step["h_t"], step["alpha_prior"]
        a_post, regime_post = online_update_with_y(model, float(y_np[t]), h_t, a_pr)
        gamma_list.append(regime_post)
        h_prev, alpha_prev = h_t, a_post

    gamma_online = np.vstack(gamma_list)  # (T, K) 每个时间步的后验概率
    labels = gamma_online.argmax(axis=1)  # (T,) 取每个时间步最大后验概率对应的状态

    if bull_bear is not None:
        bull_id, bear_id = bull_bear
        mapped = np.full_like(labels, -1)
        mapped[labels == bull_id] = 0  # 映射牛市为标签 0
        mapped[labels == bear_id] = 1  # 映射熊市为标签 1
        others = [k for k in range(K) if k not in (bull_id, bear_id)]
        code = 2
        for k in others:
            mapped[labels == k] = code  # 其他状态标签从 2 开始
            code += 1
        labels = mapped

    return labels

def main(csv_paths,
         date_col="Date",
         feature_cols=FEATURE_NAMES,
         # 固定不搜索的超参数
         seq_len=256,
         K=2,
         lr=1e-3,
         batch_size=1024,
         epochs=10,
         # 要搜索的超参数的默认值（只是默认中心点）
         stride=8,
         hidden_dim=32,
         asset_emb_dim=8,
         kappa_sticky=2.0,
         lambda_switch=1.0,
         # 其他
         out_dir="ssm_multi_outputs",
         device_str='cuda' if torch.cuda.is_available() else 'cpu',
         hyperparam_grid=None):
    """
    需要搜索的超参数：
      - stride:        训练集滑窗步长
      - hidden_dim:    隐状态维度
      - asset_emb_dim: 资产 embedding 维度
      - kappa_sticky:  转移矩阵对角粘性强度
      - lambda_switch: 切换惩罚系数

    固定超参数：
      - seq_len, K, lr, batch_size, epochs
    """
    # ---------- 时间切分 ----------
    train_start_date = config.train_start_date
    train_end_date   = config.train_end_date
    val_start_date   = getattr(config, "valid_start_date", config.valid_start_date)
    val_end_date     = getattr(config, "valid_end_date",   config.valid_end_date)
    test_start_date  = config.test_start_date
    test_end_date    = config.test_end_date

    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    num_assets = len(csv_paths)
    device = torch.device(device_str)
    os.makedirs(out_dir, exist_ok=True)

    all_X_tr, all_y_tr, all_idx_tr = [], [], []
    all_X_va, all_y_va, all_idx_va = [], [], []
    all_X_te, all_y_te, all_idx_te = [], [], []
    asset_names = []

    # ---------- 1. 多资产读取 & 标准化 & 切 train/val/test ----------
    for a, csv_path in enumerate(csv_paths):
        df = pd.read_csv(csv_path, parse_dates=[date_col], index_col=date_col).sort_index()

        # todo:获取时间区间
        df = df[(df.index >= val_start_date) & (df.index <= test_end_date)]

        if feature_cols is None:
            feat_cols = [c for c in df.columns if c != "adjopen"]
        else:
            feat_cols = feature_cols

        X_all, y_all, idx_all = causal_rolling_normalize(df, feat_cols, window=config.outer_window)

        mask_train = (idx_all >= train_start_date) & (idx_all <= train_end_date)
        mask_val   = (idx_all >= val_start_date)   & (idx_all <= val_end_date)
        mask_test  = (idx_all >= test_start_date)  & (idx_all <= test_end_date)

        X_tr, y_tr, idx_tr = X_all[mask_train], y_all[mask_train], idx_all[mask_train]
        X_va, y_va, idx_va = X_all[mask_val],   y_all[mask_val],   idx_all[mask_val]
        X_te, y_te, idx_te = X_all[mask_test],  y_all[mask_test],  idx_all[mask_test]

        all_X_tr.append(X_tr); all_y_tr.append(y_tr); all_idx_tr.append(idx_tr)
        all_X_va.append(X_va); all_y_va.append(y_va); all_idx_va.append(idx_va)
        all_X_te.append(X_te); all_y_te.append(y_te); all_idx_te.append(idx_te)
        asset_names.append(os.path.basename(csv_path))

    # ---------- 2. 构造搜索空间（只含 5 个需要搜索的超参） ----------
    base_grid = {
        "stride":        [stride],
        "hidden_dim":    [hidden_dim],
        "asset_emb_dim": [asset_emb_dim],
        "kappa_sticky":  [kappa_sticky],
        "lambda_switch": [lambda_switch],
    }

    # 如果用户传 hyperparam_grid，就覆盖这些 key
    if hyperparam_grid is not None:
        search_space = {}
        for k, v in base_grid.items():
            if k in hyperparam_grid:
                search_space[k] = hyperparam_grid[k]
            else:
                search_space[k] = v
        # 增加可能额外的 key（一般用不到，但兼容）
        for k, v in hyperparam_grid.items():
            if k not in search_space:
                search_space[k] = v
    else:
        search_space = base_grid

    print("\n[Hyperparam Search Space]")
    for k, v in search_space.items():
        print(f"  {k}: {v}")

    best_combo   = None
    best_val_nll = float("inf")
    best_state   = None

    # ---------- 3. 网格搜索：train 训练 + val 选超参 ----------
    for values in itertools.product(*search_space.values()):
        hp = dict(zip(search_space.keys(), values))
        print(f"\n[GridSearch] testing hyperparams: {hp}")

        # 3.1 根据 stride 构造 train/val 数据集
        try:
            ds_tr_hp = MultiAssetWindows(all_X_tr, all_y_tr,
                                         seq_len=seq_len,
                                         stride=int(hp["stride"]))
            ds_va_hp = MultiAssetWindows(all_X_va, all_y_va,
                                         seq_len=seq_len,
                                         stride=seq_len)  # 验证集用不重叠窗口
        except Exception as e:
            print(f"[GridSearch] Skip hp={hp} because dataset build failed: {e}")
            continue

        if len(ds_tr_hp) == 0 or len(ds_va_hp) == 0:
            print(f"[GridSearch] Skip hp={hp} because ds_tr or ds_va is empty.")
            continue

        dl_tr_hp = DataLoader(ds_tr_hp, batch_size=batch_size, shuffle=True,  drop_last=True)
        dl_va_hp = DataLoader(ds_va_hp, batch_size=batch_size, shuffle=False, drop_last=False)

        # 3.2 构造当前超参下的模型
        model_hp = SwitchingSSM(
            x_dim=all_X_tr[0].shape[1],
            h_dim=int(hp["hidden_dim"]),
            K=K,
            num_assets=num_assets,
            asset_emb_dim=int(hp["asset_emb_dim"]),
            kappa_sticky=float(hp["kappa_sticky"]),
        ).to(device)

        opt_hp = torch.optim.Adam(
            model_hp.parameters(),
            lr=lr,
            weight_decay=1e-6
        )

        best_va_for_hp = float("inf")
        best_state_hp  = None

        for ep in range(1, epochs + 1):
            tr = train_loop(model_hp, dl_tr_hp, opt_hp, device,
                            lambda_switch=float(hp["lambda_switch"]))
            va = eval_loop(model_hp, dl_va_hp, device)
            if va < best_va_for_hp:
                best_va_for_hp = va
                best_state_hp  = {k: v.detach().cpu().clone() for k, v in model_hp.state_dict().items()}
            print(f"[GridSearch] Epoch {ep:03d} | train {tr:.6f} | valid {va:.6f} | best_val_hp {best_va_for_hp:.6f}")

        if best_va_for_hp < best_val_nll:
            best_val_nll = best_va_for_hp
            best_combo   = hp
            best_state   = best_state_hp

    if best_combo is None:
        raise RuntimeError("Grid search did not evaluate any hyperparameter combination.")

    print(f"\n[GridSearch] Best hyperparams: {best_combo} with val NLL={best_val_nll:.6f}")

    # ---------- 4. 用 best_combo 重新训练模型，并保存 best_multi.pth ----------
    best_path = os.path.join(out_dir, "best_multi.pth")

    stride_best       = int(best_combo["stride"])
    hidden_dim_best   = int(best_combo["hidden_dim"])
    asset_emb_best    = int(best_combo["asset_emb_dim"])
    kappa_sticky_best = float(best_combo["kappa_sticky"])
    lambda_best       = float(best_combo["lambda_switch"])

    ds_tr_final = MultiAssetWindows(all_X_tr, all_y_tr,
                                    seq_len=seq_len,
                                    stride=stride_best)
    ds_va_final = MultiAssetWindows(all_X_va, all_y_va,
                                    seq_len=seq_len,
                                    stride=seq_len)
    ds_te_final = MultiAssetWindows(all_X_te, all_y_te,
                                    seq_len=seq_len,
                                    stride=seq_len)

    dl_tr_final = DataLoader(ds_tr_final, batch_size=batch_size, shuffle=True,  drop_last=True)
    dl_va_final = DataLoader(ds_va_final, batch_size=batch_size, shuffle=False, drop_last=False)

    model = SwitchingSSM(
        x_dim=all_X_tr[0].shape[1],
        h_dim=hidden_dim_best,
        K=K,
        num_assets=num_assets,
        asset_emb_dim=asset_emb_best,
        kappa_sticky=kappa_sticky_best,
    ).to(device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=1e-6
    )

    best_val = float("inf")
    best_state_final = None

    for ep in range(1, epochs + 1):
        tr = train_loop(model, dl_tr_final, opt, device,
                        lambda_switch=lambda_best)
        va = eval_loop(model, dl_va_final, device)
        if va < best_val:
            best_val = va
            best_state_final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # 已经保存了最优参数
            torch.save(
                {"model_state": best_state_final,
                 "hyperparams":  best_combo},
                best_path
            )
        print(f"[FinalTrain] Epoch {ep:03d} | train {tr:.6f} | valid {va:.6f} | best_val {best_val:.6f}")

    print(f"[Info] Best final model saved to: {best_path}")

    # ---------- 5. 在 test 集上评估 NLL ----------
    ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    if len(ds_te_final) > 0:
        dl_te_final = DataLoader(ds_te_final, batch_size=batch_size, shuffle=False, drop_last=False)
        test_nll = eval_loop(model, dl_te_final, device)
        print(f"[Test] NLL on test set: {test_nll:.6f}")
    else:
        print("[Test] Test set is empty; skipping evaluation.")

    # ---------- 6. per-asset 牛熊推断 / 画图 / 统计 ----------
    for a in range(num_assets):
        name = asset_names[a] if a < len(asset_names) else f"asset_{a}"
        print(f"\n========== Asset {a}: {name} ==========")

        X_tr_a, y_tr_a, idx_tr_a = all_X_tr[a], all_y_tr[a], all_idx_tr[a]
        X_va_a, y_va_a, idx_va_a = all_X_va[a], all_y_va[a], all_idx_va[a]
        X_te_a, y_te_a, idx_te_a = all_X_te[a], all_y_te[a], all_idx_te[a]

        if len(y_tr_a) == 0 or len(y_va_a) == 0:
            print(f"[Skip] Asset {name} has empty train/val after split.")
            continue

        # 1) 训练段推断（原始 K 模式）
        gamma_tr_raw, mu_tr_raw, sig_tr_raw = infer_full_gamma_asset(model, X_tr_a, y_tr_a, a, device)
        labels_tr_raw = gamma_tr_raw.argmax(axis=1)

        # 2) 用训练段收益 + γ 做 regime 统计，并决定 bull/bear（每个资产单独）
        stats_tr = compute_regime_ret_stats(y_tr_a, gamma_tr_raw)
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

        # 4) 画图
        plot_cumret_with_regimes(idx_tr_a, y_tr_a, labels_tr,
                                 title=f"Train cumulative return (0=Bull,1=Bear) - {name}",
                                 outpath=os.path.join(out_dir, f"{name}_train_cumret_regimes.png"))
        plot_cumret_with_regimes(idx_va_a, y_va_a, labels_va,
                                 title=f"Val cumulative return (0=Bull,1=Bear) - {name}",
                                 outpath=os.path.join(out_dir, f"{name}_val_cumret_regimes.png"))

        # 5) 真实收益统计（映射后 0=牛,1=熊）
        def print_real_ret_stats_mapped(y, labels, tag):
            for k, lab in [(0, "BULL"), (1, "BEAR")]:
                idx = (labels == k)
                if idx.any():
                    print(f"[{tag}] {lab}: count={idx.sum()} "
                          f"mean_ret={y[idx].mean():.6f} std_ret={y[idx].std(ddof=0):.6f}")
                else:
                    print(f"[{tag}] {lab}: (no samples)")

        print_real_ret_stats_mapped(y_tr_a, labels_tr, "Train")
        print_real_ret_stats_mapped(y_va_a, labels_va, "Val")

        # 6) 预测 μ/σ（γ 加权）的统计（映射后）
        print("[0=Bull,1=Bear] Predicted emission statistics (gamma-weighted)")

        def print_mu_sigma_stats(mu, sigma, gamma, tag):
            K_local = mu.shape[1]
            for k in range(min(2, K_local)):
                w = gamma[:, k]
                w = w / (w.sum() + 1e-12)
                mu_mean  = float(np.sum(mu[:, k] * w))
                sig_mean = float(np.sum(sigma[:, k] * w))
                lab = "BULL" if k == 0 else "BEAR"
                print(f"[{tag}] Regime {k} ({lab}) -> "
                      f"mu_mean={mu_mean:.6f} sigma_mean={sig_mean:.6f}")

        print_mu_sigma_stats(mu_tr, sig_tr, gamma_tr, "Train")
        print_mu_sigma_stats(mu_va, sig_va, gamma_va, "Val")

        # 7) 测试集（如果有）
        if len(y_te_a) > 0:
            gamma_te_raw, mu_te_raw, sig_te_raw = infer_full_gamma_asset(model, X_te_a, y_te_a, a, device)
            labels_te_raw = gamma_te_raw.argmax(axis=1)
            mu_te, sig_te, gamma_te = reorder_by_bull_bear(mu_te_raw, sig_te_raw, gamma_te_raw, bull_id, bear_id)
            labels_te = remap_regimes(labels_te_raw, bull_id, bear_id)

            plot_cumret_with_regimes(idx_te_a, y_te_a, labels_te,
                                     title=f"Test cumulative return (0=Bull,1=Bear) - {name}",
                                     outpath=os.path.join(out_dir, f"{name}_test_cumret_regimes.png"))
            print_real_ret_stats_mapped(y_te_a, labels_te, "Test")
            print_mu_sigma_stats(mu_te, sig_te, gamma_te, "Test")
        else:
            print(f"[Info] Asset {name} has empty test data; skipping test inference.")

    print("\n[Info] Global model parameters:")
    model.print_model_params()

# if __name__ == "__main__":
#     path = 'Dataset/Nas100数据/feature'
#     with open('utils/NAS100_pool.txt') as f:
#         stocks = [os.path.join(path, line.strip() + '.csv') for line in f.readlines()]
#
#     hyperparam_grid = {
#         "stride": [8],
#         "hidden_dim": [32],
#         "asset_emb_dim": [4, 8, 16],
#         "kappa_sticky": [1.0, 2.0, 4.0],
#         "lambda_switch": [0.3, 1.0],
#     }
#
#     main(stocks, hyperparam_grid=hyperparam_grid)
