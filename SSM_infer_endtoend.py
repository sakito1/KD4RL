# ssm_switching_multiasset_hier.py
import math, os, argparse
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
    Xn = Xn = Xn = (X - m) / s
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
    def __init__(self, all_X, all_y, seq_len, stride=1, device='cuda'):
        assert len(all_X) == len(all_y)
        self.seq_len = seq_len
        self.stride = stride
        self.X_list = [torch.tensor(X, dtype=torch.float32, device=device) for X in all_X]
        self.y_list = [torch.tensor(y, dtype=torch.float32, device=device) for y in all_y]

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


# ---------------- Core: Switching SSM（多资产，对称 + 层次化） ----------------

class SwitchingSSM(nn.Module):
    """
    多资产输入驱动的 Switching SSM（对称 K 个 regime）：
      h_t = GRUCell(x_t, h_{t-1})   # 不再拼 e_asset
      s_t ~ p(s_t | s_{t-1}, h_{t-1}, x_t, e_asset)
      y_t | (s_t, h_t) ~ N(mu_{t,s_t}^{(asset)}, sigma_{t,s_t}^{2,(asset)})

    层次化多任务：
      - emis_mu/emis_rho/trans_net/trans_bias 是全局共享的“基底”
      - 通过 asset_emb 再做一层小 adapter，给每个资产一套偏置
        （不同的牛熊收益与切换特性）
    """
    def __init__(self, x_dim, h_dim=32, K=2,
                 num_assets=1,
                 asset_emb_dim=32,
                 kappa_sticky=2.0,
                 adapter_rank=None,
                 use_asset_adapter=True):
        super().__init__()
        self.K = K
        self.h_dim = h_dim
        self.x_dim = x_dim
        self.num_assets = num_assets
        self.use_asset_adapter = use_asset_adapter

        # 资产 embedding（只用于发射 & 转移 adapter，不进入 GRU）
        self.asset_emb = nn.Embedding(num_assets, asset_emb_dim)

        # h_t = GRUCell(x_t, h_{t-1})   # 不再拼接 e_asset
        self.gru_cell = nn.GRUCell(input_size=x_dim,
                                   hidden_size=h_dim)

        # 对称的发射层：每个 regime 各有一套 μ、σ（基础头）
        self.emis_mu = nn.Linear(h_dim, K)      # (B,T,K)
        self.emis_rho = nn.Linear(h_dim, K)     # (B,T,K) -> softplus -> σ

        # 初始分布和“基线”转移偏置（全局）
        self.logpi0 = nn.Parameter(torch.zeros(K))      # (K,)
        self.trans_bias = nn.Parameter(torch.zeros(K, K))  # (K,K)

        # 输入驱动转移网络：[h_{t-1}, x_t, e_asset] -> K*K logits（基底）
        # 这里仍然用 e_asset，让转移对资产敏感
        self.trans_net = nn.Sequential(
            nn.Linear(h_dim + x_dim + asset_emb_dim, h_dim),
            nn.ReLU(),
            nn.Linear(h_dim, K*K)
        )

        self.softplus = nn.Softplus()
        self.kappa_sticky = kappa_sticky

        # 轻微的“保持”先验（对称）
        with torch.no_grad():
            base = 0.5*torch.eye(K) + 0.5*(torch.ones(K, K) / K)
            self.trans_bias.data.copy_(base.log())

        # -------- 层次化多任务的关键：asset adapter --------
        if adapter_rank is None:
            adapter_rank = max(2, asset_emb_dim // 2)
        self.adapter_rank = adapter_rank

        if self.use_asset_adapter:
            # 1) 发射适配：e_asset -> 对各 regime 的 μ / ρ 的偏置
            self.mu_A = nn.Linear(asset_emb_dim, adapter_rank, bias=False)
            self.mu_B = nn.Linear(adapter_rank, K, bias=False)
            self.rho_A = nn.Linear(asset_emb_dim, adapter_rank, bias=False)
            self.rho_B = nn.Linear(adapter_rank, K, bias=False)

            # 2) 转移适配：e_asset -> 对 K*K logits 的偏置
            self.trans_A = nn.Linear(asset_emb_dim, adapter_rank, bias=False)
            self.trans_B = nn.Linear(adapter_rank, K*K, bias=False)

            # 3) 转移温度（控制 A 的平滑/尖锐程度，可学习）
            self.trans_temperature = nn.Parameter(torch.tensor(1.0))
        else:
            self.trans_temperature = nn.Parameter(torch.tensor(1.0))

    def _emission_loglik(self, y, mu, sigma):
        # y: (B,T) or (B,T,1); mu/sigma: (B,T,K)
        y = y.unsqueeze(-1) if y.dim() == 2 else y  # (B,T,1)
        ll = -0.5 * (math.log(2*math.pi) + 2*torch.log(sigma) + ((y - mu)/sigma)**2)
        return ll  # (B,T,K)

    def forward_backward_tv(self, log_emiss, logpi0, logA_t):
        """
        时间变转移的 Forward-Backward（log-space）
        log_emiss: (B,T,K)
        logpi0:    (K,)
        logA_t:    (B,T-1,K,K)  t=1..T-1 存的是 p(s_t -> s_{t+1})
        """
        B, T, K = log_emiss.shape
        logpi0 = logpi0.log_softmax(dim=-1)  # (K,)

        # ---- forward ----
        alpha = []
        a0 = logpi0.view(1, 1, K).expand(B, 1, K) + log_emiss[:, :1, :]   # (B,1,K)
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
        beta = [torch.zeros(B, 1, K, device=log_emiss.device)]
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
            pair = a.transpose(-1, -2) + logA + e + b  # (B,Kj,Kk)
            z = logsumexp(logsumexp(pair, dim=1), dim=-1, keepdim=True)  # (B,1,1)
            xi_t = torch.exp(pair - z)
            xi_list.append(xi_t)
        xi = torch.stack(xi_list, dim=1) if T > 1 else torch.zeros(B, 0, K, K, device=log_emiss.device)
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
        B, T, _ = X.shape
        device = X.device

        # 资产 embedding（后面给 adapter & 转移用，不进 GRU）
        e = self.asset_emb(asset_id)   # (B,E)

        # 展开 GRUCell 得到 h_t（只看 X）
        h_t = torch.zeros(B, self.h_dim, device=device)
        h_list = []
        for t in range(T):
            inp = X[:, t, :]   # (B, x_dim)
            h_t = self.gru_cell(inp, h_t)
            h_list.append(h_t)
        h = torch.stack(h_list, dim=1)                # (B,T,H)

        # -------- 发射：全局 + 资产适配 --------
        mu_base  = self.emis_mu(h)    # (B,T,K)
        rho_base = self.emis_rho(h)   # (B,T,K)

        if self.use_asset_adapter:
            e_expand = e.unsqueeze(1).expand(B, T, e.shape[-1])      # (B,T,E)
            mu_adapt  = self.mu_B(torch.relu(self.mu_A(e_expand)))   # (B,T,K)
            rho_adapt = self.rho_B(torch.relu(self.rho_A(e_expand))) # (B,T,K)
            mu    = mu_base + mu_adapt
            sigma = self.softplus(rho_base + rho_adapt) + 1e-4
        else:
            mu    = mu_base
            sigma = self.softplus(rho_base) + 1e-4

        log_emiss = self._emission_loglik(y, mu, sigma)  # (B,T,K)

        # -------- 转移：全局 + 资产适配 --------
        if T > 1:
            # (h_{t-1}, x_t, e_asset) -> A_t
            e_rep = e.unsqueeze(1).expand(B, T-1, e.shape[-1])  # (B,T-1,E)
            hx = torch.cat([h[:, :-1, :], X[:, 1:, :], e_rep], dim=-1)  # (B,T-1,H+D+E)
            base = self.trans_net(hx).view(B, T-1, self.K, self.K)      # (B,T-1,K,K)
            base = base + self.trans_bias.view(1, 1, self.K, self.K)

            if self.use_asset_adapter:
                trans_bias_adapt = self.trans_B(
                    torch.relu(self.trans_A(e_rep))
                ).view(B, T-1, self.K, self.K)  # (B,T-1,K,K)
                base = base + trans_bias_adapt

            # 粘性：对角增强（对称）
            I = torch.eye(self.K, device=device).view(1, 1, self.K, self.K)
            base = base + self.kappa_sticky * I

            # 温度缩放
            temp = torch.clamp(self.trans_temperature, min=0.25, max=4.0)
            logA_t = torch.log_softmax(base / temp, dim=-1)  # (B,T-1,K,K)

            gamma, xi, logpy = self.forward_backward_tv(log_emiss, self.logpi0, logA_t)
        else:
            logpi0 = self.logpi0.log_softmax(dim=-1)
            alpha = logpi0.view(1, 1, self.K) + log_emiss
            logpy = torch.logsumexp(alpha[:, 0, :], dim=-1)
            gamma_log = alpha - logsumexp(alpha, dim=-1, keepdim=True)
            gamma = torch.exp(gamma_log)
            xi = torch.zeros(B, 0, self.K, self.K, device=device)

        nll = -logpy.mean()
        return nll, gamma, xi, mu, sigma

    def print_model_params(self):
        with torch.no_grad():
            A0 = self.trans_bias.log_softmax(dim=-1).exp().cpu().numpy()
            pi0 = self.logpi0.log_softmax(dim=-1).exp().cpu().numpy()
            print("\n===== Model Parameters (Multi-asset, hierarchical) =====")
            print("Base transition matrix A0 (no input, rows=from, cols=to):")
            print(np.round(A0, 4))
            print("Initial distribution π0:")
            print(np.round(pi0, 4))
            print("\nEmission heads (shared base):")
            print("emis_mu weight:", self.emis_mu.weight.cpu().numpy().round(4))
            print("emis_mu bias:  ", self.emis_mu.bias.cpu().numpy().round(4))
            print("emis_rho weight:", self.emis_rho.weight.cpu().numpy().round(4))
            print("emis_rho bias:  ", self.emis_rho.bias.cpu().numpy().round(4))
            print(f"\n[Hyper] kappa_sticky={self.kappa_sticky}")
            print("use_asset_adapter =", self.use_asset_adapter)
            print("adapter_rank      =", self.adapter_rank)
            print("trans_temperature =", float(self.trans_temperature.detach().cpu()))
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        total += loss.item(); ns += 1
    return total / max(ns, 1)


@torch.no_grad()
def eval_loop(model, loader, device):
    model.eval()
    total, ns = 0.0, 0
    for X, y, asset_id in loader:
        X = X.to(device); y = y.to(device); asset_id = asset_id.to(device)
        nll, _, _, _, _ = model(X, y, asset_id)
        total += nll.item(); ns += 1
    return total / max(ns, 1)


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
      mu, sigma:     (K,), (K,) 发射参数的当前预测（包含资产适配）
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

    # 转移：由 (h_{t-1}, x_t, e) 生成当期转移矩阵（与 forward 对齐）
    base = m.trans_net(torch.cat([h_prev, x, e], dim=-1)).view(1, K, K) + m.trans_bias  # (1,K,K)

    if m.use_asset_adapter:
        trans_bias_adapt = m.trans_B(torch.relu(m.trans_A(e))).view(1, K, K)  # (1,K,K)
        base = base + trans_bias_adapt

    base = base + m.kappa_sticky * torch.eye(K, device=dev).view(1, K, K)

    temp = torch.clamp(m.trans_temperature, min=0.25, max=4.0)
    logA = torch.log_softmax(base / temp, dim=-1)  # (1,K,K)

    # 先验 alpha
    alpha_prior = torch.logsumexp(alpha_prev.unsqueeze(-1) + logA, dim=1)  # (1,K)

    # 递推 h_t（只看 x）
    h_t = m.gru_cell(x, h_prev)  # (1,H)

    # 发射参数预测（与 forward 中结构对齐）
    mu_base  = m.emis_mu(h_t)     # (1,K)
    rho_base = m.emis_rho(h_t)    # (1,K)

    if m.use_asset_adapter:
        mu_adapt  = m.mu_B(torch.relu(m.mu_A(e)))   # (1,K)
        rho_adapt = m.rho_B(torch.relu(m.rho_A(e))) # (1,K)
        mu = mu_base + mu_adapt
        sigma = m.softplus(rho_base + rho_adapt) + 1e-4
    else:
        mu = mu_base
        sigma = m.softplus(rho_base) + 1e-4

    return {
        "h_t": h_t,
        "alpha_prior": alpha_prior,
        "mu": mu.squeeze(0).cpu().numpy(),                         # (K,)
        "sigma": sigma.squeeze(0).cpu().numpy(),                   # (K,)
        "regime_prior": torch.softmax(alpha_prior, dim=-1).squeeze(0).cpu().numpy()
    }


@torch.no_grad()
def online_update_with_y(model: SwitchingSSM,
                         y_t: float,
                         h_t: torch.Tensor,
                         alpha_prior: torch.Tensor,
                         asset_id: int):
    """
    用当期观测 y_t 对先验 alpha 做 Bayes 更新，得到后验 alpha_post。
    发射分布包含资产适配。
    返回:
      alpha_post:   (1,K)  log 空间后验
      regime_post:  (K,)   概率后验
    """
    m = model; dev = next(m.parameters()).device
    a = torch.tensor([asset_id], dtype=torch.long, device=dev)
    e = m.asset_emb(a)  # (1,E)

    mu_base  = m.emis_mu(h_t)   # (1,K)
    rho_base = m.emis_rho(h_t)  # (1,K)

    if m.use_asset_adapter:
        mu_adapt  = m.mu_B(torch.relu(m.mu_A(e)))   # (1,K)
        rho_adapt = m.rho_B(torch.relu(m.rho_A(e))) # (1,K)
        mu = mu_base + mu_adapt
        sigma = m.softplus(rho_base + rho_adapt) + 1e-4
    else:
        mu = mu_base
        sigma = m.softplus(rho_base) + 1e-4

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
        a_post, regime_post = online_update_with_y(model, float(y_np[t]), h_t, a_pr, asset_id)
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
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, cum, lw=1.5, label='Cumulative return', color='black')

    colors = {0: (0.1, 0.7, 0.1, 0.15), 1: (0.9, 0.1, 0.1, 0.15)}
    if len(labels01) > 0:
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


# ---------------- Main ----------------

def main(csv_paths,
         date_col="Date",
         feature_cols=FEATURE_NAMES,
         seq_len=256,
         stride=8,
         hidden_dim=32,
         K=2,
         lambda_switch=0.1,
         lr=1e-3,
         batch_size=64,
         epochs=10,
         out_dir="ssm_multi_outputs_adapter",
         device_str='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    csv_paths: list[str]，每个路径是一只资产
    """
    train_start_date = config.train_start_date
    train_end_date = config.train_end_date
    test_start_date = config.test_start_date
    test_end_date = config.test_end_date
    if isinstance(csv_paths, str):
        csv_paths = [csv_paths]
    num_assets = len(csv_paths)
    device = torch.device(device_str)
    os.makedirs(out_dir, exist_ok=True)

    all_X_tr, all_y_tr, all_idx_tr = [], [], []
    all_X_va, all_y_va, all_idx_va = [], [], []
    asset_names = []

    # 多资产读取 & 标准化 & 切 train/val
    for a, csv_path in enumerate(csv_paths):
        df = pd.read_csv(csv_path, parse_dates=[date_col], index_col=date_col).sort_index()
        df = df[(df.index >= train_start_date) & (df.index <= test_end_date)]
        if feature_cols is None:
            feat_cols = [c for c in df.columns if c != "adjopen"]
        else:
            feat_cols = feature_cols

        X_all, y_all, idx_all = causal_rolling_normalize(df, feat_cols, window=config.outer_window)
        # idx_all 是 DatetimeIndex（causal_rolling_normalize 里保留的索引）
        mask_train = (idx_all >= train_start_date) & (idx_all <= train_end_date)
        mask_test = (idx_all >= test_start_date) & (idx_all <= test_end_date)

        X_tr, y_tr, idx_tr = X_all[mask_train], y_all[mask_train], idx_all[mask_train]
        X_va, y_va, idx_va = X_all[mask_test], y_all[mask_test], idx_all[mask_test]

        all_X_tr.append(X_tr); all_y_tr.append(y_tr); all_idx_tr.append(idx_tr)
        all_X_va.append(X_va); all_y_va.append(y_va); all_idx_va.append(idx_va)
        asset_names.append(os.path.basename(csv_path))

    # 训练/验证集（多资产）
    ds_tr = MultiAssetWindows(all_X_tr, all_y_tr, seq_len=seq_len, stride=stride)
    ds_va = MultiAssetWindows(all_X_va, all_y_va, seq_len=seq_len, stride=seq_len)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, drop_last=False)

    model = SwitchingSSM(x_dim=all_X_tr[0].shape[1],
                         h_dim=hidden_dim,
                         K=K,
                         num_assets=num_assets,
                         asset_emb_dim=8,
                         kappa_sticky=2.0,
                         adapter_rank=None,
                         use_asset_adapter=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)

    best = float("inf")
    best_state = None
    best_path = os.path.join(out_dir, "best_multi_hier.pth")

    for ep in range(1, epochs + 1):
        tr = train_loop(model, dl_tr, opt, device,
                        lambda_switch=lambda_switch)
        va = eval_loop(model, dl_va, device)
        if va < best:
            best = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state": best_state}, best_path)
        print(f"Epoch {ep:03d} | train {tr:.6f} | valid {va:.6f} | best {best:.6f}")
    print(f"[Info] Best model saved to: {best_path}")

    # 加载最优模型
    ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck["model_state"])
    model.eval()

    # ===== per-asset 牛熊推断 / 绘图 / 打印 =====
    for a in range(num_assets):
        name = asset_names[a] if a < len(asset_names) else f"asset_{a}"
        print(f"\n========== Asset {a}: {name} ==========")

        X_tr_a, y_tr_a, idx_tr_a = all_X_tr[a], all_y_tr[a], all_idx_tr[a]
        X_va_a, y_va_a, idx_va_a = all_X_va[a], all_y_va[a], all_idx_va[a]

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

        # 4) 画图（离线 smoothing 结果）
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

        # ===== 额外：验证集在线推理（不过未来）与绘图 =====
        gamma_va_online, labels_va_online, mu_va_online, sig_va_online = infer_online_gamma_asset(
            model, X_va_a, y_va_a, a, device, bull_bear=(bull_id, bear_id), return_mu_sigma=True
        )
        plot_cumret_with_regimes(
            idx_va_a, y_va_a, labels_va_online,
            title=f"Val ONLINE filtering (0=Bull,1=Bear) - {name}",
            outpath=os.path.join(out_dir, f"{name}_val_online_regimes.png")
        )
        print(f"[Online] {name} validation online regime plot saved ->",
              os.path.join(out_dir, f"{name}_val_online_regimes.png"))

    print("\n[Info] Global model parameters:")
    model.print_model_params()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", type=str, nargs="+", required=False,
                    help="list of csv paths, e.g. a.csv b.csv c.csv")
    ap.add_argument("--csv", type=str, required=False,
                    default="Dataset/沪深数据/feature/000938.SZ.csv",
                    help="single csv path (fallback if --csvs not given)")
    args = ap.parse_args()
    path = 'Dataset/沪深数据/feature'
    with open('utils/SH_pool.txt') as f:
        stocks = [os.path.join(path, line.strip() + '.csv') for line in f.readlines()]
    args.csvs = stocks
    if args.csvs is not None:
        csv_paths = args.csvs
    else:
        csv_paths = [args.csv]

    main(csv_paths)
