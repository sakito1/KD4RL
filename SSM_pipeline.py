import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# 重要：用模块方式 import，便于在 pipeline 内部做「horizon 补丁」
import SSM_model as SSM

try:
    import utils.config as config
    FEATURE_NAMES = config.dataset.get("features_name", None)
    OUTER_WIN = int(getattr(config, "outer_window", 240))
except Exception:
    FEATURE_NAMES = None
    OUTER_WIN = 240


# -----------------------------
# 画图：adjopen(t) + 先验离散状态背景
# -----------------------------
def plot_adjopen_with_labels(dates, adjopen, labels, outpath):
    dates = pd.to_datetime(dates)
    adjopen = np.asarray(adjopen).reshape(-1)
    labels = np.asarray(labels).astype(int).reshape(-1)

    if len(labels) == 0:
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, adjopen, lw=1.5, color="black", label="adjopen(t)")

    colors = {
        0: (0.1, 0.7, 0.1, 0.15),  # bull-ish
        1: (0.9, 0.1, 0.1, 0.15),  # bear-ish
    }

    cur = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != cur:
            if cur in colors:
                ax.axvspan(dates[start], dates[i - 1], color=colors[cur], linewidth=0)
            start = i
            cur = labels[i]
    if cur in colors:
        ax.axvspan(dates[start], dates[-1], color=colors[cur], linewidth=0)

    ax.set_ylabel("adjopen(t)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


# -----------------------------
# 加载 best_multi.pth 模型
# -----------------------------
def load_best_model(ckpt_path: str, x_dim: int, K: int, num_assets: int, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device)
    hps = ck.get("hyperparams", {})

    h_dim = int(hps.get("hidden_dim", 32))
    asset_emb_dim = int(hps.get("asset_emb_dim", 8))
    kappa_sticky = float(hps.get("kappa_sticky", 2.0))

    m = SSM.SwitchingSSM(
        x_dim=x_dim,
        h_dim=h_dim,
        K=K,
        num_assets=num_assets,
        asset_emb_dim=asset_emb_dim,
        kappa_sticky=kappa_sticky,
    ).to(device)

    state = ck["model_state"] if "model_state" in ck else ck
    try:
        m.load_state_dict(state, strict=True)
    except Exception as e:
        print("[Warn] strict=True load_state_dict 失败，回退 strict=False。错误：", repr(e))
        m.load_state_dict(state, strict=False)

    m.eval()
    return m, hps


# -----------------------------
# 单步：给定 (h_prev, x_t, asset_id) 计算 logA_t、h_t、mu_t、sigma_t
# -----------------------------
@torch.no_grad()
def step_core(model: SSM.SwitchingSSM,
              x_t: np.ndarray,
              asset_id: int,
              h_prev: torch.Tensor,
              device: torch.device):
    m = model
    K = m.K
    x = torch.tensor(x_t, dtype=torch.float32, device=device).view(1, -1)   # (1,D)
    a = torch.tensor([asset_id], dtype=torch.long, device=device)          # (1,)

    e = m.asset_emb(a)  # (1,E)

    # 转移矩阵（logA）：由 (h_prev, x_t, e) 生成
    base = m.trans_net(torch.cat([h_prev, x, e], dim=-1)).view(1, K, K) + m.trans_bias
    # base = base + m.kappa_sticky * torch.eye(K, device=device).view(1, K, K)
    logA = torch.log_softmax(base, dim=-1)  # (1,K,K)

    # 连续隐状态 h_t（严格因果）：GRU 的 seq_len=1 流式递推
    inp1 = torch.cat([x, e], dim=-1).unsqueeze(1)        # (1,1,D+E)
    h0 = h_prev.unsqueeze(0)                             # (1,1,H) 作为 GRU 初始 hidden
    _, h_new = m.gru(inp1, h0)                           # h_new: (1,1,H)
    h_t = h_new[0]                                       # (1,H)

    # 发射参数（由 h_t 预测）
    mu = m.emis_mu(h_t).squeeze(0).detach().cpu().numpy()                           # (K,)
    sigma = (m.softplus(m.emis_rho(h_t)) + 1e-4).squeeze(0).detach().cpu().numpy()  # (K,)

    return h_t, logA, mu, sigma


@torch.no_grad()
def alpha_prior_from_logA(alpha_prev: torch.Tensor, logA: torch.Tensor):
    # alpha_prev: (1,K) log prob
    # logA:       (1,K,K) log prob over next-state (row-wise)
    a = torch.logsumexp(alpha_prev.unsqueeze(-1) + logA, dim=1)  # (1,K)
    return a


@torch.no_grad()
def softmax_np(alpha_log: torch.Tensor):
    return torch.softmax(alpha_log, dim=-1).squeeze(0).detach().cpu().numpy()


# -----------------------------
# 一次遍历：strict-prior / posterior / one-step-ahead(t+1) / h_t
# -----------------------------
@torch.no_grad()
def infer_all(model: SSM.SwitchingSSM,
              X: np.ndarray,
              y: np.ndarray,
              idx: pd.DatetimeIndex,
              asset_id: int,
              device: torch.device):
    """
    返回（未做映射重排）：
      prior_pi, prior_label
      mix_pi,   mix_label, mix_mu, mix_sigma               (t 时刻后验)
      pred_pi,  pred_mu,  pred_sigma                       (t+1 时刻一步预测；第0行 NaN)
      h_all                                               （严格因果隐状态）
    """
    K = model.K
    T = X.shape[0]

    prior_pi = np.zeros((T, K), dtype=np.float32)
    prior_label = np.zeros((T,), dtype=np.int64)

    mix_pi = np.zeros((T, K), dtype=np.float32)
    mix_label = np.zeros((T,), dtype=np.int64)
    mix_mu = np.zeros((T, K), dtype=np.float32)
    mix_sigma = np.zeros((T, K), dtype=np.float32)

    pred_pi = np.full((T, K), np.nan, dtype=np.float32)
    pred_mu = np.full((T, K), np.nan, dtype=np.float32)
    pred_sigma = np.full((T, K), np.nan, dtype=np.float32)

    h_all = np.zeros((T, model.h_dim), dtype=np.float32)

    device = torch.device(device)

    # alpha0：初始 logpi
    alpha0 = model.logpi0.log_softmax(dim=-1).view(1, K)
    alpha_prev_prior = alpha0.clone()
    alpha_prev_post = alpha0.clone()

    h_prev = torch.zeros(1, model.h_dim, device=device)

    for t in range(T):
        # 单步：先更新 h_t & logA
        h_t, logA_t, mu_t, sigma_t = step_core(model, X[t], asset_id, h_prev, device)
        h_all[t] = h_t.squeeze(0).detach().cpu().numpy()

        # ---- strict prior：不使用 y_t，只有 alpha_prev_prior + logA_t ----
        alpha_prior_strict = alpha_prior_from_logA(alpha_prev_prior, logA_t)
        pi_prior = softmax_np(alpha_prior_strict)
        prior_pi[t] = pi_prior
        prior_label[t] = int(np.argmax(pi_prior))
        alpha_prev_prior = alpha_prior_strict  # 继续严格先验递推

        # ---- posterior：用 y_t 更新 ----
        alpha_prior_post = alpha_prior_from_logA(alpha_prev_post, logA_t)
        alpha_post, pi_post = SSM.online_update_with_y(model, float(y[t]), h_t, alpha_prior_post)
        mix_pi[t] = pi_post
        mix_label[t] = int(np.argmax(pi_post))
        mix_mu[t] = mu_t
        mix_sigma[t] = sigma_t
        alpha_prev_post = alpha_post  # 后验递推

        # ---- one-step-ahead：t+1 的先验预测 ----
        if t + 1 < T:
            h_next, logA_next, mu_next, sigma_next = step_core(model, X[t + 1], asset_id, h_t, device)
            alpha_prior_next = alpha_prior_from_logA(alpha_post, logA_next)
            pred_pi[t + 1] = softmax_np(alpha_prior_next)
            pred_mu[t + 1] = mu_next
            pred_sigma[t + 1] = sigma_next

        h_prev = h_t

    return prior_pi, prior_label, mix_pi, mix_label, mix_mu, mix_sigma, pred_pi, pred_mu, pred_sigma, h_all


# -----------------------------
# 映射重排：用 E[y|k] 固定 regime 顺序（让第1列永远 bull-ish）
# -----------------------------
def apply_order(arr: np.ndarray, order: np.ndarray):
    if arr.ndim != 2:
        raise ValueError("apply_order 只支持二维数组 (T,K)")
    return arr[:, order]


# -----------------------------
# 用训练段 posterior gamma 的 E[y|k] 确定 regime 顺序
# -----------------------------
@torch.no_grad()
def infer_regime_order(model: SSM.SwitchingSSM,
                       csv_paths: list[str],
                       feature_cols: list[str],
                       horizon: int,
                       device: torch.device,
                       train_start: str | None,
                       train_end: str | None,
                       max_total_steps: int = 50000):
    """
    返回 order：长度 K，按 mean_y 降序排列（order[0] bull-ish）
    """
    K = model.K
    sum_wy = np.zeros(K, dtype=np.float64)
    sum_w = np.zeros(K, dtype=np.float64)
    total = 0

    ts = pd.to_datetime(train_start) if train_start else None
    te = pd.to_datetime(train_end) if train_end else None

    for aid, csv_path in enumerate(csv_paths):
        df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date").sort_index()
        X, y, idx, _, _ = SSM.causal_rolling_normalize(df, feature_cols, window=OUTER_WIN, horizon=horizon)

        if ts is not None and te is not None:
            mask = (idx >= ts) & (idx <= te)
            if mask.sum() == 0:
                continue
            X = X[mask]
            y = y[mask]

        # posterior filtering
        h_prev = torch.zeros(1, model.h_dim, device=device)
        alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)

        for t in range(len(y)):
            h_t, logA_t, _, _ = step_core(model, X[t], aid, h_prev, device)
            alpha_prior = alpha_prior_from_logA(alpha_prev, logA_t)
            alpha_post, pi_post = SSM.online_update_with_y(model, float(y[t]), h_t, alpha_prior)

            sum_wy += pi_post * float(y[t])
            sum_w += pi_post

            h_prev, alpha_prev = h_t, alpha_post
            total += 1
            if total >= max_total_steps:
                break
        if total >= max_total_steps:
            break

    mean_y = sum_wy / (sum_w + 1e-8)
    order = np.argsort(-mean_y)  # 降序：0号是 mean_y 最大的（bull-ish）
    print("[Regime order] mean_y =", mean_y, "order =", order)
    return order


# -----------------------------
# 单资产推断 + 写回 CSV + 保存 h_t + 画图
# -----------------------------
def process_one_asset(csv_path: str,
                      out_dir: str,
                      model: SSM.SwitchingSSM,
                      asset_id: int,
                      device: torch.device,
                      feature_cols: list[str] | None,
                      K: int,
                      horizon: int,
                      order: np.ndarray):
    df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date").sort_index()
    feat_cols = feature_cols if feature_cols is not None else [c for c in df.columns if c != "adjopen"]

    # 注意：现在 causal_rolling_normalize 返回 4 个值
    X_all, y_all, idx_all, _, _ = SSM.causal_rolling_normalize(df, feat_cols, window=OUTER_WIN, horizon=horizon)

    (prior_pi, prior_label,
     mix_pi, mix_label, mix_mu, mix_sigma,
     pred_pi, pred_mu, pred_sigma,
     h_all) = infer_all(model, X_all, y_all, idx_all, asset_id, device)

    # 映射重排：让第1列永远是 bull-ish
    prior_pi = apply_order(prior_pi, order)
    prior_label = np.argmax(prior_pi, axis=1).astype(np.int64)

    mix_pi = apply_order(mix_pi, order)
    mix_label = np.argmax(mix_pi, axis=1).astype(np.int64)
    mix_mu = apply_order(mix_mu, order)
    mix_sigma = apply_order(mix_sigma, order)

    pred_pi = apply_order(pred_pi, order)
    pred_mu = apply_order(pred_mu, order)
    pred_sigma = apply_order(pred_sigma, order)

    out = df.copy()

    for k in range(K):
        out.loc[idx_all, f"prior_pi_{k+1}"] = prior_pi[:, k]
        out.loc[idx_all, f"mix_pi_{k+1}"] = mix_pi[:, k]
        out.loc[idx_all, f"mix_mu_{k+1}"] = mix_mu[:, k]
        out.loc[idx_all, f"mix_sigma_{k+1}"] = mix_sigma[:, k]
        out.loc[idx_all, f"pred_pi_{k+1}"] = pred_pi[:, k]
        out.loc[idx_all, f"pred_mu_{k+1}"] = pred_mu[:, k]
        out.loc[idx_all, f"pred_sigma_{k+1}"] = pred_sigma[:, k]

    out.loc[idx_all, "prior_label"] = prior_label
    out.loc[idx_all, "mix_label"] = mix_label

    base = os.path.basename(csv_path).replace(".csv", "")
    os.makedirs(out_dir, exist_ok=True)

    # 保存连续隐状态 h_t（严格先验递推得到）
    hidden_path = os.path.join(out_dir, f"{base}_ssm_hidden.pt")
    torch.save({"h": torch.tensor(h_all, dtype=torch.float32),
                "date_idx": idx_all.to_numpy()},
               hidden_path)

    # 绘图：纵轴 adjopen(t)，背景 prior_label
    fig_path = os.path.join(out_dir, f"{base}_regime.png")
    plot_adjopen_with_labels(idx_all, out.loc[idx_all, "adjopen"].values, prior_label, fig_path)

    # 保存写回 CSV
    save_csv = os.path.join(out_dir, os.path.basename(csv_path))
    out.to_csv(save_csv, date_format="%Y-%m-%d")
    return save_csv, fig_path, hidden_path


# -----------------------------
# 训练：给 SSM.main 加 horizon 补丁
# -----------------------------
def train_ssm_with_horizon(csv_paths,
                           feature_cols,
                           out_dir_model: str,
                           K: int,
                           horizon: int,
                           hyperparam_grid: dict | None,
                           device_str: str):
    orig = SSM.causal_rolling_normalize

    def wrapped(df, feat_cols, window=240, horizon=horizon):
        return orig(df, feat_cols, window=window, horizon=horizon)

    SSM.causal_rolling_normalize = wrapped
    try:
        SSM.main(
            csv_paths,
            feature_cols=feature_cols,
            out_dir=out_dir_model,
            K=K,
            device_str=device_str,
            hyperparam_grid=hyperparam_grid,
        )
    finally:
        SSM.causal_rolling_normalize = orig


# ============================================================
# 主入口：full_pipeline
# ============================================================
def full_pipeline(KD_path: str,
                  logger,
                  K: int = 2,
                  horizon: int = 1,
                  do_train: bool = True,
                  hyperparam_grid: dict | None = None,
                  max_map_steps: int = 50000):
    """
    调用方式：
      full_pipeline(KD_path)

    路径从 utils.config 读取：
      - 股票池：config.dataset['stocks_path']
      - 特征CSV目录：config.dataset['data_SSM_path']
      - 输出目录：config.dataset['data_path']（写回 CSV/图片/pt）
      - 模型目录：KD_path/SSM（保存 best_multi.pth）
      - 映射使用训练区间：config.train_start_date / config.train_end_date
    """
    import utils.config as config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    stock_file = config.dataset["stocks_path"]
    data_dir = config.dataset["data_SSM_path"]
    out_dir_out = config.dataset["data_path"]

    out_dir_model = os.path.join(KD_path, "SSM")
    os.makedirs(out_dir_model, exist_ok=True)
    ckpt_path = os.path.join(out_dir_model, "best_multi.pth")

    with open(stock_file, "r") as f:
        codes = [line.strip() for line in f if line.strip()]
    if len(codes) == 0:
        raise ValueError("股票池为空")

    csv_paths = [os.path.join(data_dir, f"{c}.csv") for c in codes]

    # ---------- 训练（可选） ----------
    if do_train:
        if hyperparam_grid is None:
            hyperparam_grid = {
                "hidden_dim":    [16],
                "asset_emb_dim": [8],
                "kappa_sticky":  [0],
                "lambda_switch": [0.3],
            }
        train_ssm_with_horizon(
            csv_paths=csv_paths,
            feature_cols=FEATURE_NAMES,
            out_dir_model=out_dir_model,
            K=K,
            horizon=horizon,
            hyperparam_grid=hyperparam_grid,
            device_str=device_str,
        )

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到 {ckpt_path}（do_train={do_train}）")

    # ---------- 确定 x_dim ----------
    df0 = pd.read_csv(csv_paths[0], parse_dates=["Date"], index_col="Date").sort_index()
    feat_cols = FEATURE_NAMES if FEATURE_NAMES is not None else [c for c in df0.columns if c != "adjopen"]
    X0, _, idx0, _,_ = SSM.causal_rolling_normalize(df0, feat_cols, window=OUTER_WIN, horizon=horizon)
    x_dim = X0.shape[1]

    # ---------- 加载 best ----------
    model, hps = load_best_model(ckpt_path, x_dim=x_dim, K=K, num_assets=len(codes), device=device)
    logger.info(f"[Load best] {ckpt_path}")
    logger.info(f"[Hyperparams] {hps}")
    logger.info(f"horizon:{horizon}")

    # ---------- 映射重排（语义稳定） ----------
    train_start = getattr(config, "train_start_date", None)
    train_end = getattr(config, "train_end_date", None)
    order = infer_regime_order(
        model=model,
        csv_paths=csv_paths,
        feature_cols=feat_cols,
        horizon=horizon,
        device=device,
        train_start=train_start,
        train_end=train_end,
        max_total_steps=max_map_steps
    )

    # ---------- 推断 + 写回 ----------
    os.makedirs(out_dir_out, exist_ok=True)
    for aid, code in enumerate(codes):
        csv = os.path.join(data_dir, f"{code}.csv")
        save_csv, fig_path, hidden_path = process_one_asset(
            csv_path=csv,
            out_dir=out_dir_out,
            model=model,
            asset_id=aid,
            device=device,
            feature_cols=feat_cols,
            K=K,
            horizon=horizon,
            order=order,
        )
        logger.info(f"[Done] {code} -> {save_csv} | {fig_path} | {hidden_path}")


# if __name__ == "__main__":
#     KD_path = "checkpoints/CN_wind_复权"
#     full_pipeline(KD_path, logger, K=2, horizon=10, do_train=True)
