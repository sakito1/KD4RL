# dump_gmm_to_csv.py
import os, argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
# 引用你提供的 SSM 模型实现
from SSM_model import (
    SwitchingSSM,
    causal_rolling_normalize,
    infer_online_gamma_asset,
    main as train_ssm,  # ⭐ 新增：训练入口

)
try:
    import utils.config as config
    FEATURE_NAMES = config.dataset["features_name"]
    TRAIN_START = config.train_start_date
    TEST_END    = config.test_end_date
    OUTER_WIN   = getattr(config, "outer_window", 240)
except Exception:
    FEATURE_NAMES = None
    TRAIN_START, TEST_END, OUTER_WIN = None, None, 60

def plot_cumret_with_sigma_regime(dates, y, mix_pi_1, threshold, outpath):
    """
    仿照原始风格:
    - 使用 ssm_y 画累计收益曲线
    - 用 sigma[:,0] > threshold 得到 labels01 (0=牛,1=熊)
    - 按 labels01 画绿色/红色背景色块
    """
    if y is None or mix_pi_1 is None or len(y) == 0:
        return

    dates = pd.to_datetime(dates)
    y = np.asarray(y).reshape(-1)
    mix_pi_1 = np.asarray(mix_pi_1)

    # 生成 0/1 标签：0=牛(绿), 1=熊(红)
    labels01 = (mix_pi_1 > threshold).astype(int)

    # 累计收益：y 是 log-return
    cum = np.exp(np.cumsum(y)) - 1.0

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, cum, lw=1.5, label='Cumulative return', color='black')

    # 色块颜色：牛=绿，熊=红（带透明度）
    colors = {
        0: (0.1, 0.7, 0.1, 0.15),  # 牛
        1: (0.9, 0.1, 0.1, 0.15),  # 熊
    }

    if len(labels01) > 0:
        cur = labels01[0]
        start = 0
        for i in range(1, len(labels01)):
            if labels01[i] != cur:
                if cur in colors:
                    ax.axvspan(dates[start], dates[i - 1], color=colors[cur], linewidth=0)
                start = i
                cur = labels01[i]
        # 最后一段收尾
        if cur in colors:
            ax.axvspan(dates[start], dates[-1], color=colors[cur], linewidth=0)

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

def load_best_model(ckpt_path: str, x_dim: int, K: int, num_assets: int, device: torch.device):
    """按 ckpt 中保存的超参数构建模型并加载最优权重"""
    ck = torch.load(ckpt_path, map_location=device)
    hps = ck.get("hyperparams", {})

    h_dim         = int(hps.get("hidden_dim", 32))
    asset_emb_dim = int(hps.get("asset_emb_dim", 8))
    kappa_sticky  = float(hps.get("kappa_sticky", 2.0))

    m = SwitchingSSM(
        x_dim=x_dim,
        h_dim=h_dim,
        K=K,
        num_assets=num_assets,
        asset_emb_dim=asset_emb_dim,
        kappa_sticky=kappa_sticky,
    ).to(device)

    # 兼容两种保存风格
    state = ck["model_state"] if "model_state" in ck else ck
    m.load_state_dict(state, strict=False)
    m.eval()
    return m

# ============ 新增：逐时间步 h_t 推断（不写回 CSV，只用于张量保存） ============

def infer_hidden_asset(model: SwitchingSSM, X_all: np.ndarray, asset_id: int, device: torch.device):
    """
    对单资产的因果归一化特征 X_all 推断每个时间步的连续隐状态 h_t.

    X_all:   (T, x_dim)
    asset_id: 该资产在 multi-asset 模型中的 index

    返回:
        h_np: (T, h_dim)
    """
    model.eval()
    with torch.no_grad():
        X = torch.tensor(X_all, dtype=torch.float32, device=device)  # (T, D)
        T, D = X.shape

        a = torch.tensor([asset_id], dtype=torch.long, device=device)  # (1,)
        e = model.asset_emb(a)                                        # (1, E)

        H = model.h_dim
        h_t = torch.zeros(1, H, device=device)  # (1, H)
        h_list = []

        for t in range(T):
            inp = torch.cat([X[t:t + 1, :], e], dim=-1)  # (1, D+E)
            h_t = model.gru_cell(inp, h_t)               # (1, H)
            h_list.append(h_t.squeeze(0).cpu().numpy())

        h_np = np.stack(h_list, axis=0)  # (T, H)
    return h_np

def dump_one_asset(cun_path, csv_path: str, model: SwitchingSSM, asset_id: int, device: torch.device,
                   feature_cols, sigma_floor: float, K: int,
                   out_suffix: str = ""):
    """
    读取单资产 CSV，因果归一化 -> 在线推断 -> 写回 mix_* 列
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date").sort_index()
    # # 截取训练开始~测试结束（可按需修改）
    # if TRAIN_START is not None and TEST_END is not None:
    #     df = df[(df.index >= TRAIN_START) & (df.index <= TEST_END)]

    # 构造 X, y（y_t = log(adjopen_{t+1}/adjopen_t)）
    feat_cols = feature_cols if feature_cols is not None else [c for c in df.columns if c != "adjopen"]
    X_all, y_all, idx_all = causal_rolling_normalize(df, feat_cols, window=OUTER_WIN)


    # ---- 2) 连续隐状态 h_t (T,h_dim) + 日期 ----
    h_all = infer_hidden_asset(model, X_all, asset_id, device)  # (T, H)
    H = h_all.shape[1]

    # 每只股票单独保存一个 .pt 文件
    os.makedirs(cun_path, exist_ok=True)
    base = os.path.basename(csv_path).replace(".csv", "")
    hidden_path = os.path.join(cun_path, f"{base}_ssm_hidden.pt")

    # 注意：这里直接保存 (T,H) 和 date_idx，时间顺序与 idx_all 一致
    torch.save(
        {
            "h": torch.tensor(h_all, dtype=torch.float32),  # (T, H)
            "date_idx": idx_all.to_numpy(),  # DatetimeIndex -> numpy
        },
        hidden_path,
    )

    # 在线（因果）推断：返回 (T,K) 的 gamma/mu/sigma
    gamma, labels, mu, sigma = infer_online_gamma_asset(
        model, X_all, y_all, asset_id, device, bull_bear=None, return_mu_sigma=True
    )
    # 数值安全
    sigma = np.maximum(sigma, sigma_floor)

    # 写回到 df：按 idx_all 对齐
    out = df.copy()
    # 先清理旧列（避免重复写入）
    for pref in ["mix_pi_", "mix_mu_", "mix_sigma_"]:
        for k in range(1, K+1):
            col = f"{pref}{k}"
            if col in out.columns: out.drop(columns=[col], inplace=True)

    gdf = pd.DataFrame(index=idx_all)
    # 写入 y（log-return）
    gdf["ssm_y"] = y_all.reshape(-1)

    for k in range(K):
        gdf[f"mix_pi_{k+1}"]    = gamma[:, k]
        gdf[f"mix_mu_{k+1}"]    = mu[:, k]
        gdf[f"mix_sigma_{k+1}"] = sigma[:, k]

    # 合并（只覆盖 idx_all 范围）
    out.loc[idx_all, gdf.columns] = gdf.values
    fig_path = os.path.join(
        cun_path,
        os.path.basename(csv_path).replace(".csv", "_regime.png")
    )

    plot_cumret_with_sigma_regime(
        dates=idx_all,
        y=y_all,
        mix_pi_1=gdf['mix_pi_1'],
        threshold=0.5,  # 阈值可调，比如 0.4 / 0.6
        outpath=fig_path,
    )

    # 保存；默认就地覆盖（你也可以改成 *_with_gmm.csv 以便保留原文件）
    save_path = os.path.join(cun_path, os.path.basename(csv_path))
    out.to_csv(save_path, date_format="%Y-%m-%d")
    return save_path

def run_ssm_gmm_pipeline(
    stock_file: str,
    data_dir: str,
    out_dir_model: str,
    out_dir_gmm: str,
    hyperparam_grid: dict | None = None,
    K: int = 2,
    sigma_floor: float = 1e-14,
    device_str: str = "cuda",
):
    """
    一条龙 pipeline：
      1) 用 stock_file + data_dir 构造 csv_paths
      2) 调用 SSM_model.main(...) 训练 SSM + 网格搜索，保存 best_multi.pth 到 out_dir_model
      3) 加载 best_multi.pth，对每只资产：
         - 因果归一化
         - 在线推断得到 mix_pi_k / mix_mu_k / mix_sigma_k
         - 写回到 out_dir_gmm 目录下的 CSV
         - 同时保存 SSM 隐状态 .pt 文件
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    # ---------- 1. 股票池 & csv_paths ----------
    with open(stock_file) as f:
        codes = [line.strip() for line in f if line.strip()]
    if len(codes) == 0:
        raise ValueError(f"股票池 {stock_file} 为空")

    csv_paths = [os.path.join(data_dir, f"{code}.csv") for code in codes]

    # ---------- 2. 训练多资产 SSM（含超参搜索），保存 best_multi.pth ----------
    if hyperparam_grid is None:
        # 默认搜索空间，你可以按需要调整
        hyperparam_grid = {
            "stride":        [8],
            "hidden_dim":    [32],
            "asset_emb_dim": [4, 8, 16],
            "kappa_sticky":  [1.0, 2.0, 4.0],
            "lambda_switch": [0.3, 1.0],
        }

    print("[Pipeline] Start training SSM with grid search ...")
    train_ssm(
        csv_paths,
        feature_cols=FEATURE_NAMES,
        out_dir=out_dir_model,
        device_str=device_str,
        hyperparam_grid=hyperparam_grid,
    )
    ckpt_path = os.path.join(out_dir_model, "best_multi.pth")
    print(f"[Pipeline] Finished training. Best ckpt = {ckpt_path}")

    # ---------- 3. 用 best_multi.pth 生成 GMM 参数并写回 ----------
    os.makedirs(out_dir_gmm, exist_ok=True)

    # 3.1 从任意一只资产确定 x_dim
    sample_csv = os.path.join(data_dir, f"{codes[0]}.csv")
    df0 = pd.read_csv(sample_csv, parse_dates=["Date"], index_col="Date").sort_index()
    feat_cols = FEATURE_NAMES
    X0, _, _ = causal_rolling_normalize(df0, feat_cols, window=OUTER_WIN)
    x_dim = X0.shape[1]

    # 3.2 构建模型并加载最优权重
    model = load_best_model(
        ckpt_path,
        x_dim=x_dim,
        K=K,
        num_assets=len(codes),
        device=device,
    )

    # 3.3 逐资产推断并写回
    for aid, code in enumerate(codes):
        csv = os.path.join(data_dir, f"{code}.csv")
        save_path = dump_one_asset(
            out_dir_gmm,
            csv,
            model,
            aid,
            device,
            feat_cols,
            sigma_floor,
            K,
        )
        print(f"[Pipeline] {code}: 写回 {save_path}")

def GMM_pipeline(KD_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stock_file = config.dataset['stocks_path']
    data_dir   = config.dataset['data_SSM_path']
    out_dir_model       = os.path.join(KD_path,'SSM')
    out_dir_gmm = config.dataset['data_path']

    hyperparam_grid = {
        "stride":        [8],
        "hidden_dim":    [32],
        "asset_emb_dim": [4, 8, 16],
        "kappa_sticky":  [1.0, 2.0, 4.0],
        "lambda_switch": [0.3, 1.0],
    }

    run_ssm_gmm_pipeline(
        stock_file=stock_file,
        data_dir=data_dir,
        out_dir_model=out_dir_model,
        out_dir_gmm=out_dir_gmm,
        hyperparam_grid=hyperparam_grid,
        K=2,
        sigma_floor=1e-14,
        device_str="cuda",
    )


