import torch
import pandas as pd
import os
import numpy as np
from SSM_model import *  # 假设模型代码保存在 SSM_model.py 文件中

def main():
    # 在这里直接设置所有的参数
    path = 'Dataset/Nas100数据/feature'
    with open('utils/NAS100_pool.txt') as f:
        stock_names = [line.strip() for line in f.readlines()]
        stocks = [os.path.join(path, line.strip() + '.csv') for line in stock_names]
    csv_paths = stocks  # 资产数据文件路径列表
    num_assets = len(csv_paths)
    model_path = '/home/tongwenxuan/KD4RL/ssm_multi_outputs_nas/best_multi.pth'  # 训练好的模型文件路径
    output_dir = '/ssm_multi_outputs_nas/labels'  # 生成的牛熊标签保存路径
    bull_bear = [0, 1]  # 牛熊市场的标签映射，默认为 [0, 1]
    os.makedirs(output_dir, exist_ok=True)
    # 设置设备（GPU 或 CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 处理数据：多资产处理
    all_X, all_y, all_dx = [], [], []
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date").sort_index()
        X, y, idx = causal_rolling_normalize(df, FEATURE_NAMES, window=240)  # 根据实际需要调整 window
        all_X.append(X)
        all_y.append(y)
        all_dx.append(idx)

    # 加载训练好的模型
    model = SwitchingSSM(x_dim=all_X[0].shape[1], h_dim=32, K=2, num_assets=num_assets, asset_emb_dim=8,
                         kappa_sticky=2.0).to(device)  # 根据需要调整参数
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()



    # 生成牛熊标签并保存
    for asset_id, (X, y, idx) in enumerate(zip(all_X, all_y, all_dx)):
        print(f"正在处理资产 {stock_names[asset_id]}...")

        # 用于生成牛熊标签的函数
        T, D = X.shape
        K = model.K  # Regimes count (牛市和熊市为 K=2)

        h_prev = torch.zeros(1, model.h_dim, device=device)  # 初始化隐状态
        alpha_prev = model.logpi0.log_softmax(dim=-1).view(1, K)  # 初始化 alpha（先验）

        gamma_list = []  # 存储每个时间步的后验概率
        for t in range(T):
            step = online_predict_regime_multi(model, X[t], asset_id, h_prev, alpha_prev, device)
            h_t, a_pr = step["h_t"], step["alpha_prior"]
            a_post, regime_post = online_update_with_y(model, float(y[t]), h_t, a_pr)
            gamma_list.append(regime_post)
            h_prev, alpha_prev = h_t, a_post

        gamma_online = np.vstack(gamma_list)  # (T, K) 每个时间步的后验概率
        labels = gamma_online.argmax(axis=1)  # (T,) 取每个时间步最大后验概率对应的状态
        # 计算训练段的收益统计信息，并决定牛市和熊市
        stats_tr = compute_regime_ret_stats(y, gamma_online)
        bull_id, bear_id, means_tr, stds_tr, scores_tr = pick_bull_bear_from_stats(stats_tr)

        print(f"[Training] Bull regime ID: {bull_id}, Bear regime ID: {bear_id}")

        mapped = np.full_like(labels, -1)
        mapped[labels == bull_id] = 0  # 映射牛市为标签 0
        mapped[labels == bear_id] = 1  # 映射熊市为标签 1
        others = [k for k in range(K) if k not in (bull_id, bear_id)]
        code = 2
        for k in others:
            mapped[labels == k] = code  # 其他状态标签从 2 开始
            code += 1
        labels = mapped

        # 将结果保存到文件
        save_path = 'Dataset/Nas100数据/feature_abk'
        asset_name = os.path.basename(csv_paths[asset_id])  # 获取资产文件名
        save_df = pd.read_csv(os.path.join(save_path, asset_name), parse_dates=["Date"], index_col="Date")
        df_labels = pd.DataFrame(labels, index=save_df.index, columns=["Regime"])
        save_df = save_df.join(df_labels, how="left", on="Date")
        save_df.to_csv(f"Dataset/Nas100数据/feature_abk_abk/{asset_name}")
        print(f"牛熊标签已保存到")


if __name__ == "__main__":
    main()
