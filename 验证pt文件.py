import torch
device = torch.device("cpu")  # 或者 "cuda" 如果你有GPU支持
stock_file = 'utils/SH_pool.txt'


# 先预读一只资产，确定 x_dim
with open(stock_file) as f:
    codes = [line.strip() for line in f if line.strip()]
for code in codes:
    ck = torch.load(f"/home/tongwenxuan/KD4RL/Dataset/沪深数据/feature_gmm/{code}_ssm_hidden.pt", map_location=device)
    h = ck["h"]          # shape: (T, h_dim)
    date_idx = ck["date_idx"]  # numpy 的日期数组，对应 h 的时间维
    print(f'{code}:{date_idx[-1]}')