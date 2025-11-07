import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from matplotlib import pyplot as plt
from utils import config as config
from utils.PriceMatrix import Datamatrix_adjclose, Datamatrix_adjopen

TRANSACTION_COST_RATE=config.TRANSACTION_COST_RATE

# —— 工具函数 ——
def compute_log_returns(prices):
    return np.log(prices / prices.shift(1)).dropna()

#计算rt=(pt-pt-1)/pt-1
def compute_simple_returns(prices):
    return prices.pct_change()

def annualize_returns(mean_daily, periods_per_year=252):
    return mean_daily * periods_per_year

def annualize_volatility(daily_vol, periods_per_year=252):
    return daily_vol * np.sqrt(periods_per_year)

def calculate_transaction_costs(prev_weights, target_weights, prev_prices, current_prices,
                                transaction_cost_rate=TRANSACTION_COST_RATE):
    """计算交易成本，考虑因价格波动导致的权重偏离"""
    if prev_weights is None:
        # 首次交易，假设从全现金(权重为0)开始
        trades = target_weights
        # 计算交易成本
        return np.sum(trades) * transaction_cost_rate, trades
    elif target_weights is None:
        # 说明不做买卖交易，保持上一部分的持有情况，但是随着价格变动，权重会发生变化
        price_changes = current_prices / prev_prices
        current_weights = prev_weights * price_changes
        current_weights = current_weights / np.sum(current_weights)  # 归一化
        # 计算交易成本
        return 0, current_weights
    else:
        price_changes = current_prices / prev_prices
        current_weights = prev_weights * price_changes
        current_weights = current_weights / np.sum(current_weights)  # 归一化
        # 计算从当前实际权重调整到目标权重所需的交易
        trades = np.abs(target_weights - current_weights)
        # 计算交易成本
        return np.sum(trades) * transaction_cost_rate, target_weights


def anticor(prices: pd.DataFrame, window: int = 30) -> pd.DataFrame:

    n, m = prices.shape
    # initialize weights equally
    weights = np.ones(m) / m
    W = []

    # compute price relatives
    R = prices.values[1:] / prices.values[:-1]
    # 添加微小噪声防止完全不变的价格
    epsilon = 1e-10
    R += np.random.uniform(-epsilon, epsilon, R.shape)
    # iterate over time
    for t in range(window, n - 1):
        # matrices for two consecutive windows
        R1 = R[t - 2*window:t-window]
        R2 = R[t-window:t]

        # 计算均值（添加稳定性处理）
        mu1 = np.nanmean(R1, axis=0)
        mu2 = np.nanmean(R2, axis=0)

        # compute covariance and correlation
        C = np.cov(R1, rowvar=False)
        std1 = np.sqrt(np.diag(C))
        P = C / (std1[:, None] * std1[None, :])

        # 计算转移矩阵（带数值安全保护）
        transfer = np.zeros((m, m))
        valid_pairs = (mu1 < mu1[:, None]) & (mu2 > mu2[:, None])
        transfer[valid_pairs] = np.maximum(0, P[valid_pairs])

        # compute claim
        claim = transfer - transfer.T

        # update weights
        delta = claim.sum(axis=1)
        w_new = weights + delta
        # project onto simplex
        w_new = simplex_projection(w_new)
        weights = w_new
        W.append(weights.copy())

    result_idx = prices.index[window + 1:]
    return pd.DataFrame(W, index=result_idx, columns=prices.columns)


def simplex_projection(v: np.ndarray) -> np.ndarray:
    """
    Projects a vector v onto the probability simplex.
    """
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.where(u * np.arange(1, n + 1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0)

def run(cun_path, logger):
    # 配置日期
    start_train = config.train_start_date
    end_train = config.train_end_date
    start_test = config.test_start_date
    end_test = config.test_end_date

    # 股票列表
    with open(config.dataset['stocks_path']) as f:
        stocks = [line.strip() for line in f]

    # 全部需要的价格数据：从 start_test - 43 到 end_test
    # 先计算回滚窗口起始
    prices_full = Datamatrix_adjclose(
        file_paths=config.dataset['data_path'],
        stocks=stocks,
        start_date=start_train,  # buffer
        end_date=end_test
    )
    return_price = Datamatrix_adjopen(
        file_paths=config.dataset['data_path'],
        stocks=stocks,
        start_date=start_train,  # buffer
        end_date=end_test
    )

    cun_path = os.path.join(cun_path, "anticor")
    if not os.path.exists(cun_path):
        os.makedirs(cun_path)
    # 定位索引
    full_index = prices_full.index
    end_test = full_index[-1]
    # 获取 start_test 和 end_test 的整数位置
    start_pos = full_index.get_loc(start_test)
    end_pos = full_index.get_loc(end_test)
    index_list = full_index.tolist()

    # 2. 初始化策略
    weights_df=anticor(prices_full, window=config.anticor_window_size)
    # 整理权重 DataFrame
    weights_df = weights_df.loc[start_test:end_test]
    weight_records = []
    transaction_costs = []
    prev_weights = None
    prev_prices = prices_full.iloc[start_pos - 1, :]
    for current_date in range(start_pos, end_pos + 1, 1):
        day = index_list[current_date]
        current_prices = return_price.loc[day, :]
        if (current_date-start_pos)%30==0:# 每一次mvo持续决策一周交易日
            # 最大夏普权重
            w=weights_df.loc[day]
        else:
            w = None
        # 计算交易成本，考虑价格波动导致的权重偏离
        cost, true_w = calculate_transaction_costs(prev_weights, w, prev_prices, current_prices)
        transaction_costs.append({'date': day, 'cost': cost})
        # 更新前一天权重和价格
        weight_records.append(true_w.rename(day))
        prev_weights = true_w
        prev_prices = current_prices
    # 计算交易成本 DataFrame
    costs_df = pd.DataFrame(transaction_costs).set_index('date')
    wdf = pd.DataFrame(weight_records).sort_index()
    costs_df = costs_df.reindex(wdf.index).fillna(0)  # 确保日期对齐
    # 计算开盘收益率（假设 Datamatrix 为开盘价）
    returns = compute_simple_returns(return_price).iloc[start_pos:,:].shift(-1)


    portfolio_returns = (wdf * returns).sum(axis=1)-costs_df['cost']

    # 净值曲线
    wealth_index = (1 + portfolio_returns).cumprod()

    # 绩效指标
    ann_return = annualize_returns(portfolio_returns.mean())
    ann_vol = annualize_volatility(portfolio_returns.std())
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    max_dd = ((wealth_index / wealth_index.cummax()) - 1).min()
    cum_return = wealth_index.iloc[-1] - 1


    # 输出指标
    logger.info("\n====== 测试区间绩效 ======")
    logger.info("基线策略：anticor")
    logger.info(f"累计收益: {cum_return:.2%}")
    logger.info(f"年化收益: {ann_return:.2%}")
    logger.info(f"年化波动率: {ann_vol:.2%}")
    logger.info(f"夏普比率: {sharpe:.2f}")
    logger.info(f"最大回撤: {abs(max_dd):.2%}")

    # 绘图
    plt.figure(figsize=(10, 5))
    plt.plot(wealth_index, label="anticor Portfolio")
    plt.title("Cumulative Return (Open-to-Open)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cun_path, 'value.png'))
    # 资产权重随时间变化
    plt.figure(figsize=(15, 6))
    wdf.plot(kind='area', stacked=True, title="Asset Allocation Over Time", figsize=(15, 6))
    plt.xlabel("Date")
    plt.ylabel("Weight")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(cun_path, 'asset_allocation.png'))
    plt.close()
    # 保存结果
    wdf.to_csv(os.path.join(cun_path, "daily_weights.csv"))
    pd.DataFrame({
        "portfolio_value": wealth_index,
        "daily_return": portfolio_returns
    }).to_csv(os.path.join(cun_path,"portfolio_performance.csv"))