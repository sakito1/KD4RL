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
    else:
        # 计算当前实际权重（考虑价格变动）
        price_changes = current_prices / prev_prices
        current_weights = prev_weights * price_changes
        current_weights = current_weights / np.sum(current_weights)  # 归一化

        # 计算从当前实际权重调整到目标权重所需的交易
        trades = np.abs(target_weights - current_weights)
    # 计算交易成本
    return np.sum(trades) * transaction_cost_rate


def buy_and_hold_weights(prices: pd.DataFrame, initial_weights: np.ndarray = None) -> pd.DataFrame:
    """
    Calculates Buy and Hold portfolio weights over time as asset prices evolve.

    Parameters:
    - prices: DataFrame of historical prices (index = dates, columns = asset ticks)
    - initial_weights: 1D array of initial portfolio weights. If None, equal weights are used.

    Returns:
    - DataFrame of portfolio weights over time (same index and columns as prices)
    """
    # Number of assets
    n_assets = prices.shape[1]
    # Set initial weights to equal if not provided
    if initial_weights is None:
        initial_weights = np.ones(n_assets) / n_assets
    else:
        initial_weights = np.array(initial_weights)
        initial_weights = initial_weights / initial_weights.sum()

    # Compute initial holdings: allocate total capital = 1
    # holdings_i = weight_i / price_i0
    init_prices = prices.iloc[0].values
    holdings = initial_weights / init_prices

    # Calculate daily portfolio values per asset
    # asset_values[t, i] = holdings[i] * prices.iloc[t, i]
    asset_values = prices.multiply(holdings, axis=1)

    # Compute total portfolio value each day
    total_value = asset_values.sum(axis=1)

    # Weights over time: asset_values.div(total_value, axis=0)
    weights_over_time = asset_values.div(total_value, axis=0)

    return weights_over_time


def run(cun_path, logger):
    # 配置日期
    start_train = config.train_start_date
    end_train = config.train_end_date
    start_test = config.test_start_date
    end_test = config.test_end_date

    # 股票列表
    with open(config.dataset['stocks_path']) as f:
        stocks = [line.strip() for line in f]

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

    cun_path = os.path.join(cun_path, "BH")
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
    weights_df=buy_and_hold_weights(prices_full.loc[start_test:end_test,:])
    # 整理权重 DataFrame
    weights_df = weights_df.loc[start_test:end_test]

    transaction_costs = []
    prev_weights = None
    prev_prices = prices_full.iloc[start_pos - 1, :]
    for current_date in range(start_pos, end_pos + 1, 1):
        day = index_list[current_date]
        current_prices = return_price.loc[day, :]
        w=weights_df.loc[day]
        # 计算交易成本，考虑价格波动导致的权重偏离
        cost = calculate_transaction_costs(prev_weights, w, prev_prices, current_prices)
        transaction_costs.append({'date': day, 'cost': cost})
        # 更新前一天权重和价格
        prev_weights = w
        prev_prices = current_prices

    # 计算交易成本 DataFrame,佐证了交易成本计算正确
    costs_df = pd.DataFrame(transaction_costs).set_index('date')
    costs_df = costs_df.reindex(weights_df.index).fillna(0)  # 确保日期对齐
    # 计算开盘收益率（假设 Datamatrix 为开盘价）
    returns = compute_simple_returns(return_price).iloc[start_pos:,:].shift(-1)


    portfolio_returns = (weights_df * returns).sum(axis=1)-costs_df['cost']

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
    logger.info("基线策略：Buy and Hold")
    logger.info(f"累计收益: {cum_return:.2%}")
    logger.info(f"年化收益: {ann_return:.2%}")
    logger.info(f"年化波动率: {ann_vol:.2%}")
    logger.info(f"夏普比率: {sharpe:.2f}")
    logger.info(f"最大回撤: {abs(max_dd):.2%}")

    # 绘图
    plt.figure(figsize=(10, 5))
    plt.plot(wealth_index, label="BH Portfolio")
    plt.title("Cumulative Return (Open-to-Open)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cun_path, 'value.png'))
    plt.close()
    # 资产权重随时间变化
    plt.figure(figsize=(15, 6))
    weights_df.plot(kind='area', stacked=True, title="Asset Allocation Over Time", figsize=(15, 6))
    plt.xlabel("Date")
    plt.ylabel("Weight")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(cun_path, 'asset_allocation.png'))
    plt.close()
    # 保存结果
    weights_df.to_csv(os.path.join(cun_path, "daily_weights.csv"))
    pd.DataFrame({
        "portfolio_value": wealth_index,
        "daily_return": portfolio_returns
    }).to_csv(os.path.join(cun_path,"portfolio_performance.csv"))