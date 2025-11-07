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
        # 计算当前实际权重（考虑价格变动），价格变动导致价值权重发生变化
        price_changes = current_prices / prev_prices
        current_weights = prev_weights * price_changes
        current_weights = current_weights / np.sum(current_weights)  # 归一化

        # 计算从当前实际权重调整到目标权重所需的交易
        trades = np.abs(target_weights - current_weights)
    # 计算交易成本
    return np.sum(trades) * transaction_cost_rate

'''
ucrp策略计算资产的收益率，跌的补，涨得扣，保证每个资产分配的权重(价值)是一样的
'''
class UCRP:
    def __init__(self):
        """初始化UCRP策略，不需要参数"""
        self.weights = None

    def fit(self, X):
        """
        拟合UCRP策略到历史数据

        参数:
        X: 历史收益率矩阵，形状为 (n_assets, n_periods)
        """
        n_assets = X.shape[1]
        # 初始化权重为均匀分布
        self.weights = np.ones(n_assets) / n_assets
        return self

    def predict(self, price,X,start_pos,end_pos):
        """
        使用UCRP策略预测资产分配

        参数:
        X: 历史收益率矩阵，形状为 (n_assets, n_periods)

        返回:
        cum_wealth: 累积财富
        daily_returns: 每日收益率
        """
        if self.weights is None:
            self.fit(X)
        prev_weights = None
        prev_prices = price.iloc[start_pos-1,:]
        full_index = price.index
        index_list = full_index.tolist()
        # 计算每日资产权重
        weights_matrix = np.tile(self.weights, (X.shape[0], 1))

        transaction_costs = []
        # 计算每日收益率
        for i in range(start_pos, end_pos+1, 1):
            day=index_list[i]
            current_prices = price.iloc[i, :]
            # 计算交易成本
            cost = calculate_transaction_costs(prev_weights, weights_matrix[i,:], prev_prices,current_prices)
            # 更新前一天权重和价格
            prev_weights = weights_matrix[i,:]
            prev_prices = current_prices
            transaction_costs.append({'date': day, 'cost': cost})
        # 计算交易成本 DataFrame
        costs_df = pd.DataFrame(transaction_costs).set_index('date')
        daily_returns = np.sum(X * weights_matrix, axis=1)-costs_df['cost']
        # 计算累积财富
        cum_wealth = np.cumprod(1 + daily_returns)

        return cum_wealth, daily_returns

    def get_weights(self):
        """获取当前资产权重"""
        return self.weights


# 使用示例
def run(cun_path, logger):

    # 配置日期
    start_train = config.train_start_date
    end_train = config.train_end_date
    start_test = config.test_start_date
    end_test = config.test_end_date

    # 股票列表
    with open(config.dataset['stocks_path']) as f:
        stocks = [i.strip() for i in f]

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
    cun_path = os.path.join(cun_path, "ucrp")
    if not os.path.exists(cun_path):
        os.makedirs(cun_path)
    # 获取完整 index
    full_index = prices_full.index
    end_test = full_index[-1]
    # 获取 start_test 和 end_test 的整数位置
    start_pos = full_index.get_loc(start_test)
    end_pos = full_index.get_loc(end_test)

    returns = compute_simple_returns(return_price).shift(-1)
    # 初始化并运行UCRP策略
    ucrp = UCRP()

    cum_wealth, daily_returns = ucrp.predict(prices_full,returns,start_pos,end_pos)
    # 净值曲线
    wealth_index = (1 + daily_returns).cumprod()

    # 绩效指标
    ann_return = annualize_returns(daily_returns.mean())
    ann_vol = annualize_volatility(daily_returns.std())
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    max_dd = ((wealth_index / wealth_index.cummax()) - 1).min()
    cum_return = wealth_index.iloc[-1] - 1


    # 输出指标
    logger.info("\n====== 测试区间绩效 ======")
    logger.info("基线策略：ucrp")
    logger.info(f"累计收益: {cum_return:.2%}")
    logger.info(f"年化收益: {ann_return:.2%}")
    logger.info(f"年化波动率: {ann_vol:.2%}")
    logger.info(f"夏普比率: {sharpe:.2f}")
    logger.info(f"最大回撤: {abs(max_dd):.2%}")

    # 绘图
    plt.figure(figsize=(10, 5))
    plt.plot(wealth_index, label="UCRP Portfolio")
    plt.title("Cumulative Return (Open-to-Open)")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(cun_path, 'value.png'))



