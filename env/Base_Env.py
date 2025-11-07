import numpy as np
from typing import List, Any
import pandas as pd
import matplotlib.pyplot as plt
import quantstats as qs
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import random
import gym
from gym import spaces
from utils import config
from utils.PriceMatrix import process_files
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")


class BaseEnv(gym.Env):
    """基于投资组合优化的强化学习环境（继承自OpenAI Gym）"""

    def __init__(self,
                 mode: str = "train",  # 环境模式：train/val/test
                 dataset: Any = config.dataset,  # 输入数据集对象
                 window_size: int = config.window_size,  # 时间窗口长度（历史观测天数）
                 start_date: str = None,  # 数据起始日期
                 end_date: str = None,  # 数据结束日期
                 initial_amount: int = config.initial_amount,  # 初始资金量
                 transaction_cost_pct: float = config.TRANSACTION_COST_RATE,
                 cun_file: str = None,
                 logger = None,
                 ):  # 交易成本百分比

        super(BaseEnv, self).__init__()

        # 初始化参数
        self.mode = mode
        self.dataset = dataset
        self.window_size = window_size
        self.start_date = start_date
        self.end_date = end_date
        self.initial_amount = initial_amount
        self.transaction_cost_pct = transaction_cost_pct
        self.episode_end_day = None  # 初始化在reset中设置
        self.cun_path =  cun_file
        self.logger = logger
        if not os.path.exists(self.cun_path):
            os.makedirs(self.cun_path)

        # 验证日期有效性
        if end_date is not None:
            assert end_date > start_date, "结束日期必须晚于开始日期"
        with open(self.dataset['stocks_path']) as f:
            stocks = [i.strip() for i in f.readlines()]
        stocks_info = ', '.join(stocks)
        self.logger.info(f"环境加载资产数据：资产数量 {len(stocks)}，资产列表 {stocks_info}")
        # 特征相关配置
        self.stocks = stocks
        self.features_name = self.dataset['features_name']  # 特征列名
        self.prices_name = self.dataset['prices_name']  # 价格列名（大写）
        self.temporals_name = self.dataset['temporals_name']  # 时间特征列名
        self.labels_name = self.dataset['labels_name']  # 标签列名
        self.stocks_df = []  # 存储处理后的股票数据

        # 从数据集中获取股票信息
        self.stocks = stocks  # 股票列表
        # 加载关键数据，返回array格式的数据
        self.data_tensor, self.market_index, self.all_dates, self.id2stocks, self.stocks2id, self.prices, self.days_feature = \
        process_files(self.dataset['data_path'], self.dataset['market_path'],self.stocks,self.features_name, self.temporals_name)
        assert self.data_tensor.shape[0] == self.days_feature.shape[0], "资产数量不一致"
        assert self.data_tensor.shape[1] == self.days_feature.shape[1], "天数不一致"

        # 新增内存记录
        self.portfolio_values = []  # 组合价值历史
        self.returns = []  # 收益率历史
        self.actions_memory = []  # 动作历史
        self.date_memory = []  # 日期历史
        self.transaction_costs = []  # 交易成本历史
        self.features = np.concatenate((self.data_tensor, self.days_feature), axis=2)
        self.start_pos = self.get_date_index(self.start_date)
        self.end_pos = self.get_date_index(self.end_date)
        self.num_days = self.end_pos - self.start_pos  # 总天数
        self.num_stocks = len(self.stocks)
        # 打印数据形状信息
        self.logger.info(f"环境加载资产数据：价格形状 {self.prices.shape}, 使用总天数 {self.num_days}")
        # 初始化动作空间和观测空间
        self.action_dim = self.num_stocks  # 现金+股票权重
        # 观测范围是会看固定窗口的space
        self.market_state_shape = (self.window_size, 1)
        self.asset_state_shape = (self.num_stocks, self.window_size, self.features.shape[2])
        # 用来记录运行的轮数
        self.episode = 0

    def get_date_index(self, date_str):
        """
        输入日期字符串，返回对应在 all_dates 中的索引
        """
        date_obj = pd.to_datetime(date_str)
        try:
            return self.all_dates.index(date_obj)
        except ValueError:
            if  date_obj < self.all_dates[0]:
                self.logger.info(f"日期 {date_str} 太小，start_date={self.all_dates[0]}！")
                return self.all_dates.index(self.all_dates[0])
            elif date_obj > self.all_dates[-1]:
                self.logger.info(f"日期 {date_str} 太大，start_date={self.all_dates[-1]}")
                return self.all_dates.index(self.all_dates[-1])
            else:
                self.logger.info(f"异常报错：{date_obj}")
                return -1

    def _normalize_window(self, window: np.ndarray) -> np.ndarray:
        """
        对单个 (num_stocks, window_size, features) 窗口做 min–max 归一化。
        按资产维度分别对各自的 window_size×features 做归一到 [0,1]。
        """
        eps = 1e-8
        # 窗口 shape = (N_assets, N_days, N_feats)
        mean = window.mean(axis=1, keepdims=True)  # (N_assets, 1, N_feats)
        std = window.std(axis=1, keepdims=True)  # (N_assets, 1, N_feats)
        return (window - mean) / (std + eps)

    def _normalize_market_window(self, window: np.ndarray) -> np.ndarray:
        """
        对单个 (num_stocks, window_size, features) 窗口做 min–max 归一化。
        按资产维度分别对各自的 window_size×features 做归一到 [0,1]。
        """
        eps = 1e-8
        # 窗口 shape = (N_assets, N_days, N_feats)
        mean = window.mean(axis=0, keepdims=True)
        std = window.std(axis=0, keepdims=True)
        return (window - mean) / (std + eps)


    def return_pf(self):
        """
        return the value of the portfolio
        """
        return self.portfolio_value

    def get_current_date(self):
        """获取当前环境日期"""
        return self.all_dates[self.day]

    def get_state(self, t=None):
        """获取student state: t-49到t的状态，总共是window size=50天，需要包含t时刻状态，决策是在t时刻结束决策的，是在t+1状态开始前决策"""
        if t is None:
            t = self.day
        start = t - self.window_size+1
        end = t + 1  # 包含t
        state = self.features[:, start:end, :]
        return self._normalize_window(state)

    def get_market_state(self, t=None):
        """获取student state: t-49到t的状态，总共是window size=50天，需要包含t时刻状态，决策是在t时刻结束决策的，是在t+1状态开始前决策"""
        if t is None:
            t = self.day
        start = t - self.window_size+1
        end = t + 1  # 包含t
        state = self.market_index[start:end, :]
        return self._normalize_market_window(state)

    def get_prices(self):
        """获取当前所有股票的价格数据"""
        prices = self.prices[:, self.day, :]  # shape: (num_stocks, 4)
        o, h, l, c = prices[:, 0], prices[:, 1], prices[:, 2], prices[:, 3]
        return o, h, l, c  # 返回开盘价、最高价、最低价、收盘价

    def get_prices_future(self):
        """获取当前所有股票的价格数据"""
        prices = self.prices[:, self.day + 1, :]  # shape: (num_stocks, 4)
        o, h, l, c = prices[:, 0], prices[:, 1], prices[:, 2], prices[:, 3]
        return o, h, l, c  # 返回开盘价、最高价、最低价、收盘价

    def reset(self):
        """重置环境状态"""
        # 计算允许的最大起始日（保证至少60天交易）
        min_duration = config.min_trade_days  # 最小交易天数
        max_start_day = self.num_days - min_duration-1
        # 处理数据不足的情况
        if max_start_day < self.window_size:
            raise ValueError(f"数据天数不足！需要至少{self.window_size + min_duration}天，当前{self.num_days}天")

        # 随机选择起始日和终止日
        self.day = np.random.randint(self.window_size, max_start_day)
        remaining_days = self.num_days - self.day-1
        episode_length = np.random.randint(min_duration, remaining_days)
        self.episode_end_day = self.day + episode_length
        self.portfolio_value = self.initial_amount

        # 重置权重记录，这步将现金持有设为1
        self.prev_weights = np.ones(self.num_stocks)/self.num_stocks

        self.episode += 1
        asset_state = self.get_state(self.day)
        return asset_state, self.prev_weights  # shape (num_stocks, window_size, num_features)

    def test_reset(self):
        self.day = self.start_pos
        # 重置内存记录
        self.portfolio_values = [self.initial_amount]
        self.returns = [0.0]
        self.actions_memory = [np.ones(self.num_stocks)/self.num_stocks]
        self.date_memory = [self.get_current_date()]
        self.transaction_costs = [0.0]
        self.episode_end_day = self.end_pos
        # 重置投资组合价值，假设初始持有现金为1000，然后决定资金分配
        self.portfolio_value = self.initial_amount

        # 重置权重记录，这步将现金持有设为1
        self.prev_weights = np.ones(self.num_stocks)/self.num_stocks
        self.episode += 1
        asset_state = self.get_state(self.day)
        return asset_state, self.prev_weights

    def step(self, action: np.array = None):
        """执行动作并返回环境反馈"""
        # 表示开始决定的权重，这个权重是调整以后的权重
        weights = action.flatten()  # 动作向量（包含现金和股票权重）
        # 检查动作向量之和是否为1
        assert np.isclose(np.sum(action), 1.0, atol=1e-6), \
            f"Weights sum to {np.sum(action):.4f} (expected 1.0)"

        # 获取t时刻的价格数据，用于计算交易费率
        pre_o, pre_h, pre_l, pre_c = self.get_prices()
        # 推进时间指针并检查边界，这个边界-1是为了能够计算未来收益
        self.day += 1
        done = self.day >= self.episode_end_day - 1
        # 获取执行动作后的价格，但是价值应该是在开盘的时候确认，所以这里获取的是t+1时刻的价格
        post_o, post_h, post_l, post_c = self.get_prices()

        # 计算收益率，应该是每天开盘的时候决定当天的投资组合价值，为了计算投资组合收益，需要计算和前一天相比的收益率
        change_ratio = post_o / pre_o  # 权重变化

        change_weights = change_ratio * self.prev_weights  # 计算开市价格变动导致实际的权重变化
        change_weights = change_weights / np.sum(change_weights)  # 归一化，此时为决策前的实际权重
        # 假设交易是瞬间成功的，得到t时刻开市到t+1时刻开市的价格收益波动
        # 保存t时刻开始的价值
        previous_value = self.portfolio_value
        # 投资组合新价值等于前一天权重变动之和
        new_value = previous_value * np.sum(change_ratio*self.prev_weights)
        # 基于两次投资组合的价值变化，即在开市的时候，增持和减持产生的交易成本，action减去涨跌之后的实际价值权重
        transaction_cost = new_value * self.transaction_cost_pct * np.sum(
            np.abs(weights - change_weights))
        new_value = new_value - transaction_cost

        # 计算奖励（收益率），浮动收益，按照百分比来看, 这个奖励应该是基于未来的投资组合价值变化确定的，而不是基于当前的投资组合价值变化确定的
        post_fo, post_fh, post_fl, post_fc = self.get_prices_future()
        future_price_change_ratio = post_fo / post_o  # 各股票收益率

        # 使用对数收益率，使得收益率可加，稳定
        # future_value = np.sum(future_price_change_ratio * weights) * new_value
        # 对数收益率=ln(future_value/new_value)
        reward = np.log(np.sum(future_price_change_ratio * weights))

        # 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.copy()
        next_asset_state = self.get_state(self.day)

        # 记录信息
        date = self.get_current_date()
        info = {
            "portfolio_value": self.portfolio_value,
            "date": date,
            "transaction_cost": transaction_cost,
            "returns": reward,
            "actions": action,
        }
        return next_asset_state, weights, reward, done, info

    def test_step(self, action: np.array = None):
        # 表示开始决定的权重，这个权重是调整以后的权重
        weights = action.flatten()  # 动作向量（包含现金和股票权重）
        # 检查动作向量之和是否为1
        assert np.isclose(np.sum(action), 1.0, atol=1e-6), \
            f"Weights sum to {np.sum(action):.4f} (expected 1.0)"

        # 获取t时刻的价格数据，用于计算交易费率
        pre_o, pre_h, pre_l, pre_c = self.get_prices()
        # 推进时间指针并检查边界，这个边界-1是为了能够计算未来收益
        self.day += 1
        done = self.day >= self.episode_end_day - 1
        # 获取执行动作后的价格，但是价值应该是在开盘的时候确认，所以这里获取的是t+1时刻的价格
        post_o, post_h, post_l, post_c = self.get_prices()

        # 计算收益率，应该是每天开盘的时候决定当天的投资组合价值，为了计算投资组合收益，需要计算和前一天相比的收益率
        change_ratio = post_o / pre_o  # 权重变化

        change_weights = change_ratio * self.prev_weights  # 计算开市价格变动导致实际的权重变化
        change_weights = change_weights / np.sum(change_weights)  # 归一化，此时为决策前的实际权重
        # 假设交易是瞬间成功的，得到t时刻开市到t+1时刻开市的价格收益波动
        # 保存t时刻开始的价值
        previous_value = self.portfolio_value
        # 投资组合新价值等于前一天权重变动之和
        new_value_origin = previous_value * np.sum(change_ratio * self.prev_weights)
        # 基于两次投资组合的价值变化，即在开市的时候，增持和减持产生的交易成本，action减去涨跌之后的实际价值权重
        transaction_cost = new_value_origin * self.transaction_cost_pct * np.sum(
            np.abs(weights - change_weights))
        new_value = new_value_origin - transaction_cost

        # 计算奖励（收益率），浮动收益，按照百分比来看, 这个奖励应该是基于未来的投资组合价值变化确定的，而不是基于当前的投资组合价值变化确定的
        post_fo, post_fh, post_fl, post_fc = self.get_prices_future()
        future_price_change_ratio = post_fo / post_o  # 各股票收益率

        # 使用对数收益率，使得收益率可加，稳定
        # future_value = np.sum(future_price_change_ratio * weights) * new_value
        # 对数收益率=ln(future_value/new_value)
        reward = np.log(np.sum(future_price_change_ratio * weights)* new_value/new_value_origin)

        # 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.copy()
        next_asset_state = self.get_state(self.day)

        # 记录信息
        date = self.get_current_date()
        info = {
            "portfolio_value": self.portfolio_value,
            "date": date,
            "transaction_cost": transaction_cost,
            "returns": reward,
            "actions": action
        }

        # 记录交易成本
        self.transaction_costs.append(transaction_cost)

        # 更新投资组合价值
        self.portfolio_value = new_value
        self.portfolio_values.append(new_value)

        # 计算并记录收益率
        return_rate = (new_value - previous_value) / previous_value
        self.returns.append(return_rate)

        # 记录动作和日期
        self.actions_memory.append(weights.copy())
        self.date_memory.append(self.get_current_date())
        if done:
            self._terminal_routine()
        return next_asset_state, weights, reward, done, info

    def _terminal_routine(self):
        """终止时的处理例程"""
        # 创建DataFrame保存指标
        metrics_df = pd.DataFrame({
            "date": self.date_memory[0:],  # 跳过初始值
            "portfolio_value": self.portfolio_values[0:],
            "returns": self.returns[0:],
            "transaction_cost": self.transaction_costs[0:]
        })
        metrics_df["date"] = pd.to_datetime(metrics_df["date"])
        metrics_df.set_index("date", inplace=True)

        # ------------------- 新增：保存动作数据为DataFrame -------------------
        # 动作数据：第一列为现金，后续列为股票权重
        actions_array = np.array(self.actions_memory)  # 形状: (num_dates, num_stocks + 1)
        asset_names = self.stocks  # 列名：现金 + 股票列表

        # 创建动作DataFrame（行为日期，列为资产名）
        actions_df = pd.DataFrame(
            data=actions_array,
            index=pd.to_datetime(self.date_memory),  # 使用日期作为索引
            columns=asset_names
        )

        # 保存为文件（示例：CSV格式，可修改为其他格式如Excel）
        action_path = os.path.join(self.cun_path, 'actions')
        if not os.path.exists(action_path):
            os.makedirs(action_path)
            self.logger.info(f'创建action保存路径{action_path}')
        file_path = action_path + f"/actions_epi{self.episode}.csv"
        actions_df.to_csv(file_path)
        self.logger.info(f"动作数据已保存至：{file_path}")
        # ------------------- 新增代码结束 -------------------
        returns = metrics_df['returns']
        wealth_index = (1 + returns).cumprod()
        # 绩效指标
        ann_return = self.annualize_returns(returns.mean())
        ann_vol = self.annualize_volatility(returns.std())
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        max_dd = ((wealth_index / wealth_index.cummax()) - 1).min()
        cum_return = wealth_index.iloc[-1] - 1

        # 打印性能指标
        self.logger.info(f"\n=========== 回测结果: {self.cun_path}===========")
        self.logger.info(f"初始组合价值: {self.initial_amount:.2f}")
        self.logger.info(f"最终组合价值: {self.portfolio_value:.2f}")
        self.logger.info("\n====== 测试区间绩效 ======")
        self.logger.info(f"累计收益: {cum_return:.2%}")
        self.logger.info(f"年化收益: {ann_return:.2%}")
        self.logger.info(f"年化波动率: {ann_vol:.2%}")
        self.logger.info(f"夏普比率: {sharpe:.2f}")
        self.logger.info(f"最大回撤: {max_dd:.2%}")
        self.logger.info("=================================\n")

        # 绘制图形
        self._plot_portfolio_value(metrics_df)
        self._plot_actions()
        self._plot_returns(metrics_df)

    def _plot_portfolio_value(self, metrics_df: pd.DataFrame):
        """绘制组合价值曲线"""
        plt.figure(figsize=(12, 6))
        plt.plot(metrics_df["portfolio_value"], label="Portfolio Value")
        plt.title("Portfolio Value Over Time")
        plt.xlabel("Date")
        plt.ylabel("Value")
        plt.legend()
        plt.savefig(self.cun_path + f"/portfolio_value_epi{self.episode}.png", bbox_inches="tight")
        plt.close()

    def _plot_returns(self, metrics_df: pd.DataFrame):
        """绘制收益率曲线"""
        plt.figure(figsize=(12, 6))
        plt.plot(metrics_df["returns"].cumsum(), label="Cumulative Returns")
        plt.title("Cumulative Returns")
        plt.xlabel("Date")
        plt.ylabel("Returns")
        plt.legend()
        plt.savefig(self.cun_path + f"/cumulative_returns_epi{self.episode}.png", bbox_inches="tight")
        plt.close()

    def _plot_actions(self):
        """绘制资产配置变化图"""
        actions = np.array(self.actions_memory)
        df_actions = pd.DataFrame(
            actions,
            index=self.date_memory,
            columns=self.stocks
        )

        plt.figure(figsize=(15, 6))
        df_actions.plot(kind='area', stacked=True, title="Asset Allocation Over Time")
        plt.xlabel("Date")
        plt.ylabel("Weight")
        plt.savefig(self.cun_path + f"/asset_allocation_epi{self.episode}.png", bbox_inches="tight")
        plt.close()


    # —— 工具函数 ——
    def compute_log_returns(self, prices):
        return np.log(prices / prices.shift(1)).dropna()


    # 计算rt=(pt-pt-1)/pt-1
    def compute_simple_returns(self,prices):
        return prices.pct_change()


    def annualize_returns(self, mean_daily, periods_per_year=252):
        return mean_daily * periods_per_year


    def annualize_volatility(self, daily_vol, periods_per_year=252):
        return daily_vol * np.sqrt(periods_per_year)