import numpy as np
from typing import List, Any
import pandas as pd
import matplotlib.pyplot as plt
import gym
from utils import config
from utils.PriceMatrix import process_files, Datamatrix_bull
import warnings
import os
import random
import torch

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")


class Hier_Env(gym.Env):
    """基于投资组合优化的强化学习环境（继承自OpenAI Gym）"""

    def __init__(self,
                 mode: str = "train",  # 环境模式：train/val/test
                 dataset: Any = config.dataset,  # 输入数据集对象
                 outer_window: int = config.outer_window,  # 时间窗口长度（历史观测天数）
                 inner_window: int = config.inner_window,  # 内部时间窗口长度（用于特征提取）
                 window_size: int = 60, # 外层最大持续天数
                 start_date: str = None,  # 数据起始日期
                 end_date: str = None,  # 数据结束日期
                 initial_amount: int = config.initial_amount,  # 初始资金量
                 transaction_cost_pct: float = config.TRANSACTION_COST_RATE,
                 cun_file: str = None,
                 logger = None,
                 ):  # 交易成本百分比

        super(Hier_Env, self).__init__()

        # 初始化参数
        self.mode = mode
        self.dataset = dataset
        self.outer_window = outer_window
        self.inner_window = inner_window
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
        data_tensor, self.ssm_hidden, ssm_tensor, self.all_dates, _, _, prices, days_feature = process_files(self.dataset['data_path'], self.stocks,self.features_name, self.temporals_name)
        # numpy -> GPU Tensor（float32，减少显存占用）
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prices = torch.tensor(prices, dtype=torch.float32, device=self.device)
        ssm_tensor = torch.tensor(ssm_tensor, dtype=torch.float32, device=self.device)

        assert data_tensor.shape[0] == days_feature.shape[0], "资产数量不一致"
        assert data_tensor.shape[1] == days_feature.shape[1], "天数不一致"

        # 真实复权开盘价价格比，真实复权开盘价
        self.ratio = prices[:,1:,4]/prices[:,:-1, 4]
        self.odj_price = prices[:,:,4]


        # 新增内存记录
        self.portfolio_values = []  # 组合价值历史
        self.returns = []  # 收益率历史
        self.actions_memory = []  # 动作历史
        self.date_memory = []  # 日期历史
        self.transaction_costs = []  # 交易成本历史
        self.features = np.concatenate((data_tensor, days_feature), axis=2)
        self.start_pos = self.get_date_index(self.start_date)
        # 获取起始位置
        self.start_pos = max(self.start_pos, outer_window, inner_window)
        self.end_pos = self.get_date_index(self.end_date)
        self.num_days = self.end_pos - self.start_pos  # 决策总天数
        self.num_stocks = len(self.stocks)
        # 打印数据形状信息
        self.logger.info(f"环境加载资产数据：价格形状 {prices.shape}, 决策总天数 {self.num_days}")
        # 初始化动作空间和观测空间
        self.action_dim = self.num_stocks  # 现金+股票权重

        # 用来记录运行的轮数
        self.episode = 0
        self.features = torch.tensor(self.features, dtype=torch.float32, device=self.device)
        self.ssm_hidden = torch.tensor(self.ssm_hidden, dtype=torch.float32, device=self.device)
        # ssm_tensor = torch.tensor(ssm_tensor, dtype=torch.float32, device=self.device)
        # === 预计算所有外层窗口的均值和方差 ===
        num_stocks, total_days, num_feats = self.features.shape
        # 初始化GPU上的均值/方差Tensor（替代np.zeros）
        self.outer_window_means = torch.zeros((num_stocks, total_days, num_feats),
                                              dtype=torch.float32, device=self.device)
        self.outer_window_stds = torch.zeros((num_stocks, total_days, num_feats),
                                             dtype=torch.float32, device=self.device)

        # 从0开始，一直到所有的训练时长，240表示决策时点
        for t in range(self.outer_window, total_days):
            start = t - self.outer_window
            window = self.features[:, start:t, :]  # (N_assets, window_size, N_feats), 240取到0到239共240天
            self.outer_window_means[:, t-1, :] = window.mean(dim=1)
            self.outer_window_stds[:, t-1, :] = window.std(dim=1) + 1e-8  # 防止除零

        # 最后一个合法的起点：还要保证后面至少还能走完 min_trade_days
        last_train_start = self.end_pos - config.min_trade_days - 1
        self.train_start = list(range(self.start_pos, last_train_start + 1))
        self.outer_horizon = config.outer_horizon

        #SSM相关参数
        self.use_gmm_in_train = (self.mode == "train") and getattr(config,"use_gmm_in_train")
        self.gmm_K = getattr(config, "gmm_K", 2)
        self.gmm_sigma_floor = getattr(config, "gmm_sigma_floor", 1e-4)
        self.pi_1 = ssm_tensor[:,:,0]  # (T, N, K)
        self.mu_1 = ssm_tensor[:,:,1]  # (T, N, K)
        self.sigma_1 = ssm_tensor[:,:,2]  # (T, N, K)
        self.pi_2 = ssm_tensor[:,:,3]  # (T, N, K)
        self.mu_2 = ssm_tensor[:,:,4]  # (T, N, K)
        self.sigma_2 = ssm_tensor[:,:,5]  # (T, N, K)
        # === 新增：GMM 与真实收益混合的权重 λ ===
        # r_mix = λ * r_gmm + (1-λ) * r_real
        self.gmm_mix_lambda = getattr(config, "gmm_mix_lambda", 0.5)

        if self.use_gmm_in_train and (self.pi_1 is None):
            if self.logger:
                self.logger.warning("[GMM] 未能读取混合分布参数，训练期回退为真实收益。")
            self.use_gmm_in_train = False

        if self.logger:
            self.logger.info(f"[ENV] mode={self.mode}, use_gmm_in_train={self.use_gmm_in_train}, "
                             f"N={self.num_stocks}, K={self.gmm_K}")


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

    def _shuffle(self):
        random.shuffle(self.train_start)
        self.idx = 0
        return len(self.train_start)

    def get_current_date(self):
        """获取action决策的日期"""
        return self.all_dates[self.day]

    def sample_gmm_returns(self, day_idx: int, mix_with_real: bool = True) -> torch.Tensor:
        """
        按照 day_idx 调用，用 GMM 参数为每只资产抽样“收益率对应的价格比”，
        并与真实 ratio 对齐：self.ratio[:, day_idx]。

        返回:
            returns: [N_assets]，表示价格比 r = p_{t+1}/p_t
                    （简单收益率 = returns - 1）
        """
        device = self.device

        # 如果没开 GMM 或参数无效，直接用真实收益率
        if (not self.use_gmm_in_train) or (self.pi_1 is None):
            return self.ratio[:, day_idx]  # [N] torch.Tensor

        assert 0 <= day_idx < self.ratio.shape[1], \
            f"day_idx={day_idx} 超出 ratio 范围 [0, {self.ratio.shape[1] - 1}]"

        N = self.num_stocks

        # ===== 1. 直接从 GPU Tensor 里取出当日的 GMM 参数（[N]） =====
        pi1 = self.pi_1[:, day_idx]  # [N]
        mu1 = self.mu_1[:, day_idx]
        sigma1 = self.sigma_1[:, day_idx]

        pi2 = self.pi_2[:, day_idx]
        mu2 = self.mu_2[:, day_idx]
        sigma2 = self.sigma_2[:, day_idx]

        # ===== 2. 对每个资产随机选择一个分量（硬采样） =====
        u = torch.rand(N, device=device)  # [N]
        use1 = (u < pi1).float()  # [N]，1 表示用分量1
        use2 = 1.0 - use1

        # ===== 3. 在对数收益空间采样 y = log(r) =====
        eps1 = torch.randn(N, device=device)
        eps2 = torch.randn(N, device=device)

        y1 = mu1 + sigma1 * eps1
        y2 = mu2 + sigma2 * eps2

        y_gmm = use1 * y1 + use2 * y2  # [N]

        # ===== 4. 转换为价格比 r = exp(y) =====
        r_gmm = torch.exp(y_gmm)  # [N]，torch.Tensor (GPU)

        # ===== 5. 与真实收益率混合（仍然保持 Tensor） =====
        if mix_with_real:
            lam = float(max(0.0, min(1.0, self.gmm_mix_lambda)))
            # lam = np.random.uniform(0.0, 1.0)
            r_real = self.ratio[:, day_idx]  # [N] Tensor，已在 GPU
            r_mix = lam * r_gmm + (1.0 - lam) * r_real
            return r_mix
        else:
            return r_gmm

    def get_outer_state(self, t=None):
        # slef.step表示决策时间
        if t is None:
            t = self.day
        start = t - self.outer_window
        end = t  # 包含t，self.day=240时，取0-239
        state = self.features[:, start:end, :]
        outer_state = (state - self.outer_window_means[:, t-1:t, :]) / (self.outer_window_stds[:, t-1:t, :] + 1e-8)
        outer_ssm_hidden = self.ssm_hidden[:,start:end,:]
        return outer_state, outer_ssm_hidden

    # 对于单个时间步的特征来说，需要对特征利用过去的数值窗口做归一化
    # 现将归一化的标准用outer_state的统计量进行表示

    # TODO:先做外层归一化，再做内层归一化
    def get_inner_state(self, t=None):
        if t is None:
            t = self.day
        start = t - self.inner_window
        end = t  # 包含t，self.day=240时，取239
        state = self.features[:, start:end, :]
        inner_state = (state - self.outer_window_means[:, t-1:t, :]) / (self.outer_window_stds[:, t-1:t, :] + 1e-8)
        inner_ssm_hidden = self.ssm_hidden[:,start:end,:]
        return inner_state, inner_ssm_hidden


    def reset(self):
        # 表示决策第一天
        self.day = self.train_start[self.idx]
        self.episode_end_day = self.day + config.min_trade_days
        # 初始组合价值：用Tensor存储（方便后续GPU计算）
        self.portfolio_value = torch.tensor(self.initial_amount, dtype=torch.float32, device=self.device)
        # 初始权重：用GPU Tensor（替代np.ones）
        self.prev_weights = torch.ones(self.num_stocks, dtype=torch.float32, device=self.device) / self.num_stocks
        self.prev_outer_weigths = None
        # 获取GPU上的状态
        outer_state, outer_ssm_hidden = self.get_outer_state(self.day)
        inner_state, inner_ssm_hidden = self.get_inner_state(self.day)
        # self.day表示决策时间，由于牛熊市是通过开盘价计算的，此时是决策时间点，我也知道此时处在什么市场环境，做什么决策
        outer_prices = self.odj_price[:, self.day : self.day + self.outer_horizon+1]
        # 奖励存储：用GPU Tensor（替代np.empty）
        self.fines = torch.empty(self.outer_horizon, dtype=torch.float32, device=self.device)
        self.step_idx = 0
        self.idx += 1

        # 返回GPU上的Tensor（供模型直接使用，无需迁移）
        return outer_prices, outer_state, inner_state, outer_ssm_hidden, inner_ssm_hidden, self.prev_weights

    def test_reset(self):
        self.day = self.start_pos
        # 内存记录初始化：用Tensor存储
        # 初始权重：GPU Tensor
        init_weights = torch.ones(self.num_stocks, dtype=torch.float32, device=self.device) / self.num_stocks
        self.episode_end_day = self.end_pos - 1
        self.portfolio_value = torch.tensor(self.initial_amount, dtype=torch.float32, device=self.device)
        self.prev_weights = init_weights
        self.episode += 1

        # 获取GPU上的状态
        outer_state, outer_ssm_hidden = self.get_outer_state(self.day)
        inner_state, inner_ssm_hidden = self.get_inner_state(self.day)
        self.fines = torch.empty(self.outer_horizon, dtype=torch.float32, device=self.device)
        self.step_idx = 0


        return outer_state, inner_state, outer_ssm_hidden, inner_ssm_hidden, self.prev_weights

    def inner_step(self, action, outer_action):
        """执行动作并返回环境反馈"""
        # 这一步输入outer_action的建议，如果没有调整，则被记录
        # 表示开始决定的权重，这个权重是调整以后的权重
        weights = action.flatten()  # 动作向量（包含现金和股票权重）
        done = self.day + 1 >= self.episode_end_day
        change_ratio = self.ratio[:,self.day - 1]
        change_weights = change_ratio * self.prev_weights  # 计算开市价格变动导致实际的权重变化
        change_weights = change_weights / change_weights.sum()  # 归一化，此时为决策前的实际权重

        # 假设交易是瞬间成功的，得到t时刻开市到t+1时刻开市的价格收益波动
        # 保存t时刻开始的价值
        previous_value = self.portfolio_value
        # 投资组合新价值等于前一天权重变动之和
        new_value = previous_value * torch.sum(change_ratio * self.prev_weights)
        # 基于两次投资组合的价值变化，即在开市的时候，增持和减持产生的交易成本，action减去涨跌之后的实际价值权重
        transaction_cost = new_value * self.transaction_cost_pct * torch.sum(torch.abs(weights - change_weights))
        new_value = new_value - transaction_cost

        # === 奖励计算修改 ===
        # 计算内、外层动作在未来一天产生的对数收益
        # future_price_change_ratio = self.ratio[:, self.day]
        future_price_change_ratio = self.sample_gmm_returns(day_idx=self.day, mix_with_real=True)
        self.step_idx += 1

        # 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.clone()  # 开盘决定的真实weights
        self.day += 1

        # 5. 获取下一个状态（GPU Tensor）
        next_outer_state, next_outer_ssm_hidden = self.get_outer_state(self.day)
        next_inner_state, next_inner_ssm_hidden = self.get_inner_state(self.day)
        # 用于计算夏普率的价格部分
        next_future_T_price = self.odj_price[:, self.day: self.day + self.outer_horizon + 1]

        # 用来表示下一个时间步的outer_action, 当开盘价出现时，即可进行交易，outer_action也出现了
        next_outer_action = (self.ratio[:,self.day - 1]*outer_action)/(self.ratio[:,self.day - 1]*outer_action).sum()
        # 记录信息
        date = self.get_current_date()
        info = {
            "portfolio_value": self.portfolio_value,
            "date": date,
            "transaction_cost": transaction_cost,
            "actions": action,
            "outer_actions": outer_action,
        }

        return next_future_T_price, next_outer_state, next_inner_state, next_outer_ssm_hidden, next_inner_ssm_hidden, weights, next_outer_action, future_price_change_ratio, done, info

    def step(self, action, outer_action):
        """执行动作并返回环境反馈"""
        # 这一步输入outer_action的建议，如果没有调整，则被记录
        # 表示开始决定的权重，这个权重是调整以后的权重
        weights = action.flatten()  # 动作向量（包含现金和股票权重）
        done = self.day + 1 >= self.episode_end_day
        change_ratio = self.ratio[:,self.day - 1]
        change_weights = change_ratio * self.prev_weights  # 计算开市价格变动导致实际的权重变化
        change_weights = change_weights / change_weights.sum()  # 归一化，此时为决策前的实际权重
        # 假设交易是瞬间成功的，得到t时刻开市到t+1时刻开市的价格收益波动
        # 保存t时刻开始的价值
        previous_value = self.portfolio_value
        # 投资组合新价值等于前一天权重变动之和
        new_value = previous_value * torch.sum(change_ratio * self.prev_weights)
        # 基于两次投资组合的价值变化，即在开市的时候，增持和减持产生的交易成本，action减去涨跌之后的实际价值权重
        transaction_cost = new_value * self.transaction_cost_pct * torch.sum(torch.abs(weights - change_weights))
        new_value = new_value - transaction_cost

        # === 奖励计算修改 ===
        # 计算内、外层动作在未来一天产生的对数收益
        # future_price_change_ratio = self.ratio[:, self.day]
        future_price_change_ratio = self.sample_gmm_returns(day_idx=self.day, mix_with_real=True)
        self.step_idx += 1
        # === 真实收益差（只用于探索 / 记录，不参与梯度） ===
        # 真实价格比：从 day -> day+1
        real_ratio = self.ratio[:, self.day]  # [N]

        log_return_inner = torch.log(torch.sum(real_ratio * weights.detach()) + 1e-8)  # (B,)
        log_return_outer = torch.log(torch.sum(real_ratio * outer_action.detach()) + 1e-8)  # (B,)

        # 3. 相对收益提升：log R_inner - log R_outer
        reward = log_return_inner - log_return_outer  # (B,)

        # 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.clone()  # 开盘决定的真实weights

        self.day += 1

        # 5. 获取下一个状态（GPU Tensor）
        next_outer_state, next_outer_ssm_hidden = self.get_outer_state(self.day)
        next_inner_state, next_inner_ssm_hidden = self.get_inner_state(self.day)
        # 用于计算夏普率的价格部分
        next_future_T_price = self.odj_price[:, self.day: self.day + self.outer_horizon + 1]

        # 用来表示下一个时间步的outer_action, 当开盘价出现时，即可进行交易，outer_action也出现了
        next_outer_action = (self.ratio[:,self.day - 1]*outer_action)/(self.ratio[:,self.day - 1]*outer_action).sum()

        # 记录信息
        date = self.get_current_date()
        info = {
            "portfolio_value": self.portfolio_value,
            "date": date,
            "transaction_cost": transaction_cost,
            "actions": action,
            "outer_actions": outer_action,
        }

        return next_future_T_price, next_outer_state, next_inner_state, next_outer_ssm_hidden, next_inner_ssm_hidden, weights, next_outer_action, future_price_change_ratio, reward, done, info

    def test_step(self, action: torch.Tensor, outer_action: torch.Tensor):
        weights = action.flatten()
        # self.day表示开始决策的位置
        date = self.get_current_date()
        outer_weights = outer_action.flatten()
        # 权重和检查（torch.isclose替代np.isclose）
        assert torch.isclose(weights.sum(), torch.tensor(1.0, device=self.device), atol=1e-6), \
            f"Weights sum to {weights.sum().item():.4f} (expected 1.0)"
        done = self.day + 1 >= self.episode_end_day

        # 1. 计算权重变化与组合价值（全部GPU操作）
        change_ratio = self.ratio[:, self.day-1]
        change_weights = change_ratio * self.prev_weights
        change_weights = change_weights / change_weights.sum()

        previous_value = self.portfolio_value
        new_value_origin = previous_value * torch.sum(change_ratio * self.prev_weights)
        transaction_cost = new_value_origin * self.transaction_cost_pct * torch.sum(torch.abs(weights - change_weights))
        new_value = new_value_origin - transaction_cost

        # 2. 计算奖励
        future_price_change_ratio = self.ratio[:, self.day]
        returns = torch.sum(future_price_change_ratio * weights) * new_value / new_value_origin - 1
        self.step_idx += 1

        # 3. 更新状态
        self.portfolio_value = new_value
        self.prev_weights = weights.clone()
        self.day += 1
        next_outer_state, next_outer_ssm_hidden = self.get_outer_state(self.day)
        next_inner_state, next_inner_ssm_hidden = self.get_inner_state(self.day)
        next_outer_action = (self.ratio[:, self.day - 1] * outer_action) / (
                    self.ratio[:, self.day - 1] * outer_action).sum()
        info = {
            "portfolio_value": new_value.item(),  # 转标量存储
            "date": date,
            "transaction_cost": transaction_cost.item(),
            "actions": weights.cpu().numpy()  # 转numpy存内存记录
        }

        # 5. 内存记录更新（转numpy或标量，避免GPU显存占用累积）
        self.transaction_costs.append(transaction_cost.item())
        self.portfolio_values.append(new_value.item())
        self.returns.append(returns.item())
        # 动作记录：转numpy存储（避免GPU显存泄漏）
        self.actions_memory.append(weights.cpu().numpy())
        self.date_memory.append(date)
        if done:
            self._terminal_routine()

        return next_outer_state, next_inner_state, next_outer_ssm_hidden, next_inner_ssm_hidden, weights,next_outer_action, done, info


    def _terminal_routine(self):
        # 1. 确保所有历史数据均为 CPU 端 numpy 数组（test_step 已保证）
        portfolio_values_np = np.array(self.portfolio_values)  # CPU: numpy
        returns_np = np.array(self.returns)  # CPU: numpy
        transaction_costs_np = np.array(self.transaction_costs)  # CPU: numpy
        actions_np = np.array(self.actions_memory)  # CPU: numpy

        # 2. 创建绘图用 DataFrame（CPU 数据）
        metrics_df = pd.DataFrame({
            "date": self.date_memory,
            "portfolio_value": portfolio_values_np,
            "returns": returns_np,
            "transaction_cost": transaction_costs_np
        })
        metrics_df["date"] = pd.to_datetime(metrics_df["date"])
        metrics_df.set_index("date", inplace=True)

        # 3. 保存动作数据（CPU 数据）
        action_path = os.path.join(self.cun_path, 'actions')
        if not os.path.exists(action_path):
            os.makedirs(action_path)
            self.logger.info(f'创建action保存路径{action_path}')
        file_path = os.path.join(action_path, f"actions_epi{self.episode}.csv")
        actions_df = pd.DataFrame(
            data=actions_np,  # CPU: numpy 数组
            index=pd.to_datetime(self.date_memory),
            columns=self.stocks
        )
        actions_df.to_csv(file_path)
        self.logger.info(f"动作数据已保存至：{file_path}")

        # 4. 绩效指标计算（全程 CPU 执行，基于 numpy）
        wealth_index = (1 + returns_np).cumprod()  # 修正变量名：非 Tensor，避免误解
        mean_daily_return = returns_np.mean()  # CPU: numpy 标量
        daily_volatility = returns_np.std()  # CPU: numpy 标量

        # 年化指标（CPU 计算）
        ann_return = self.annualize_returns(mean_daily_return)  # 输出 numpy 标量
        ann_vol = self.annualize_volatility(daily_volatility)  # 输出 numpy 标量
        # 夏普比率（CPU 计算，避免除零）
        sharpe = ann_return / (ann_vol + 1e-8) if ann_vol > 1e-8 else np.nan
        # 最大回撤（CPU 计算）
        wealth_cummax = np.maximum.accumulate(wealth_index)
        max_dd = ((wealth_index / wealth_cummax) - 1).min()

        # 5. 打印绩效指标（CPU 标量）
        self.logger.info(f"\n=========== 回测结果: {self.cun_path}===========")
        self.logger.info(f"初始组合价值: {self.initial_amount:.2f}")
        self.logger.info(f"最终组合价值: {portfolio_values_np[-1]:.2f}")  # 用 CPU 数据
        self.logger.info("\n====== 测试区间绩效 ======")
        self.logger.info(f"累计收益: {wealth_index[-1] - 1:.2%}")  # CPU 计算
        self.logger.info(f"年化收益: {ann_return:.2%}")
        self.logger.info(f"年化波动率: {ann_vol:.2%}")
        self.logger.info(f"夏普比率: {sharpe:.2f}" if not np.isnan(sharpe) else "夏普比率: NaN")
        self.logger.info(f"最大回撤: {max_dd:.2%}")
        self.logger.info("=================================\n")

        # 6. 绘图（输入均为 CPU 数据：DataFrame/numpy）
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