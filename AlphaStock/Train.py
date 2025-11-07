import torch
import numpy as np
from typing import List, Any
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from utils.draw_process import (load_prices, load_weights, compute_asset_contributions, plot_price_and_contrib)
import random
from utils import config
from utils.PriceMatrix import process_files
import warnings
import os
from AlphaStock.AlphaStock import LSTMDRL

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")


class BasedDataLoader:
    def __init__(self, sample_list: List):
        self.original_samples = sample_list.copy()  # 保存原始列表
        self.num_samples = len(sample_list)

    def shuffle_dataset(self):
        """打乱当前 epoch 的样本顺序"""
        random.shuffle(self.original_samples)

    def generate_batches(self, batch_size: int, shuffle_batch: bool = True):
        """
        生成批次数据，每个 epoch 会先打乱整体顺序

        参数:
            batch_size: 每个批次的大小
            shuffle_batch: 是否在批次内部再次打乱元素

        返回:
            生成器，每次返回一个批次的数据
        """
        # 每次调用时都重新打乱样本顺序
        self.shuffle_dataset()

        if batch_size <= 0:
            raise ValueError("批次大小必须为正数")

        # 计算总批次数量
        num_batches = (self.num_samples + batch_size - 1) // batch_size

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, self.num_samples)
            batch = self.original_samples[start_idx:end_idx]
            yield batch


class alphastock_main:
    def __init__(self, cun_file, logger):
        self.cun_file = os.path.join(cun_file, 'AlphaStock')
        if not os.path.exists(self.cun_file):
            os.makedirs(self.cun_file)
        self.logger = logger
        """基于投资组合优化的强化学习环境（继承自OpenAI Gym）"""
        alphastock_param = config.alphastcok
        self.look_back = alphastock_param['look_back']
        self.step_size = alphastock_param['step_size']
        self.num_epoch = alphastock_param['num_epoch']
        self.batch_size = alphastock_param['batch_size']
        self.num_steps = alphastock_param['num_steps']
        self.model_param = alphastock_param['model_param']

        dataset = config.dataset  # 输入数据集对象

        # 生成训练集的部分
        self.start_train_date = config.train_start_date
        self.end_train_date = config.train_end_date
        self.initial_amount = config.initial_amount
        # 由于不是高频交易，可以不考虑交易成本
        transaction_cost_pct = 0
        # 回测的部分，这部分需要按照
        self.start_test_date = config.test_start_date
        self.end_test_date = config.test_end_date

        with open(dataset['stocks_path']) as f:
            self.stocks = [i.strip() for i in f.readlines()]
        stocks_info = ', '.join(self.stocks)
        logger.info(f"alphastock环境加载资产数据：资产数量 {len(self.stocks)}，资产列表 {stocks_info}")
        # 特征相关配置

        features_name = dataset['features_name']  # 特征列名
        temporals_name = dataset['temporals_name']  # 时间特征列名


        self.model_param['in_features'] = len(features_name) + len(temporals_name)
        # 加载关键数据，返回array格式的数据
        self.data_tensor, _, self.all_dates, _, _, self.prices, days_feature = \
        process_files(dataset['data_path'],self.stocks,features_name, temporals_name)
        assert self.data_tensor.shape[0] == days_feature.shape[0], "资产数量不一致"
        assert self.data_tensor.shape[1] == days_feature.shape[1], "天数不一致"
        self.prices = torch.tensor(self.prices, dtype=torch.float32)
        self.adjo = self.prices[:, :, 4]
        self.features = np.concatenate((self.data_tensor, days_feature), axis=2)

        # 生成训练集的序列。（特征可能有点多了）
        self.sample_list = self.get_train_index(self.start_train_date, self.end_train_date)
        # 打印数据形状信息
        logger.info(f"环境加载资产数据：价格形状 {self.prices.shape}, 训练样本数 {len(self.sample_list)}")

        # 生成测试step列表
        self.test_step_list, self.test_dates = self.get_test_index(self.start_test_date, self.end_test_date)

        # 打印数据形状信息
        logger.info(f"环境加载资产数据：测试step {self.test_step_list}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = LSTMDRL(**self.model_param).to(self.device)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def train(self):
        dataloader = BasedDataLoader(self.sample_list)
        for epoch in range(self.num_epoch):
            for i, batch in enumerate(dataloader.generate_batches(self.batch_size)):
                loss = 0
                # 每个idx表示投资起点，input_list表示从这个投资起点每个时间步的起点
                for idx in batch:
                    input_list = [idx + i * self.step_size for i in range(self.num_steps)]
                    # 随机打乱当前batch内的序列顺序
                    random.shuffle(input_list)
                    input = self.generate_input(input_list).to(self.device)
                    actions = self.model(input)
                    # 计算每个trajectory的夏普率损失
                    loss += self.generate_sharp(actions, input_list)

                # 对每个batch里的样本进行训练, 表示每个trajectory的夏普率平均水平
                loss = loss / len(batch)
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                self.logger.info(f"Epoch {epoch}, Batch {i}, Loss: {loss.item()}")

            torch.save(self.model.state_dict(), os.path.join(self.cun_file, f'model_{epoch}.pth'))
            self.logger.info(f"Epoch {epoch} model test")
            self.test()
            self.model.train()


    def test(self):
        # self.model = LSTMDRL(**self.model_param).to(self.device)
        # self.model.load_state_dict(torch.load(os.path.join(self.cun_file, 'model.pth')))
        self.model.eval()
        # self.test_step_list为测试的时间步开始列表
        test_input = self.generate_input(self.test_step_list).to(self.device)
        actions = self.model(test_input)
        self.generate_estimate(actions, self.test_step_list)


    def generate_input(self, input_list):
        states = []
        for i, day in enumerate(input_list):
            state = self.features[:, day-self.look_back : day, :]
            state = self._normalize_window(state)
            state = torch.tensor(state, dtype=torch.float32)
            states.append(state)
        return torch.stack(states, dim=0)

    def generate_sharp(self, actions, input_list):
        total_loss = 0.0
        """获取当前所有股票的价格数据"""
        # 计算得到整个trajectory的夏普收益率，文中未考虑前一时间步的actions
        for i, day in enumerate(input_list):
            action=actions[i].unsqueeze(1)
            if day+self.step_size > self.prices.shape[1]:
                adjo = self.adjo[:, day: self.prices.shape[1]+1].to(self.device)
            else:
                adjo = self.adjo[:, day: day + self.step_size+1].to(self.device)

            # 计算每日的相对价值（相对于初始价格）
            relative_values = adjo / adjo[:, 0:1]  # 形状: (num_stocks, holding_period)
            # 计算每日的投资组合总价值
            portfolio_values = torch.sum(action * relative_values, dim=0)
            # 计算每日收益率
            portfolio_returns = (portfolio_values[1:] - portfolio_values[:-1]) / portfolio_values[:-1]
            # 计算每个股票收益率的均值和标准差（按股票维度计算）
            mean_return = torch.mean(portfolio_returns, dim=0)  # shape: (num_stocks,)
            std_return = torch.std(portfolio_returns, dim=0)  # shape: (num_stocks,)


            # 计算每个股票的夏普率（假设无风险收益率为0）
            risk_free_rate = 0.0
            # 避免除以零，添加一个极小值作为安全措施
            sharpe_loss = -(mean_return - risk_free_rate) / (std_return + 1e-10)
            total_loss += sharpe_loss

        return total_loss

    def generate_estimate(self, actions, input_list):
        # 得到投资组合在各个trajectory中的收益情况
        init_value = 1000
        weights = torch.repeat_interleave(
            input=actions,
            repeats=self.step_size,  # 每组重复的次数
            dim=0  # 在第0维（行）上重复
        ).detach().cpu().numpy()

        """获取当前所有股票的价格数据"""
        # 计算得到整个trajectory的夏普收益率，文中未考虑前一时间步的actions
        adjo = self.adjo[:, self.test_step_list[0]:self.test_step_list[0]+len(self.test_dates)].numpy()
        weights = weights[:adjo.shape[1]-1, :]
        start_day = input_list[0]
        input_list2 = [day-start_day for day in input_list]
        input_list2.append(adjo.shape[1]-1)
        for i, day in enumerate(input_list):
            prev_action=actions[i].unsqueeze(1).detach().cpu().numpy()
            for j in range(input_list2[i]+1, input_list2[i+1]):
                adjo_ratio = adjo[:,j:j+1]/adjo[:,j-1:j]
                prev_action = prev_action * adjo_ratio/sum(prev_action * adjo_ratio)
                weights[j,:] = prev_action.squeeze(-1)

        # 创建动作DataFrame（行为日期，列为资产名）
        actions_df = pd.DataFrame(
            data=weights,
            index=self.test_dates[:adjo.shape[1]-1],  # 使用日期作为索引
            columns=self.stocks
        )

        action_path = os.path.join(self.cun_file, 'actions')
        if not os.path.exists(action_path):
            os.makedirs(action_path)
            self.logger.info(f'创建action保存路径{action_path}')

        file_path = action_path + f"/test.csv"
        actions_df.to_csv(file_path)
        self.logger.info(f"动作数据已保存至：{file_path}")

        returns = np.sum(weights.T * (adjo[:, 1:] - adjo[:, :-1]) / adjo[:, :-1], axis=0)

        wealth_index = (1 + returns).cumprod()
        # 计算累计最大值（替代 pandas 的 cummax()）
        cum_max_wealth = np.maximum.accumulate(wealth_index)  # 每个时间步的累计最大值
        # 绩效指标
        ann_return = self.annualize_returns(returns.mean())
        ann_vol = self.annualize_volatility(returns.std())
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        max_dd = (wealth_index / cum_max_wealth - 1).min()
        cum_return = wealth_index[-1] - 1

        # 打印性能指标
        self.logger.info(f"\n=========== 回测结果: {self.cun_file}===========")
        self.logger.info(f"初始组合价值: {init_value:.2f}")
        self.logger.info(f"最终组合价值: {init_value*wealth_index[-1]:.2f}")
        self.logger.info("\n====== 测试区间绩效 ======")
        self.logger.info(f"累计收益: {cum_return:.2%}")
        self.logger.info(f"年化收益: {ann_return:.2%}")
        self.logger.info(f"年化波动率: {ann_vol:.2%}")
        self.logger.info(f"夏普比率: {sharpe:.2f}")
        self.logger.info(f"最大回撤: {abs(max_dd):.2%}")
        self.logger.info("=================================\n")

        # # 绘制图形
        self._plot_actions(actions_df)
        self._plot_returns(wealth_index,self.test_dates[:adjo.shape[1]-1])

        raw_folder = config.dataset['data_path']
        prices_df, adj_df = load_prices(raw_folder, self.stocks)
        contrib_df = compute_asset_contributions(
            actions_df, prices_df*adj_df,
            transaction_cost_pct=0.001,
            initial_value=1000
        )

        plot_price_and_contrib(
            actions_df, prices_df, contrib_df,
            save_path=f"{self.cun_file}/combined.png"
        )

    def get_train_index( self, start_date_str, end_date_str):
        """
        输入日期字符串，返回对应在 all_dates 中的索引
        """
        start = pd.to_datetime(start_date_str)
        end = pd.to_datetime(end_date_str)

        try:
            start_index=self.all_dates.index(start)
            end_index=self.all_dates.index(end)

        except ValueError:
            if  start < self.all_dates[0]:
                self.logger.info(f"日期 {start_date_str} 太小，start_date={self.all_dates[0]}！")
                start_index = 0
            elif start > self.all_dates[-1]:
                self.logger.info(f"日期 {start_date_str} 太大, 无法生成数据集")
                return
            else:
                self.logger.info(f"异常报错：{start_date_str}")
                return

            if end < self.all_dates[0]:
                self.logger.info(f"日期 {end_date_str} 太小，无法生成数据集！")
                return
            elif end > self.all_dates[-1]:
                self.logger.info(f"日期 {end_date_str} 太大, end_date={self.all_dates[-1]}！")
                end_index = len(self.all_dates)-1
            else:
                self.logger.info(f"异常报错：{end_date_str}")
                return
        finally:
            if start_index + self.look_back < len(self.all_dates):
                start_index = start_index + self.look_back # 表示样本起始位置
            else:
                return
            if end_index - self.step_size*self.num_steps > start_index:
                end_index = end_index - self.step_size*self.num_steps
            else:
                return
            return list(range(start_index, end_index+1))

    # 生成测试集每一个step的开头索引
    def get_test_index( self, start_date_str, end_date_str):
        """
        输入日期字符串，返回对应在 all_dates 中的索引
        """
        start = pd.to_datetime(start_date_str)
        end = pd.to_datetime(end_date_str)

        try:
            start_index=self.all_dates.index(start)
            end_index=self.all_dates.index(end)

        except ValueError:
            if end < self.all_dates[0]:
                self.logger.info(f"日期 {end_date_str} 太小，无法生成数据集！")
                return
            elif end > self.all_dates[-1]:
                self.logger.info(f"日期 {end_date_str} 太大, end_date={self.all_dates[-1]}！")
                end_index = len(self.all_dates)-1

            else:
                self.logger.info(f"异常报错：{end_date_str}")
                return
        finally:
            return list(range(start_index, end_index + 1, self.step_size))\
                , self.all_dates[start_index:end_index+1]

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

    def _plot_returns(self, returns,dates):
        """绘制收益率曲线"""
        plt.figure(figsize=(12, 6))
        plt.plot(dates,returns, label="Cumulative Returns")
        plt.title("Cumulative Returns")
        plt.xlabel("Date")
        plt.ylabel("Returns")
        plt.legend()
        plt.savefig(self.cun_file + f"/cumulative_returns.png", bbox_inches="tight")
        plt.close()

    def _plot_actions(self, actions_df: pd.DataFrame):
        """绘制资产配置变化图"""
        plt.figure(figsize=(15, 6))
        actions_df.plot(kind='area', stacked=True, title="Asset Allocation Over Time")
        plt.xlabel("Date")
        plt.ylabel("Weight")
        plt.savefig(self.cun_file + f"/asset_allocation.png", bbox_inches="tight")
        plt.close()

    # —— 工具函数 ——
    def compute_log_returns(self, prices):
        return np.log(prices / prices.shift(1)).dropna()

    def compute_simple_returns(self, prices):
        return prices.pct_change()

    def annualize_returns(self, mean_daily, periods_per_year=252):
        return mean_daily * periods_per_year

    def annualize_volatility(self, daily_vol, periods_per_year=252):
        return daily_vol * np.sqrt(periods_per_year)



# 原函数接口保持不变
def Alpha_stock(cun_path, logger):
    rl_trading = alphastock_main(cun_path, logger)
    rl_trading.train()
    # rl_trading.test()