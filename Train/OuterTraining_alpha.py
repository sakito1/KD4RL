# OuterTraining.py
import os
import random
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from utils import config
from utils.PriceMatrix import process_files
from Components.HierActor import OuterActor  # 你的 OuterActor 定义文件路径按实际项目调整

from utils.draw_process import (
    load_prices,
    load_weights,
    compute_asset_contributions,
    plot_price_and_contrib,
)

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib.font_manager")


class BasedDataLoader:
    def __init__(self, sample_list: List[int]):
        self.original_samples = sample_list.copy()
        self.num_samples = len(sample_list)

    def shuffle_dataset(self):
        random.shuffle(self.original_samples)

    def generate_batches(self, batch_size: int):
        self.shuffle_dataset()
        if batch_size <= 0:
            raise ValueError("batch_size 必须为正数")
        num_batches = (self.num_samples + batch_size - 1) // batch_size
        for i in range(num_batches):
            s = i * batch_size
            e = min((i + 1) * batch_size, self.num_samples)
            yield self.original_samples[s:e]


class OuterTrainingAlphaStyle:
    """
    外层策略训练（AlphaStock 风格）：
    - 不依赖 env.step
    - 用 [look_back] 的窗口特征，直接输出组合权重 action
    - 用 holding step_size 内的 Sharpe loss 训练
    - 每个 epoch 用验证集 Sharpe 选最优模型，最后在测试集回测输出动作与收益曲线
    """

    def __init__(self, cun_path: str, logger):
        self.cun_path = os.path.join(cun_path, "OuterTraining")
        os.makedirs(self.cun_path, exist_ok=True)
        self.logger = logger

        # ====== 直接复用 config.alphastcok 的训练超参 ======
        p = config.alphastcok
        self.look_back = p["look_back"]
        self.step_size = p["step_size"]
        self.num_epoch = p["num_epoch"]
        self.batch_size = p["batch_size"]
        self.num_steps = p["num_steps"]

        # ====== 数据区间 ======
        self.start_train_date = config.train_start_date
        self.end_train_date = config.train_end_date
        self.start_valid_date = getattr(config, "valid_start_date", None)
        self.end_valid_date = getattr(config, "valid_end_date", None)
        self.start_test_date = config.test_start_date
        self.end_test_date = config.test_end_date

        self.initial_amount = config.initial_amount

        # ====== 设备 ======
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ====== 读股票池 ======
        dataset = config.dataset
        with open(dataset["stocks_path"]) as f:
            self.stocks = [i.strip() for i in f.readlines()]

        # ====== 特征列 ======
        features_name = dataset["features_name"]
        temporals_name = dataset["temporals_name"]
        self.in_features = len(features_name) + len(temporals_name)

        # ====== 加载关键数据：features + prices + ssm_hidden ======
        # process_files 返回：
        #   data_tensor: (N,T,F)
        #   ssm_hidden : (N,T,H_ssm)  or None
        #   ssm_tensor : (N,T,6)  (你存的 gmm 参数)
        #   all_dates  : list[pd.Timestamp]
        #   prices     : (N,T,6)  (open/high/low/close/adjopen/adjclose)
        #   days       : (N,T,Tfeat)
        self.data_tensor, self.ssm_hidden, self.ssm_tensor, self.all_dates, _, _, self.prices, days_feature = \
            process_files(
                dataset["data_path"],
                self.stocks,
                features_name,
                temporals_name,
            )

        assert self.data_tensor.shape[0] == days_feature.shape[0], "资产数量不一致"
        assert self.data_tensor.shape[1] == days_feature.shape[1], "天数不一致"

        # 价格张量
        self.prices = torch.tensor(self.prices, dtype=torch.float32)
        # 你 AlphaStock 里用的是 prices[:,:,4] 作为 adjo；这里沿用
        self.adjo = self.prices[:, :, 4]  # adjopen

        # 拼接特征： (N,T,F+Tfeat)
        self.features = np.concatenate((self.data_tensor, days_feature), axis=2)

        # ====== 生成训练 / 验证 / 测试索引 ======
        self.sample_list = self.get_train_index(self.start_train_date, self.end_train_date)
        self.logger.info(f"[OuterTrainingAlpha] prices={self.prices.shape}, train_samples={len(self.sample_list)}")

        if self.start_valid_date is not None and self.end_valid_date is not None:
            self.valid_step_list, self.valid_dates = self.get_test_index(self.start_valid_date, self.end_valid_date)
            self.logger.info(f"[OuterTrainingAlpha] valid: {self.start_valid_date}~{self.end_valid_date}, "
                             f"steps={len(self.valid_step_list)}")
        else:
            self.valid_step_list, self.valid_dates = None, None
            self.logger.info("[OuterTrainingAlpha] 未配置验证集，跳过 validate 选模。")

        self.test_step_list, self.test_dates = self.get_test_index(self.start_test_date, self.end_test_date)
        self.logger.info(f"[OuterTrainingAlpha] test steps: {self.test_step_list[:5]} ... total={len(self.test_step_list)}")

        # ====== 建模：OuterActor ======
        outer_param = config.model_dict["HierAgent"]["model_param"]["outer_actor"].copy()
        outer_param["in_features"] = self.in_features

        self.model = OuterActor(**outer_param).to(self.device)
        self.optim = torch.optim.Adam(self.model.parameters(), lr=getattr(config, "lr_actor", 3e-4))

        # ====== 验证集最优模型记录 ======
        self.best_val_sharpe = -np.inf
        self.best_epoch = -1

        # ====== 规范化开关 ======
        self.if_norm = getattr(config, "if_norm", True)

    # ========================= 训练主循环 =========================
    def train(self):
        dataloader = BasedDataLoader(self.sample_list)

        for epoch in range(self.num_epoch):
            self.model.train()
            for bi, batch in enumerate(dataloader.generate_batches(self.batch_size)):
                loss = 0.0

                for idx in batch:
                    # 每个 idx 是一个“trajectory 的起点”
                    input_list = [idx + i * self.step_size for i in range(self.num_steps)]
                    random.shuffle(input_list)

                    outer_x, outer_ssm = self.generate_input(input_list)
                    outer_x = outer_x.to(self.device)
                    outer_ssm = outer_ssm.to(self.device)

                    actions = self.model(outer_x, outer_ssm)  # [num_traj, N]
                    loss = loss + self.generate_sharp(actions, input_list)

                loss = loss / max(len(batch), 1)
                self.optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.optim.step()

                self.logger.info(f"[Epoch {epoch}] Batch {bi} Loss={loss.item():.6f}")

            # ======= epoch 结束：验证集 Sharpe 选模（与 AlphaStock 完全一致） =======
            val_sharpe = self.validate()
            self.logger.info(f"[Epoch {epoch}] valid Sharpe={val_sharpe:.4f}")

            if val_sharpe > self.best_val_sharpe:
                self.best_val_sharpe = val_sharpe
                self.best_epoch = epoch
                best_path = os.path.join(self.cun_path, "best_model.pth")
                torch.save(self.model.state_dict(), best_path)
                self.logger.info(f"[VALID] Sharpe 提升，保存最优模型：{best_path}")

            # 每个 epoch 都存一下
            epoch_path = os.path.join(self.cun_path, f"model_{epoch}.pth")
            torch.save(self.model.state_dict(), epoch_path)

    # ========================= 验证：仅用于模型选择 =========================
    def validate(self) -> float:
        if self.valid_step_list is None or len(self.valid_step_list) == 0:
            return -np.inf

        self.model.eval()
        with torch.no_grad():
            val_x, val_ssm = self.generate_input(self.valid_step_list)
            val_x = val_x.to(self.device)
            val_ssm = val_ssm.to(self.device)

            actions = self.model(val_x, val_ssm)  # [num_steps, N]

            weights = torch.repeat_interleave(actions, repeats=self.step_size, dim=0).detach().cpu().numpy()

            adjo = self.adjo[:, self.valid_step_list[0]:
                                self.valid_step_list[0] + len(self.valid_dates)].numpy()
            weights = weights[:adjo.shape[1] - 1, :]

            # 漂移更新（与 AlphaStock 一致）
            start_day = self.valid_step_list[0]
            input_list2 = [day - start_day for day in self.valid_step_list]
            input_list2.append(adjo.shape[1] - 1)

            for i, day in enumerate(self.valid_step_list):
                prev_action = actions[i].unsqueeze(1).detach().cpu().numpy()
                for j in range(input_list2[i] + 1, input_list2[i + 1]):
                    adjo_ratio = adjo[:, j:j + 1] / adjo[:, j - 1:j]
                    prev_action = prev_action * adjo_ratio / np.sum(prev_action * adjo_ratio)
                    weights[j, :] = prev_action.squeeze(-1)

            returns = np.sum(
                weights.T * (adjo[:, 1:] - adjo[:, :-1]) / adjo[:, :-1],
                axis=0
            )

            mean_ret = returns.mean()
            vol_ret = returns.std()
            if vol_ret <= 0:
                return -np.inf

            ann_return = self.annualize_returns(mean_ret)
            ann_vol = self.annualize_volatility(vol_ret)
            return float(ann_return / ann_vol)

    # ========================= 测试：加载最优模型回测 =========================
    def test(self):
        if self.best_epoch >= 0:
            best_path = os.path.join(self.cun_path, "best_model.pth")
            self.logger.info(f"[TEST] 加载验证集最优模型 epoch={self.best_epoch}：{best_path}")
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))
        else:
            last_path = os.path.join(self.cun_path, f"model_{self.num_epoch - 1}.pth")
            self.logger.info(f"[TEST] 无验证集，加载最后模型：{last_path}")
            self.model.load_state_dict(torch.load(last_path, map_location=self.device))

        self.model.eval()
        test_x, test_ssm = self.generate_input(self.test_step_list)
        test_x = test_x.to(self.device)
        test_ssm = test_ssm.to(self.device)

        with torch.no_grad():
            actions = self.model(test_x, test_ssm)
        self.generate_estimate(actions, self.test_step_list)

    # ========================= 输入构造：features + ssm_hidden =========================
    def generate_input(self, input_list: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回：
          outer_x   : [B, N, look_back, F]
          outer_ssm : [B, N, 1, H_ssm]   (取 day-1 的 hidden，放到长度1的时间维上)
        """
        states = []
        ssm_states = []

        for day in input_list:
            # features window
            state = self.features[:, day - self.look_back: day, :]  # (N, look_back, F)
            if self.if_norm:
                state = self._normalize_window(state)
            states.append(torch.tensor(state, dtype=torch.float32))

            # ssm hidden：取 day-1（对应“当前决策日之前”的隐状态），并扩出 time_len=1
            if self.ssm_hidden is None:
                # 没有 hidden 就用 0 填
                ssm = np.zeros((self.features.shape[0], 1, getattr(config, "embed_dim", 32)), dtype=np.float32)
            else:
                # ssm_hidden: (N, T, H)
                t = max(day - 1, 0)
                ssm = self.ssm_hidden[:, t:t + 1, :].astype(np.float32)  # (N,1,H)
            ssm_states.append(torch.tensor(ssm, dtype=torch.float32))

        outer_x = torch.stack(states, dim=0)       # (B,N,L,F)
        outer_ssm = torch.stack(ssm_states, dim=0) # (B,N,1,H)
        return outer_x, outer_ssm

    # ========================= Sharpe loss（沿用 AlphaStock 写法） =========================
    def generate_sharp(self, actions: torch.Tensor, input_list: List[int]) -> torch.Tensor:
        """
        actions: [B, N]  每个 step 的组合权重（已归一化）
        """
        total_loss = 0.0

        for i, day in enumerate(input_list):
            action = actions[i].unsqueeze(1)  # (N,1)

            if day + self.step_size > self.prices.shape[1]:
                adjo = self.adjo[:, day: self.prices.shape[1] + 1].to(self.device)
            else:
                adjo = self.adjo[:, day: day + self.step_size + 1].to(self.device)

            relative_values = adjo / adjo[:, 0:1]               # (N, holding)
            portfolio_values = torch.sum(action * relative_values, dim=0)  # (holding,)
            portfolio_returns = (portfolio_values[1:] - portfolio_values[:-1]) / portfolio_values[:-1]  # (holding-1,)

            mean_return = torch.mean(portfolio_returns, dim=0)
            std_return = torch.std(portfolio_returns, dim=0)

            sharpe_loss = -(mean_return - 0.0) / (std_return + 1e-10)
            total_loss = total_loss + sharpe_loss

        return total_loss

    # ========================= 回测输出（沿用 AlphaStock） =========================
    def generate_estimate(self, actions: torch.Tensor, input_list: List[int]):
        init_value = 1000

        weights = torch.repeat_interleave(actions, repeats=self.step_size, dim=0).detach().cpu().numpy()

        adjo = self.adjo[:, self.test_step_list[0]: self.test_step_list[0] + len(self.test_dates)].numpy()
        weights = weights[:adjo.shape[1] - 1, :]

        start_day = input_list[0]
        input_list2 = [day - start_day for day in input_list]
        input_list2.append(adjo.shape[1] - 1)

        for i, day in enumerate(input_list):
            prev_action = actions[i].unsqueeze(1).detach().cpu().numpy()
            for j in range(input_list2[i] + 1, input_list2[i + 1]):
                adjo_ratio = adjo[:, j:j + 1] / adjo[:, j - 1:j]
                prev_action = prev_action * adjo_ratio / np.sum(prev_action * adjo_ratio)
                weights[j, :] = prev_action.squeeze(-1)

        actions_df = pd.DataFrame(
            data=weights,
            index=self.test_dates[:adjo.shape[1] - 1],
            columns=self.stocks
        )

        action_path = os.path.join(self.cun_path, "actions")
        os.makedirs(action_path, exist_ok=True)
        file_path = os.path.join(action_path, "test.csv")
        actions_df.to_csv(file_path)
        self.logger.info(f"[TEST] 动作保存：{file_path}")

        returns = np.sum(weights.T * (adjo[:, 1:] - adjo[:, :-1]) / adjo[:, :-1], axis=0)
        wealth_index = (1 + returns).cumprod()
        cum_max_wealth = np.maximum.accumulate(wealth_index)

        ann_return = self.annualize_returns(returns.mean())
        ann_vol = self.annualize_volatility(returns.std())
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        max_dd = (wealth_index / cum_max_wealth - 1).min()
        cum_return = wealth_index[-1] - 1

        self.logger.info(f"\n=========== 回测结果: {self.cun_path} ===========")
        self.logger.info(f"初始组合价值: {init_value:.2f}")
        self.logger.info(f"最终组合价值: {init_value * wealth_index[-1]:.2f}")
        self.logger.info("====== 测试区间绩效 ======")
        self.logger.info(f"累计收益: {cum_return:.2%}")
        self.logger.info(f"年化收益: {ann_return:.2%}")
        self.logger.info(f"年化波动率: {ann_vol:.2%}")
        self.logger.info(f"夏普比率: {sharpe:.2f}")
        self.logger.info(f"最大回撤: {abs(max_dd):.2%}")
        self.logger.info("=================================\n")

        self._plot_actions(actions_df)
        self._plot_returns(wealth_index, self.test_dates[:adjo.shape[1] - 1])

        raw_folder = config.dataset["data_path"]
        prices_df, adj_df = load_prices(raw_folder, self.stocks)
        contrib_df = compute_asset_contributions(
            actions_df, prices_df * adj_df,
            transaction_cost_pct=0.001,
            initial_value=1000
        )
        plot_price_and_contrib(
            actions_df, prices_df, contrib_df,
            save_path=f"{self.cun_path}/combined.png"
        )

    # ========================= 索引生成（直接复用 AlphaStock） =========================
    def get_train_index(self, start_date_str: str, end_date_str: str) -> List[int]:
        start = pd.to_datetime(start_date_str)
        end = pd.to_datetime(end_date_str)

        try:
            start_index = self.all_dates.index(start)
        except ValueError:
            if start < self.all_dates[0]:
                self.logger.info(f"[get_train_index] start<{self.all_dates[0]}，截断到数据开始")
                start_index = 0
            elif start > self.all_dates[-1]:
                self.logger.info(f"[get_train_index] start>{self.all_dates[-1]}，无训练样本")
                return []
            else:
                self.logger.info("[get_train_index] start 不在 all_dates 中，检查日期格式")
                return []

        try:
            end_index = self.all_dates.index(end)
        except ValueError:
            if end < self.all_dates[0]:
                self.logger.info(f"[get_train_index] end<{self.all_dates[0]}，无训练样本")
                return []
            elif end > self.all_dates[-1]:
                self.logger.info(f"[get_train_index] end>{self.all_dates[-1]}，截断到数据结束")
                end_index = len(self.all_dates) - 1
            else:
                self.logger.info("[get_train_index] end 不在 all_dates 中，检查日期格式")
                return []

        effective_start = max(start_index, self.look_back)
        max_traj_span = self.step_size * self.num_steps
        effective_end = min(end_index - max_traj_span, len(self.all_dates) - 1)

        if effective_end < effective_start:
            self.logger.info("[get_train_index] 约束下无有效训练样本")
            return []

        sample_list = list(range(effective_start, effective_end + 1))
        self.logger.info(f"[get_train_index] idx范围[{effective_start},{effective_end}], n={len(sample_list)}")
        return sample_list

    def get_test_index(self, start_date_str: str, end_date_str: str) -> Tuple[List[int], List[pd.Timestamp]]:
        start = pd.to_datetime(start_date_str)
        end = pd.to_datetime(end_date_str)

        try:
            start_index = self.all_dates.index(start)
        except ValueError:
            if start < self.all_dates[0]:
                self.logger.info(f"[get_test_index] start<{self.all_dates[0]}，截断到数据开始")
                start_index = 0
            elif start > self.all_dates[-1]:
                self.logger.info(f"[get_test_index] start>{self.all_dates[-1]}，无法生成 step_list")
                return [], []
            else:
                self.logger.info("[get_test_index] start 不在 all_dates 中，检查日期格式")
                return [], []

        try:
            end_index = self.all_dates.index(end)
        except ValueError:
            if end < self.all_dates[0]:
                self.logger.info(f"[get_test_index] end<{self.all_dates[0]}，无法生成 step_list")
                return [], []
            elif end > self.all_dates[-1]:
                self.logger.info(f"[get_test_index] end>{self.all_dates[-1]}，截断到数据结束")
                end_index = len(self.all_dates) - 1
            else:
                self.logger.info("[get_test_index] end 不在 all_dates 中，检查日期格式")
                return [], []

        effective_start = max(start_index, self.look_back)
        effective_end = end_index
        if effective_end < effective_start:
            self.logger.info("[get_test_index] look_back 约束下无有效 step")
            return [], []

        step_list = list(range(effective_start, effective_end + 1, self.step_size))
        dates = self.all_dates[effective_start:effective_end + 1]
        self.logger.info(f"[get_test_index] idx范围[{effective_start},{effective_end}], steps={len(step_list)}")
        return step_list, dates

    # ========================= utils =========================
    def _normalize_window(self, window: np.ndarray) -> np.ndarray:
        eps = 1e-8
        mean = window.mean(axis=1, keepdims=True)
        std = window.std(axis=1, keepdims=True)
        return (window - mean) / (std + eps)

    def annualize_returns(self, mean_daily, periods_per_year=252):
        return mean_daily * periods_per_year

    def annualize_volatility(self, daily_vol, periods_per_year=252):
        return daily_vol * np.sqrt(periods_per_year)

    def _plot_returns(self, wealth_index, dates):
        plt.figure(figsize=(12, 6))
        plt.plot(dates, wealth_index, label="Wealth Index")
        plt.title("Wealth Index")
        plt.xlabel("Date")
        plt.ylabel("Wealth")
        plt.legend()
        plt.savefig(os.path.join(self.cun_path, "wealth_index.png"), bbox_inches="tight")
        plt.close()

    def _plot_actions(self, actions_df: pd.DataFrame):
        plt.figure(figsize=(15, 6))
        actions_df.plot(kind="area", stacked=True, title="Asset Allocation Over Time")
        plt.xlabel("Date")
        plt.ylabel("Weight")
        plt.savefig(os.path.join(self.cun_path, "asset_allocation.png"), bbox_inches="tight")
        plt.close()


# 保持你原本类似 Alpha_stock(...) 的调用风格
def Outer_train_alpha(cun_path, logger):
    trainer = OuterTrainingAlphaStyle(cun_path, logger)
    trainer.train()
    trainer.test()
