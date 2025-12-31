from utils.Log import create_logger
from env import *
import utils.config as config
from utils.draw_process import (
    load_prices,
    load_weights,
    compute_asset_contributions,
    plot_price_and_contrib,
)
from agent import *
import os
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import argparse
import pandas as pd
import sys
import re
import random
from typing import List

class OuterTraining:
    def __init__(self, cun_path, logger):
        self.cun_path = cun_path
        self.logger = logger
        self.T = config.outer_horizon
        self.env = None
        self.agent = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def compute_sharpe(self, returns: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        returns: [T] 的日收益率张量（含梯度）
        返回：标量 Sharpe 比率（含梯度）
        """
        mean = returns.mean()
        std = returns.std(unbiased=False).clamp_min(eps)
        sharpe = mean / std * torch.sqrt(torch.tensor(252.0, device=self.device))
        return sharpe

    # def simulate_one_episode(
    #         self,
    #         env: Hier_Env,
    #         agent: HierAgent,
    #         start_day: int,
    #         horizon: int,
    #         mdd_thresh: float = 0.10,
    #         max_hold: int = 60,
    # ) -> torch.Tensor:
    #     """
    #     使用「整段 RL Sharpe」作为一个 episode 的目标（可反传）。
    #     固定持有期：只按 max_hold 触发调仓（不减 BH Sharpe）。
    #     """
    #     device = self.device
    #
    #     # --------- ratio_all 统一为 torch，并放到 device ----------
    #     ratio_all = env.ratio
    #     if not torch.is_tensor(ratio_all):
    #         ratio_all = torch.tensor(ratio_all, dtype=torch.float32, device=device)
    #     else:
    #         ratio_all = ratio_all.to(device=device, dtype=torch.float32)
    #
    #     tc = float(env.transaction_cost_pct)
    #
    #     assert start_day + horizon <= ratio_all.shape[1], "起点 + horizon 超出 ratio 序列长度"
    #
    #     # 初始净值（不需要梯度）
    #     pv = torch.ones(1, device=device)
    #     pv_peak = pv.clone()
    #     hold_len = torch.zeros(1, dtype=torch.long, device=device)
    #
    #     # ====== RL 策略：整段 Sharpe 的在线统计（保梯度）======
    #     sum_r = torch.zeros(1, device=device)
    #     sum_r2 = torch.zeros(1, device=device)
    #     n_steps = 0
    #
    #     # ===== 第一次 outer_action =====
    #     day0 = start_day
    #     outer_state, outer_ssm_hidden = env.get_outer_state(t=day0)
    #
    #     # 确保输入在 device
    #     outer_state_b = outer_state.to(device=device, dtype=torch.float32).unsqueeze(0)
    #     outer_ssm_hidden_b = outer_ssm_hidden.to(device=device, dtype=torch.float32).unsqueeze(0)
    #
    #     w_real = agent.outer_actor(outer_state_b, outer_ssm_hidden_b).squeeze(0)  # [N]
    #
    #     for step in range(horizon):
    #         day_idx = start_day + step
    #         r_t = ratio_all[:, day_idx]  # [N] 常数（无梯度）
    #
    #         # ---------- 1) 价格漂移 ----------
    #         gross_factor = torch.sum(w_real * r_t)  # 标量，有梯度
    #         w_after = w_real * r_t
    #         w_after = w_after / (w_after.sum() + 1e-12)
    #
    #         pv_temp = pv * gross_factor.clamp_min(1e-8)
    #         pv_peak = torch.maximum(pv_peak, pv_temp)
    #         mdd = 1.0 - pv_temp / pv_peak  # 目前不触发，用于你未来扩展
    #
    #         hold_len = hold_len + 1
    #
    #         if step < horizon - 1:
    #             # 固定持有期：仅按 max_hold 调仓
    #             need_rebalance = (hold_len >= max_hold)
    #         else:
    #             need_rebalance = torch.tensor(False, device=device)
    #
    #         if bool(need_rebalance):
    #             day_next = day_idx + 1
    #             outer_state_next, outer_ssm_hidden_next = env.get_outer_state(t=day_next)
    #
    #             outer_state_next_b = outer_state_next.to(device=device, dtype=torch.float32).unsqueeze(0)
    #             outer_ssm_hidden_next_b = outer_ssm_hidden_next.to(device=device, dtype=torch.float32).unsqueeze(0)
    #
    #             w_new = agent.outer_actor(outer_state_next_b, outer_ssm_hidden_next_b).squeeze(0)
    #
    #             turnover = torch.sum(torch.abs(w_new - w_after))
    #             net_factor = gross_factor - tc * turnover
    #             net_factor = net_factor.clamp_min(1e-6)
    #
    #             w_real = w_new
    #             hold_len.zero_()
    #         else:
    #             net_factor = gross_factor.clamp_min(1e-6)
    #             w_real = w_after
    #
    #         # --- 2) RL 日收益 & 在线统计 Sharpe ---
    #         ret_t = net_factor - 1.0  # 标量，有梯度
    #         sum_r = sum_r + ret_t
    #         sum_r2 = sum_r2 + ret_t * ret_t
    #         n_steps += 1
    #
    #         pv = pv * net_factor
    #         pv_peak = torch.maximum(pv_peak, pv)
    #
    #     # ===== 结束，计算 RL Sharpe（有梯度）=====
    #     denom = max(n_steps, 1)
    #     mean = sum_r / denom
    #     var = (sum_r2 / denom) - mean * mean
    #     std = torch.sqrt(var.clamp_min(1e-8))
    #     sharpe = mean / std * torch.sqrt(torch.tensor(252.0, device=device))
    #
    #     return sharpe.squeeze()

    def simulate_one_episode(
        self,
        env: Hier_Env,
        agent: HierAgent,
        start_day: int,
        horizon: int,
        mdd_thresh: float = 0.10,
        max_hold: int = 60,
    ) -> torch.Tensor:
        """
        使用「整段 Sharpe_excess（RL 相对等权 BH）」作为一个 episode 的奖励。
        不分段，在线统计均值和方差，保持梯度。
        """
        device = self.device
        ratio_all: torch.Tensor = env.ratio
        tc = env.transaction_cost_pct

        assert start_day + horizon <= ratio_all.shape[1], \
            "起点 + horizon 超出 ratio 序列长度"

        # 初始净值
        pv = torch.ones(1, device=self.device)
        pv_peak = pv.clone()
        hold_len = torch.zeros(1, dtype=torch.long, device=self.device)

        # ====== RL 策略：整段 Sharpe 的在线统计 ======
        sum_r = torch.zeros(1, device=self.device)
        sum_r2 = torch.zeros(1, device=self.device)
        n_steps = 0

        # ====== 等权 BH 基准：整段 Sharpe 的在线统计 ======
        num_assets = ratio_all.shape[0]
        w_bh = torch.ones(num_assets, device=self.device) / num_assets

        bh_sum_r = torch.zeros(1, device=self.device)
        bh_sum_r2 = torch.zeros(1, device=self.device)
        bh_steps = 0

        # ===== 第一次 outer_action =====
        day0 = start_day
        outer_state, outer_ssm_hidden = env.get_outer_state(t=day0)
        outer_state_b = outer_state.unsqueeze(0)
        outer_ssm_hidden_b = outer_ssm_hidden.unsqueeze(0)

        w_real = agent.outer_actor(outer_state_b, outer_ssm_hidden_b).squeeze(0)

        for step in range(horizon):
            day_idx = start_day + step
            r_t = ratio_all[:, day_idx]  # [N]

            # ---------- 1) RL 策略：价格漂移 ----------
            gross_factor = torch.sum(w_real * r_t)
            w_after = w_real * r_t
            w_after = w_after / (w_after.sum() + 1e-12)

            pv_temp = pv * gross_factor.clamp_min(1e-8)
            pv_peak = torch.maximum(pv_peak, pv_temp)
            mdd = 1.0 - pv_temp / pv_peak

            hold_len = hold_len + 1

            if step < horizon - 1:
                # 保持「持有时间不变」：只按 max_hold 触发调仓
                # need_rebalance = (mdd > mdd_thresh) | (hold_len >= max_hold)
                need_rebalance = (hold_len >= max_hold)
            else:
                need_rebalance = torch.tensor(False, device=self.device)

            if bool(need_rebalance):
                day_next = day_idx + 1
                outer_state_next, outer_ssm_hidden_next = env.get_outer_state(t=day_next)
                outer_state_next_b = outer_state_next.unsqueeze(0)
                outer_ssm_hidden_next_b = outer_ssm_hidden_next.unsqueeze(0)

                actions_next = agent.outer_actor(outer_state_next_b, outer_ssm_hidden_next_b)
                w_new = actions_next.squeeze(0)

                turnover = torch.sum(torch.abs(w_new - w_after))
                net_factor = gross_factor - tc * turnover
                net_factor = net_factor.clamp_min(1e-6)

                w_real = w_new
                hold_len.zero_()
            else:
                net_factor = gross_factor.clamp_min(1e-6)
                w_real = w_after

            # --- 2) RL 日收益 & 在线统计 Sharpe 所需量 ---
            ret_t = net_factor - 1.0  # scalar, 带梯度
            sum_r = sum_r + ret_t
            sum_r2 = sum_r2 + ret_t * ret_t
            n_steps += 1

            pv = pv * net_factor
            pv_peak = torch.maximum(pv_peak, pv)

            # ================= 等权 BH 策略轨迹 =================
            # 等权 BH：在 start_day 等权买入，之后只被动跟随价格漂移（无交易成本，无再平衡触发）
            gross_factor_bh = torch.sum(w_bh * r_t)  # 标量（不含梯度）
            w_bh_after = w_bh * r_t
            w_bh_after = w_bh_after / (w_bh_after.sum() + 1e-12)
            w_bh = w_bh_after  # 持续 buy-and-hold 漂移

            ret_bh_t = gross_factor_bh - 1.0  # scalar，常数图
            bh_sum_r = bh_sum_r + ret_bh_t
            bh_sum_r2 = bh_sum_r2 + ret_bh_t * ret_bh_t
            bh_steps += 1

        # ===== 结束，计算 RL Sharpe =====
        mean = sum_r / max(n_steps, 1)
        var = (sum_r2 / max(n_steps, 1)) - mean * mean
        std = torch.sqrt(var.clamp_min(1e-8))
        sharpe = mean / std * torch.sqrt(torch.tensor(252.0, device=self.device))

        # ===== 结束，计算 等权 BH Sharpe =====
        bh_mean = bh_sum_r / max(bh_steps, 1)
        bh_var = (bh_sum_r2 / max(bh_steps, 1)) - bh_mean * bh_mean
        bh_std = torch.sqrt(bh_var.clamp_min(1e-8))
        sharpe_bh = bh_mean / bh_std * torch.sqrt(torch.tensor(252.0, device=self.device))

        # ===== 返回 RL 超额 Sharpe（相对等权 BH） =====
        sharpe_excess = sharpe - sharpe_bh
        return sharpe_excess.squeeze()

    def _eval_outer_on_env(
        self,
        env: Hier_Env,
        agent: HierAgent,
        mdd_thresh: float,
        max_hold: int,
    ):
        """
        通用评估函数：给定 env（可以是 val 或 test），
        返回 { 'final_value', 'total_return', 'sharpe', 'pv_path' }。
        这里直接用「日度收益 Sharpe」，不和等权 BH 做差。
        """
        ratio_all: torch.Tensor = env.ratio.to(self.device)
        start_idx = getattr(env, "start_pos", 0)
        end_idx = getattr(env, "end_pos", ratio_all.shape[1])
        last_ratio_idx = end_idx - 1

        num_assets = ratio_all.shape[0]
        tc = env.transaction_cost_pct
        initial_amount = torch.tensor(float(env.initial_amount), device=self.device)

        pv = initial_amount.clone()
        pv_peak_seg = pv.clone()
        pv_peak_global = pv.clone()
        hold_len = torch.zeros(1, dtype=torch.long, device=self.device)

        daily_returns: List[float] = []
        pv_path: List[float] = [float(pv.item())]

        # 初始 outer 动作
        with torch.no_grad():
            outer_state, outer_ssm_hidden = env.get_outer_state(t=start_idx)
            outer_state_b = outer_state.unsqueeze(0).to(self.device)
            outer_ssm_hidden_b = outer_ssm_hidden.unsqueeze(0).to(self.device)

            w_real = agent.outer_actor(outer_state_b, outer_ssm_hidden_b).squeeze(0)
            w_real = w_real / (w_real.sum() + 1e-12)

        with torch.no_grad():
            for day in range(start_idx, last_ratio_idx + 1):
                r_t = ratio_all[:, day]

                # 价格漂移
                gross_factor = torch.sum(w_real * r_t)
                w_after = w_real * r_t
                w_after = w_after / (w_after.sum() + 1e-12)

                pv_temp = pv * gross_factor.clamp_min(1e-8)

                pv_peak_seg = torch.maximum(pv_peak_seg, pv_temp)
                pv_peak_global = torch.maximum(pv_peak_global, pv_temp)

                mdd_seg = 1.0 - pv_temp / pv_peak_seg
                # mdd_global = 1.0 - pv_temp / pv_peak_global

                hold_len += 1

                # 验证/测试这里与训练保持一致：只按 max_hold 触发调仓
                if day < last_ratio_idx:
                    need_rebalance = (hold_len >= max_hold)
                else:
                    need_rebalance = torch.tensor(False, device=self.device)

                if bool(need_rebalance):
                    next_day = day + 1
                    outer_state_next, outer_ssm_hidden_next = env.get_outer_state(t=next_day)
                    outer_state_next_b = outer_state_next.unsqueeze(0).to(self.device)
                    outer_ssm_hidden_next_b = outer_ssm_hidden_next.unsqueeze(0).to(self.device)

                    w_new = agent.outer_actor(outer_state_next_b, outer_ssm_hidden_next_b).squeeze(0)
                    w_new = w_new / (w_new.sum() + 1e-12)

                    turnover = torch.sum(torch.abs(w_new - w_after))
                    net_factor = gross_factor - tc * turnover
                    net_factor = net_factor.clamp_min(1e-6)

                    w_real = w_new
                    hold_len.zero_()
                    reset_seg_peak = True
                else:
                    net_factor = gross_factor.clamp_min(1e-6)
                    w_real = w_after
                    reset_seg_peak = False

                # 更新净值和记录
                ret_t = net_factor - 1.0
                daily_returns.append(float(ret_t.item()))

                pv = pv * net_factor
                if reset_seg_peak:
                    pv_peak_seg = pv.clone()
                else:
                    pv_peak_seg = torch.maximum(pv_peak_seg, pv)

                pv_peak_global = torch.maximum(pv_peak_global, pv)
                pv_path.append(float(pv.item()))

        returns_tensor = torch.tensor(daily_returns, dtype=torch.float32, device=self.device)
        sharpe = self.compute_sharpe(returns_tensor)
        final_value = float(pv.item())
        total_return = final_value / float(initial_amount.item()) - 1.0

        return {
            "final_value": final_value,
            "total_return": total_return,
            "sharpe": sharpe,
            "pv_path": pv_path,
        }

    # ===================== 训练主循环（outer only） =====================
    def train_outer_only(
            self,
            num_epochs: int = 2,
            batch_size: int = None,
            mdd_thresh: float = 0.10,
            max_hold: int = 60,
            save_every: int = 1,
            save_dir: str = "./runs_outer_only",
            # --------- Early Stopping ---------
            early_stop_patience: int = 2,  # 连续多少个 epoch 没提升就停止
            early_stop_warmup: int = 5,  # 前多少个 epoch 不早停（先跑热身）
    ):
        os.makedirs(save_dir, exist_ok=True)

        # ---------- 训练环境（train） ----------
        env = Hier_Env(
            mode="train",
            dataset=config.dataset,
            outer_window=config.outer_window,
            inner_window=config.inner_window,
            start_date=config.train_start_date,
            end_date=config.train_end_date,
            initial_amount=config.initial_amount,
            transaction_cost_pct=config.TRANSACTION_COST_RATE,
            cun_file=save_dir,
            logger=self.logger,
        )

        # ---------- 验证环境（val） ----------
        val_env = Hier_Env(
            mode="val",
            dataset=config.dataset,
            outer_window=config.outer_window,
            inner_window=config.inner_window,
            start_date=config.valid_start_date,
            end_date=config.valid_end_date,
            initial_amount=config.initial_amount,
            transaction_cost_pct=config.TRANSACTION_COST_RATE,
            cun_file=os.path.join(save_dir, "val"),
            logger=self.logger,
        )

        # ---------- 创建 agent（只关心 outer 部分） ----------
        action_dim = env.action_dim
        agent = HierAgent(action_dim=action_dim, extractor_type="HierAgent")
        outer_optim = agent.outer_actor_optim

        if batch_size is None:
            batch_size = config.outer_batch_size

        horizon = config.min_trade_days
        self.logger.info(f"outer_horizon = {horizon}, batch_size = {batch_size}")

        # 验证集最优 Sharpe 记录
        best_val_sharpe = -1e9
        best_val_epoch = -1
        best_val_model_path = None

        # --------- EarlyStop 状态 ---------
        no_improve_epochs = 0

        # 训练起点
        all_starts = list(env.train_start)
        self.logger.info(f"总有效样本数(来自 env.train_start): {len(all_starts)}")

        agent.outer_actor.train()

        for epoch in range(1, num_epochs + 1):
            random.shuffle(all_starts)
            epoch_sharpes = []
            sample_idx = 0
            batch_id = 0

            pbar = tqdm(total=len(all_starts), desc=f"Train Epoch {epoch}", ncols=100)

            while sample_idx < len(all_starts):
                outer_optim.zero_grad()

                batch_sharpes_scalar = []  # 日志用
                batch_sharpes_tensor = []  # 反传用（保留梯度）

                for _ in range(batch_size):
                    if sample_idx >= len(all_starts):
                        break

                    start_day = all_starts[sample_idx]
                    sample_idx += 1

                    sharpe_i = self.simulate_one_episode(
                        env=env,
                        agent=agent,
                        start_day=start_day,
                        horizon=horizon,
                        mdd_thresh=mdd_thresh,
                        max_hold=max_hold,
                    )
                    batch_sharpes_tensor.append(sharpe_i)
                    batch_sharpes_scalar.append(sharpe_i.detach().item())

                if not batch_sharpes_tensor:
                    break

                cur_bs = len(batch_sharpes_tensor)

                sharpe_tensor = torch.stack(batch_sharpes_tensor, dim=0)  # [cur_bs]
                loss = -sharpe_tensor.mean()
                loss.backward()

                batch_mean_sharpe = sum(batch_sharpes_scalar) / cur_bs
                preview = np.round(batch_sharpes_scalar[:5], 4).tolist()
                self.logger.info(
                    f"[Epoch {epoch}] Batch {batch_id} | "
                    f"batch_size={cur_bs} | "
                    f"batch_mean_sharpe={batch_mean_sharpe:.4f} | "
                    f"sharpe_samples(head)={preview}"
                )
                batch_id += 1

                epoch_sharpes.extend(batch_sharpes_scalar)
                pbar.update(cur_bs)

                torch.nn.utils.clip_grad_norm_(agent.outer_actor.parameters(), max_norm=5.0)
                outer_optim.step()

            pbar.close()
            mean_epoch_sharpe = sum(epoch_sharpes) / max(len(epoch_sharpes), 1)
            self.logger.info(
                f"[Epoch {epoch}/{num_epochs}] train_mean_sharpe = {mean_epoch_sharpe:.4f}"
            )

            # ① 保存当前 epoch 的模型
            if epoch % save_every == 0 or epoch == num_epochs:
                ckpt_path = os.path.join(save_dir, f"outer_only_epoch{epoch}.pth")
                agent.save_model(ckpt_path)
                self.logger.info(f"已保存模型: {ckpt_path}")

            # ② 在验证集上评估 Sharpe，用于模型选择
            with torch.no_grad():
                val_result = self._eval_outer_on_env(
                    env=val_env,
                    agent=agent,
                    mdd_thresh=mdd_thresh,
                    max_hold=max_hold,
                )
            val_sharpe = (
                float(val_result["sharpe"].item())
                if isinstance(val_result["sharpe"], torch.Tensor)
                else float(val_result["sharpe"])
            )
            self.logger.info(
                f"[Epoch {epoch}/{num_epochs}] "
                f"train_mean_sharpe={mean_epoch_sharpe:.4f} | val_sharpe={val_sharpe:.4f}"
            )

            # ③ 记录并保存验证集最优模型 + Early Stopping
            improved = val_sharpe > best_val_sharpe

            if improved:
                best_val_sharpe = val_sharpe
                best_val_epoch = epoch
                best_val_model_path = os.path.join(save_dir, "outer_only_best_val.pth")
                agent.save_model(best_val_model_path)
                self.logger.info(
                    f"[Val] 更新最佳模型: epoch={epoch}, "
                    f"val_sharpe={best_val_sharpe:.4f}, "
                    f"已保存到 {best_val_model_path}"
                )
                no_improve_epochs = 0
            else:
                if epoch >= early_stop_warmup:
                    no_improve_epochs += 1
                    self.logger.info(
                        f"no_improve_epochs={no_improve_epochs}/{early_stop_patience}"
                    )
                    if no_improve_epochs >= early_stop_patience:
                        self.logger.info(
                            f"[EarlyStop] 触发早停：当前epoch={epoch}, "
                            f"best_epoch={best_val_epoch}, best_val_sharpe={best_val_sharpe:.4f}"
                        )
                        break

        self.logger.info(
            f"[Train Finished] best_val_epoch={best_val_epoch}, "
            f"best_val_sharpe={best_val_sharpe:.4f}, "
            f"best_val_model_path={best_val_model_path}"
        )

    def backtest_outer_like_hier_test(
        self,
        model_path: str,
        mdd_thresh: float = 0.10,  # segment MDD 阈值
        max_hold: int = 60,
        global_mdd_thresh: float = 0.20,  # global MDD 阈值
        save_dir: str = "./runs_outer_backtest_test",
    ):
        """
        outer-only 回测：
        - 按照「segment MDD + global MDD + 持仓天数」触发调仓
        """
        os.makedirs(save_dir, exist_ok=True)

        # 1. 构造测试环境
        env = Hier_Env(
            mode="test",
            start_date=config.test_start_date,
            end_date=config.test_end_date,
            cun_file=save_dir,
            logger=self.logger,
        )
        self.logger.info(
            f"[OuterBacktest] 测试集区间: {config.test_start_date} ~ {config.test_end_date}"
        )

        # 2. 创建 agent 并加载 outer 模型
        action_dim = env.action_dim
        agent = HierAgent(action_dim=action_dim, extractor_type="HierAgent")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"[OuterBacktest] 找不到模型文件: {model_path}")
        agent.load_model(model_path, training=False)
        agent.outer_actor.eval()
        self.logger.info(f"[OuterBacktest] 已加载模型: {model_path}")

        # 3. ratio 范围
        ratio_all: torch.Tensor = env.ratio.to(self.device)  # [N, T_total-1]
        start_idx = getattr(env, "start_pos", 0)
        end_idx = getattr(env, "end_pos", ratio_all.shape[1])
        last_ratio_idx = end_idx - 1

        num_assets = ratio_all.shape[0]
        self.logger.info(
            f"[OuterBacktest] 资产数={num_assets}, "
            f"测试 ratio 范围=[{start_idx}, {last_ratio_idx}] "
            f"(共 {last_ratio_idx - start_idx + 1} 步)"
        )

        tc = env.transaction_cost_pct
        initial_amount = torch.tensor(float(env.initial_amount), device=self.device)

        # 4. 初始化净值 & 回撤
        pv = initial_amount.clone()
        pv_peak_seg = pv.clone()  # 当前持仓周期内最高净值
        pv_peak_global = pv.clone()  # 整个测试期最高净值
        hold_len = torch.zeros(1, dtype=torch.long, device=self.device)

        daily_returns: List[float] = []
        pv_path: List[float] = [float(pv.item())]

        # 5. 初始 outer_action
        with torch.no_grad():
            outer_state, outer_ssm_hidden = env.get_outer_state(t=start_idx)
            outer_state_b = outer_state.unsqueeze(0).to(self.device)
            outer_ssm_hidden_b = outer_ssm_hidden.unsqueeze(0).to(self.device)

            w_real = agent.outer_actor(outer_state_b, outer_ssm_hidden_b).squeeze(0)
            w_real = w_real / (w_real.sum() + 1e-12)

        # 6. 主循环
        with torch.no_grad():
            pbar = tqdm(
                range(start_idx, last_ratio_idx + 1),
                desc="[OuterBacktest] test",
                ncols=100,
            )
            for day in pbar:
                r_t = ratio_all[:, day]  # [N]

                # ---------- 1) 价格漂移 ----------
                gross_factor = torch.sum(w_real * r_t)
                w_after = w_real * r_t
                w_after = w_after / (w_after.sum() + 1e-12)

                # 用 pv_temp 先计算当日后的净值，便于回撤计算
                pv_temp = pv * gross_factor.clamp_min(1e-8)

                # 更新 segment & global peak
                pv_peak_seg = torch.maximum(pv_peak_seg, pv_temp)
                pv_peak_global = torch.maximum(pv_peak_global, pv_temp)

                mdd_seg = 1.0 - pv_temp / pv_peak_seg
                mdd_global = 1.0 - pv_temp / pv_peak_global

                hold_len += 1

                # 是否调仓：segment MDD 或 max_hold 触发
                if day < last_ratio_idx:
                    # need_rebalance = (mdd_seg >= mdd_thresh) | (hold_len >= max_hold)
                    need_rebalance = (hold_len >= max_hold)
                else:
                    need_rebalance = torch.tensor(False, device=self.device)

                if bool(need_rebalance):
                    next_day = day + 1
                    outer_state_next, outer_ssm_hidden_next = env.get_outer_state(t=next_day)
                    outer_state_next_b = outer_state_next.unsqueeze(0).to(self.device)
                    outer_ssm_hidden_next_b = outer_ssm_hidden_next.unsqueeze(0).to(self.device)

                    w_new = agent.outer_actor(outer_state_next_b, outer_ssm_hidden_next_b).squeeze(0)
                    w_new = w_new / (w_new.sum() + 1e-12)

                    turnover = torch.sum(torch.abs(w_new - w_after))
                    net_factor = gross_factor - tc * turnover
                    net_factor = net_factor.clamp_min(1e-6)

                    w_real = w_new
                    hold_len.zero_()
                    reset_seg_peak = True
                else:
                    net_factor = gross_factor.clamp_min(1e-6)
                    w_real = w_after
                    reset_seg_peak = False

                # ---------- 2) 更新净值 & 记录 ----------
                ret_t = net_factor - 1.0
                daily_returns.append(float(ret_t.item()))

                pv = pv * net_factor

                # segment peak 在调仓后重置，global peak 始终全局
                if reset_seg_peak:
                    pv_peak_seg = pv.clone()
                else:
                    pv_peak_seg = torch.maximum(pv_peak_seg, pv)

                pv_peak_global = torch.maximum(pv_peak_global, pv)

                pv_path.append(float(pv.item()))

                pbar.set_postfix(
                    pv=f"{float(pv.item()):.2f}",
                    mdd_seg=f"{float(mdd_seg.item()):.2%}",
                    mdd_global=f"{float(mdd_global.item()):.2%}",
                    hold=int(hold_len.item()),
                )

        # 7. 指标
        returns_tensor = torch.tensor(daily_returns, dtype=torch.float32, device=self.device)
        sharpe = self.compute_sharpe(returns_tensor)
        final_value = float(pv.item())
        total_return = final_value / float(initial_amount.item()) - 1.0

        self.logger.info(
            f"[OuterBacktest] 结束 | "
            f"最终净值={final_value:.2f} | "
            f"总收益={total_return:.2%} | Sharpe={sharpe:.4f}"
        )

        # 8. 保存净值曲线
        out_csv = os.path.join(save_dir, "outer_backtest_test_pv.csv")
        df = pd.DataFrame(
            {
                "step": np.arange(len(pv_path)),
                "portfolio_value": pv_path,
            }
        )
        df.to_csv(out_csv, index=False)
        self.logger.info(f"[OuterBacktest] 组合净值曲线已保存到: {out_csv}")

        return {
            "final_value": final_value,
            "total_return": total_return,
            "sharpe": sharpe,
            "pv_path": pv_path,
        }


def Outer_rl(cun_path,logger):
    """
    完整流程：
    1）在 train 集上训练 outer_actor；
    2）每个 epoch 在 val 集上评估，保存 val Sharpe 最优模型 outer_only_best_val.pth；
    3）用最优模型在 test 集上回测。
    """
    rl_trading = OuterTraining(cun_path, logger)

    save_dir = os.path.join(cun_path, "runs_outer_only")

    # ① 训练 + 验证集选模
    rl_trading.train_outer_only(
        num_epochs=15,
        batch_size=48,  # None -> 用 config.outer_batch_size
        mdd_thresh=0.05,
        max_hold=60,
        save_every=1,
        save_dir=save_dir,
    )

    # ② 使用验证集最优模型，在测试集上回测
    best_model_path = os.path.join(save_dir, "outer_only_best_val.pth")
    rl_trading.backtest_outer_like_hier_test(
        model_path=best_model_path,
        mdd_thresh=0.05,
        max_hold=60,
        save_dir=save_dir,
    )
