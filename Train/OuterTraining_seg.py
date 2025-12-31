from utils.Log import create_logger
from env import *
import utils.config as config
from utils.draw_process import (load_prices, load_weights, compute_asset_contributions, plot_price_and_contrib)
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
        sharpe = mean / std * torch.sqrt(torch.tensor(252.0, device=returns.device))
        return sharpe

    def simulate_one_episode(
            self,
            env: Hier_Env,
            agent: HierAgent,
            start_day: int,
            horizon: int,
            mdd_thresh: float = 0.10,
            max_hold: int = 60,
    ) -> torch.Tensor:
        device = env.device
        ratio_all: torch.Tensor = env.ratio
        tc = env.transaction_cost_pct

        assert start_day + horizon <= ratio_all.shape[1], \
            "起点 + horizon 超出 ratio 序列长度"

        pv = torch.ones(1, device=device)
        pv_peak = pv.clone()
        hold_len = torch.zeros(1, dtype=torch.long, device=device)

        # ====== 分段 Sharpe 的在线统计（RL 策略） ======
        seg_sum_r = torch.zeros(1, device=device)
        seg_sum_r2 = torch.zeros(1, device=device)
        seg_n = 0
        rl_seg_sharpes = []      # 存每一段的 Sharpe（带梯度）

        # ====== 分段 Sharpe 的在线统计（等权 BH 基准） ======
        num_assets = ratio_all.shape[0]
        w_bh = torch.ones(num_assets, device=device) / num_assets

        bh_seg_sum_r = torch.zeros(1, device=device)
        bh_seg_sum_r2 = torch.zeros(1, device=device)
        bh_seg_n = 0
        bh_seg_sharpes = []      # 存每一段的 BH Sharpe（常数图）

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
                # 这里「持有时间不变」：仍然只按 max_hold 触发调仓
                # need_rebalance = (mdd > mdd_thresh) | (hold_len >= max_hold)
                need_rebalance = (hold_len >= max_hold)
            else:
                need_rebalance = torch.tensor(False, device=device)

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

            # ---------- 2) RL 每日收益，累积到当前持仓段 ----------
            ret_t = net_factor - 1.0  # scalar, 带梯度
            seg_sum_r = seg_sum_r + ret_t
            seg_sum_r2 = seg_sum_r2 + ret_t * ret_t
            seg_n += 1

            pv = pv * net_factor
            pv_peak = torch.maximum(pv_peak, pv)

            # ---------- 3) 等权 BH：只买入一次，被动持有 ----------
            gross_factor_bh = torch.sum(w_bh * r_t)  # 标量（不含梯度）
            w_bh_after = w_bh * r_t
            w_bh_after = w_bh_after / (w_bh_after.sum() + 1e-12)
            w_bh = w_bh_after

            ret_bh_t = gross_factor_bh - 1.0
            bh_seg_sum_r = bh_seg_sum_r + ret_bh_t
            bh_seg_sum_r2 = bh_seg_sum_r2 + ret_bh_t * ret_bh_t
            bh_seg_n += 1

            # ---------- 4) 判断这一段是否结束 ----------
            # ① 达到 max_hold 触发调仓；② 或者 horizon 最后一天
            segment_end = bool(need_rebalance) or (step == horizon - 1)

            if segment_end:
                # RL 段 Sharpe（需要保持梯度）
                if seg_n > 1:
                    mean_seg = seg_sum_r / seg_n
                    var_seg = (seg_sum_r2 / seg_n) - mean_seg * mean_seg
                    std_seg = torch.sqrt(var_seg.clamp_min(1e-8))
                    sharpe_seg = mean_seg / std_seg * torch.sqrt(torch.tensor(252.0, device=device))
                    rl_seg_sharpes.append(sharpe_seg)

                # BH 段 Sharpe（基准，不需要梯度也没关系）
                if bh_seg_n > 1:
                    bh_mean_seg = bh_seg_sum_r / bh_seg_n
                    bh_var_seg = (bh_seg_sum_r2 / bh_seg_n) - bh_mean_seg * bh_mean_seg
                    bh_std_seg = torch.sqrt(bh_var_seg.clamp_min(1e-8))
                    sharpe_bh_seg = bh_mean_seg / bh_std_seg * torch.sqrt(torch.tensor(252.0, device=device))
                    bh_seg_sharpes.append(sharpe_bh_seg)

                # 重置当前段统计
                seg_sum_r.zero_()
                seg_sum_r2.zero_()
                seg_n = 0

                bh_seg_sum_r.zero_()
                bh_seg_sum_r2.zero_()
                bh_seg_n = 0

        # ===== 5) 结束：做「每段 Sharpe」的平均 =====
        if len(rl_seg_sharpes) == 0:
            # 理论上不会出现；保险起见
            return torch.tensor(0.0, device=device)

        sharpe_rl = torch.stack(rl_seg_sharpes, dim=0).mean()

        if len(bh_seg_sharpes) == 0:
            sharpe_bh = torch.tensor(0.0, device=device)
        else:
            sharpe_bh = torch.stack(bh_seg_sharpes, dim=0).mean()

        # sharpe_excess = sharpe_rl - sharpe_bh
        #
        # return sharpe_excess.squeeze()
        return sharpe_rl.squeeze()

    def _eval_outer_on_env(
            self,
            env: Hier_Env,
            agent: HierAgent,
            mdd_thresh: float,
            max_hold: int,
    ):
        """
        通用评估函数：给定 env（可以是 val 或 test），
        返回 { 'final_value', 'total_return', 'sharpe', 'pv_path' }
        不写任何 csv，只做纯评估。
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

        daily_returns = []
        pv_path = [float(pv.item())]

        with torch.no_grad():
            outer_state, outer_ssm_hidden = env.get_outer_state(t=start_idx)
            outer_state_b = outer_state.unsqueeze(0).to(self.device)
            outer_ssm_hidden_b = outer_ssm_hidden.unsqueeze(0).to(self.device)

            w_real = agent.outer_actor(outer_state_b, outer_ssm_hidden_b).squeeze(0)
            w_real = w_real / (w_real.sum() + 1e-12)

        with torch.no_grad():
            for day in range(start_idx, last_ratio_idx + 1):
                r_t = ratio_all[:, day]

                gross_factor = torch.sum(w_real * r_t)
                w_after = w_real * r_t
                w_after = w_after / (w_after.sum() + 1e-12)

                pv_temp = pv * gross_factor.clamp_min(1e-8)

                pv_peak_seg = torch.maximum(pv_peak_seg, pv_temp)
                pv_peak_global = torch.maximum(pv_peak_global, pv_temp)

                mdd_seg = 1.0 - pv_temp / pv_peak_seg

                hold_len += 1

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
    ):
        os.makedirs(save_dir, exist_ok=True)

        # ---------- 创建环境 ----------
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

        # ① 新增：验证环境（和 test 的写法一样，只是日期改成 valid）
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
        agent = HierAgent(action_dim=action_dim, extractor_type='HierAgent')

        outer_optim = agent.outer_actor_optim

        if batch_size is None:
            batch_size = config.outer_batch_size

        horizon = config.min_trade_days
        self.logger.info(f"outer_horizon = {horizon}, batch_size = {batch_size}")

        # ② 新增：记录验证集最优 Sharpe
        best_val_sharpe = -1e9
        best_val_epoch = -1
        best_val_model_path = None

        # 直接使用环境已经生成好的所有起点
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

                batch_sharpes_scalar = []  # 用来记日志的纯 float
                batch_sharpes_tensor = []  # 用来做梯度的 tensor（不能 detach）

                # 这一轮实际能塞多少样本（最后一包可能小于 batch_size）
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
                    # 注意：用于梯度的 tensor 不要 detach
                    batch_sharpes_tensor.append(sharpe_i)

                    # 记录日志用的标量可以 .item()
                    batch_sharpes_scalar.append(sharpe_i.detach().item())

                # 这一包里一个样本都没有就结束
                if not batch_sharpes_tensor:
                    break

                # 当前 batch 的真实大小（最后一包可能 < batch_size）
                cur_bs = len(batch_sharpes_tensor)

                # ---- 关键改动：先 stack 再求平均，再一次性反传 ----
                sharpe_tensor = torch.stack(batch_sharpes_tensor, dim=0)  # [cur_bs]
                loss = - sharpe_tensor.mean()  # 最大化平均 Sharpe → 最小化其相反数
                loss.backward()

                # 日志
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
            self.logger.info(f"[Epoch {epoch}/{num_epochs}] train_mean_sharpe = {mean_epoch_sharpe:.4f}")

            if epoch % save_every == 0 or epoch == num_epochs:
                ckpt_path = os.path.join(save_dir, f"outer_only_epoch{epoch}.pth")
                agent.save_model(ckpt_path)
                self.logger.info(f"已保存模型: {ckpt_path}")

            # ③ 新增：在验证集上评估 Sharpe，用来选最优 epoch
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

            if val_sharpe > best_val_sharpe:
                best_val_sharpe = val_sharpe
                best_val_epoch = epoch
                best_val_model_path = os.path.join(save_dir, "outer_only_best_val.pth")
                agent.save_model(best_val_model_path)
                self.logger.info(
                    f"[Val] 更新最佳模型: epoch={epoch}, "
                    f"val_sharpe={best_val_sharpe:.4f}, "
                    f"已保存到 {best_val_model_path}"
                )

    def backtest_outer_like_hier_test(
            self,
            model_path: str,
            mdd_thresh: float = 0.10,           # segment MDD 阈值
            max_hold: int = 60,
            global_mdd_thresh: float = 0.20,    # global MDD 阈值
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
        pv_peak_seg = pv.clone()          # 当前持仓周期内最高净值
        pv_peak_global = pv.clone()       # 整个测试期最高净值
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
            pbar = tqdm(range(start_idx, last_ratio_idx + 1),
                        desc="[OuterBacktest] test", ncols=100)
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

                # 是否调仓
                if day < last_ratio_idx:
                    # need_rebalance =  (mdd_seg >= mdd_thresh)|(hold_len >= max_hold)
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
                    hold=int(hold_len.item())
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
        df = pd.DataFrame({
            "step": np.arange(len(pv_path)),
            "portfolio_value": pv_path,
        })
        df.to_csv(out_csv, index=False)
        self.logger.info(f"[OuterBacktest] 组合净值曲线已保存到: {out_csv}")

        return {
            "final_value": final_value,
            "total_return": total_return,
            "sharpe": sharpe,
            "pv_path": pv_path,
        }



def Outer_rl_seg(cun_path,logger):
    rl_trading = OuterTraining(cun_path, logger)
    # rl_trading.train_outer_only(
    #     num_epochs=15,
    #     batch_size=48,  # None -> 用 config.outer_batch_size
    #     mdd_thresh=0.05,
    #     max_hold=60,
    #     save_every=1,
    #     save_dir=os.path.join(cun_path,"runs_outer_seg"),
    # )
    rl_trading.backtest_outer_like_hier_test(
        model_path=os.path.join(cun_path,"runs_outer_seg", "outer_only_best_val.pth"),
        mdd_thresh=0.05,
        max_hold=60,
        save_dir=os.path.join(cun_path,"runs_outer_seg")
    )