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

class HierTrading:
    def __init__(self, cun_path, logger):
        self.cun_path = cun_path
        self.logger = logger
        self.args = self.parse_args()
        self._setup_defaults()
        self.dir_path = self._create_dir_path()
        self._create_directory()
        self.T = config.outer_horizon
        # 初始化环境和智能体变量
        self.env = None
        self.agent = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def parse_args(self):
        """解析命令行参数"""
        parser = argparse.ArgumentParser(description='强化学习交易系统参数配置')

        # 基本配置
        parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'continue'],
                            help='运行模式: train(训练), test(测试), continue(继续训练)')
        parser.add_argument('--outer_batch-size', type=int, default=200,
                            help='outer批次大小')
        parser.add_argument('--inner_batch-size', type=int, default=200,
                            help='inner批次大小')
        parser.add_argument('--episodes', type=int, default=100,
                            help='训练/测试轮次')
        parser.add_argument('--model-path', type=str, default=None,
                            help='测试模式下加载的模型路径')
        parser.add_argument('--continue-from', type=str, default=None,
                            help='继续训练的checkpoint路径')

        # 模型配置
        parser.add_argument('--agent-type', type=str, default='sac_double_hc_kd2',
                            choices=['sac_double_hc_kd', 'sac_double_hc_kd2'],
                            help='智能体类型')
        parser.add_argument('--feature-extractor', type=str, default='fe_end',
                            help='特征提取器类型')
        parser.add_argument('--state', type=str, default='one',
                            help='状态类型')
        parser.add_argument('--Envtype', type=str, default='KD',
                            help='环境模式')
        parser.add_argument('--feature-dim', type=int, default=128,
                            help='特征维度')
        parser.add_argument('--hidden-dim', type=int, default=128,
                            help='隐藏层维度')

        # 结果保存配置
        parser.add_argument('--lastfix', type=str, default='更换资产2-AKD2',
                            help='结果目录后缀')

        return parser.parse_args()


    def _setup_defaults(self):
        """设置默认参数"""
        self.args.mode = 'test'
        self.args.outer_batch_size = config.outer_batch_size
        self.args.inner_batch_size = config.inner_batch_size
        self.args.agent_type = 'HierAgent'
        self.args.train_episodes = config.train_episodes
        self.args.test_episodes = config.test_episodes
        self.args.feature_extractor = 'HierAgent'
        self.args.Envtype = 'Hier'
        self.args.lastfix = 'outer_inner_PG'
        self.logger.info("\n=== 参数配置 ===")
        for arg in vars(self.args):
            self.logger.info(f"{arg}: {getattr(self.args, arg)}")
        self.logger.info("======================\n")

    def _create_dir_path(self):
        """创建目录路径"""
        return os.path.join(
            self.cun_path,
            f'{self.args.agent_type}-{self.args.feature_extractor}-{self.args.state}-{self.args.Envtype}-{self.args.lastfix}'
        )

    def _create_directory(self):
        """创建保存结果的目录"""
        try:
            os.makedirs(self.dir_path, exist_ok=True)
            self.logger.info(f"成功创建目录: {self.dir_path}")
        except OSError as e:
            self.logger.info(f"创建目录失败: {e}")

    def create_agent(self,action_dim: int, agent_type:str, feature_extractor:str):
        """创建智能体"""
        agents = {
            'HierAgent': HierAgent,
        }
        return agents[agent_type](
            action_dim=action_dim,
            extractor_type=feature_extractor
        )

    def create_env(self, mode, start_date, end_date):
        """创建环境"""
        env_dict = {
            'Hier': Hier_Env
        }
        return env_dict[self.args.Envtype](
            mode=mode,
            start_date=start_date,
            end_date=end_date,
            cun_file=self.dir_path,
            logger=self.logger,
            window_size = self.T
        )

    def run_test(self):
        """测试模式运行（关键修改：Tensor 转标量存储，避免 numpy 兼容问题）"""
        portfolio_values = []  # 存储每轮最终组合价值（标量）
        returns = []          # 存储每轮收益率（标量）
        # sharpes = []          # 存储每轮夏普比率（标量）
        raw_folder = config.dataset['data_path']
        self.logger.info(f"开始测试，共{self.args.test_episodes}轮（GPU 模式）")

        for ep in range(self.args.test_episodes):
            # 1. 环境重置：返回 GPU Tensor（outer_state, inner_state, prev_weight）
            outer_state, inner_state, prev_weight, sign, stocks_score = self.env.test_reset()
            done = False
            episode_values = [self.env.initial_amount]  # 初始值是标量
            outer_action = None
            step = 0

            with torch.no_grad():  # 测试阶段禁用梯度计算（GPU 加速）
                while not done:
                    # 说明从t=0开始运行
                    if outer_action is None:
                        # --- 外层决策（无梯度）---
                        with torch.no_grad():
                            if sign == 1:
                                outer_action, _ = self.agent.select_bull_outer_action(outer_state, stocks_score, deterministic=True)
                            else:
                                outer_action, _ = self.agent.select_bear_outer_action(outer_state, stocks_score, deterministic=True)
                                # --- Inner action selection (with exploration) ---
                            action = self.agent.select_bull_inner_action(
                                inner_state, outer_action, prev_weight, deterministic=True
                            )
                            next_outer_state, next_inner_state, next_prev_weight,next_outer_action, next_sign, next_inner_sign, next_stocks_score, done, info = self.env.test_step(
                                action, outer_action)
                        realtime_outer_action = next_outer_action
                        step += 1
                    else:
                        # --- 内层决策与环境交互 ---
                        if next_inner_sign == 1:
                            action = self.agent.select_bull_inner_action(inner_state, realtime_outer_action, prev_weight,
                                                                         deterministic=True)
                            next_outer_state, next_inner_state, next_prev_weight, next_outer_action,next_sign, next_inner_sign, next_stocks_score, done, info = self.env.test_step(
                                action, realtime_outer_action)
                        else:
                            action = self.agent.select_bear_inner_action(inner_state, realtime_outer_action, prev_weight,
                                                                         deterministic=True)
                            next_outer_state, next_inner_state, next_prev_weight, next_outer_action, next_sign, next_inner_sign, next_stocks_score, done, info = self.env.test_step(
                                action, realtime_outer_action)
                        realtime_outer_action = next_outer_action
                        step += 1
                    inner_state, prev_weight = next_inner_state, next_prev_weight

                    # 超过最大投资时间步，或者出现了牛熊反转
                    if step == self.T or (sign * next_sign == -1):
                        # Prepare for next outer step
                        outer_state = next_outer_state
                        sign = next_sign
                        stocks_score = next_stocks_score
                        step = 0
                        if sign == 1:
                            realtime_outer_action, _ = self.agent.select_bull_outer_action(outer_state,stocks_score, deterministic=True)
                        else:
                            realtime_outer_action, _ = self.agent.select_bear_outer_action(outer_state,stocks_score, deterministic=True)
                        outer_action = realtime_outer_action
                    # 4. 记录每轮结果（均为标量）
                    episode_values.append(info['portfolio_value'])
            portfolio_values.append(episode_values[-1])
            returns.append((episode_values[-1] / self.env.initial_amount) - 1)  # 收益率计算（标量）
            self.logger.info(
                f"Test Episode {ep + 1}/{self.args.test_episodes} | "
                f"Final Value: {episode_values[-1]:.2f} | "
                f"Return: {returns[-1]:.2%}"
            )

        # 6. 绘图（依赖 numpy 标量列表，无修改）
        with open(config.dataset['stocks_path']) as f:
            stocks = [s.strip() for s in f]
        prices_df, adj_df = load_prices(raw_folder, stocks)

        for epi in range(1, self.args.test_episodes + 1):
            w_file = f"{self.dir_path}/actions/actions_epi{epi}.csv"
            weights_df = load_weights(w_file)
            contrib_df = compute_asset_contributions(
                weights_df, prices_df * adj_df,
                transaction_cost_pct=0.001,
                initial_value=1000
            )
            plot_price_and_contrib(
                weights_df, prices_df, contrib_df,
                save_path=f"{self.dir_path}/combined_ep{epi}.png"
            )

    def run_train(self):
        """训练模式运行 (Outer: SAC, Inner: SAC)"""
        value_history = []
        steps_history = []
        bull_outer_sharpe_history = []
        bear_outer_sharpe_history = []
        bull_inner_improve_history = []
        bear_inner_improve_history = []
        # sharpe_history = []
        self.logger.info(f"开始训练，共{self.args.train_episodes}轮 (Outer: SAC, Inner: SAC)")

        for ep in range(self.args.train_episodes):
            batch_len = self.env._shuffle()
            batch_pbar = tqdm(range(batch_len), desc=f"Epi{ep + 1}/{self.args.train_episodes}", leave=True)
            up = 0 # 记录完成episode次数
            # 下面是每个episode开始
            for i in batch_pbar:
                sign = None
                continue_step = 0
                step = 0 # 记录outer_action持续的步数
                # outer_prices指的是投资当天到未来一段时间的调整开盘价
                outer_prices, outer_state, inner_state, prev_weight, sign, stocks_score = self.env.reset()
                # outer_action应该建议窗口开始选哪几个投资，保持什么样的权重
                done = False
                outer_action = None
                up += 1

                while not done:
                    if outer_action is None:
                        # --- 外层决策（无梯度）---
                        with torch.no_grad():
                            if sign == 1:
                                outer_action, _ = self.agent.select_bull_outer_action(outer_state, stocks_score,
                                                                                      deterministic=False)
                            else:
                                outer_action, _ = self.agent.select_bear_outer_action(outer_state, stocks_score,
                                                                                      deterministic=False)
                            # 由于筛选机制，因此外层初始一定都是处于上涨阶段的股票
                            action = self.agent.select_bull_inner_action(inner_state, outer_action, prev_weight,
                                                                         deterministic=False)
                            next_outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, future_ratio, next_sign, next_inner_sign, next_stocks_score, done, info = self.env.step(
                                action, outer_action)
                            self.agent.store_bull_inner_transition(inner_state, outer_action, prev_weight, future_ratio)

                        realtime_outer_action = next_outer_action
                        step += 1

                    else:
                        # --- 内层决策与环境交互 ---
                        if next_inner_sign == 1:
                            action = self.agent.select_bull_inner_action(inner_state, realtime_outer_action,
                                                                         prev_weight, deterministic=False)
                            next_outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, future_ratio, next_sign, next_inner_sign, next_stocks_score, done, info = self.env.step(
                                action, realtime_outer_action)
                            self.agent.store_bull_inner_transition(inner_state, realtime_outer_action, prev_weight, future_ratio)
                        else:
                            action = self.agent.select_bear_inner_action(inner_state, realtime_outer_action,
                                                                         prev_weight, deterministic=False)
                            next_outer_prices, next_outer_state, next_inner_state, next_prev_weight, next_outer_action, future_ratio, next_sign, next_inner_sign, next_stocks_score, done, info = self.env.step(
                                action, realtime_outer_action)
                            self.agent.store_bear_inner_transition(inner_state, realtime_outer_action, prev_weight, future_ratio)

                        realtime_outer_action = next_outer_action
                        step += 1

                    inner_state, prev_weight = next_inner_state, next_prev_weight

                    if step == self.T or (sign * next_sign == -1 and step>24):
                        if sign == 1:
                            self.agent.store_bull_outer_transition(outer_state, outer_action, outer_prices, step,
                                                                   stocks_score, next_outer_state, done)
                        else:
                            self.agent.store_bear_outer_transition(outer_state, outer_action, outer_prices, step,
                                                                   stocks_score, next_outer_state, done)
                        outer_state = next_outer_state
                        stocks_score = next_stocks_score
                        sign = next_sign
                        step = 0
                        # --- 外层决策（无梯度）---
                        with torch.no_grad():
                            if sign == 1:
                                realtime_outer_action, _ = self.agent.select_bull_outer_action(outer_state,
                                                                                               stocks_score,
                                                                                               deterministic=False)
                            else:
                                realtime_outer_action, _ = self.agent.select_bear_outer_action(outer_state,
                                                                                               stocks_score,
                                                                                               deterministic=False)
                        outer_action = realtime_outer_action
                    continue_step += 1


                # --- Agent updates at the end of the episode --
                if up % 96 == 0:
                    #
                    mean_bull_sharp = self.agent.bull_outer_update()
                    mean_bear_sharp = self.agent.bear_outer_update()
                    up = 0
                    bull_outer_sharpe_history.append(mean_bull_sharp)
                    bear_outer_sharpe_history.append(mean_bear_sharp)
                mean_bull_more = self.agent.bull_inner_update()
                bear_bear_more = self.agent.bear_inner_update()
                bull_inner_improve_history.append(mean_bull_more)
                bear_inner_improve_history.append(bear_bear_more)
                # --- Logging and history ---
                value_history.append(info['portfolio_value'].item())
                steps_history.append(continue_step)
                final_portfolio_value = info['portfolio_value'].item()

                batch_pbar.set_postfix({
                    'Ba': f"{i + 1}/{batch_len}",
                    'Val': f"{final_portfolio_value:.4f}",
                    'St': step
                })

            avg_value = np.mean(value_history[-batch_len:])
            avg_steps = np.mean(steps_history[-batch_len:])
            self.logger.info(
                f"Episode {ep + 1:4d} | "
                f"Avg Value: {avg_value:8.2f} | "
                f"Avg Steps: {avg_steps:.1f}"
            )

            model_path = os.path.join(self.dir_path, f'portfolio_model-{ep}.pth')
            self.agent.save_model(model_path)
            self.logger.info(f"模型已保存到: {model_path}")

        # 平滑函数
        def smooth_series(series, k):
            series = np.asarray(series, dtype=float)
            if series.size == 0:
                return None, None
            k = max(1, min(k, series.size))
            kernel = np.ones(k, dtype=float) / float(k)
            y = np.convolve(series, kernel, mode='valid')
            x = np.arange(len(y)) + (k - 1)
            return x, y

        # ========= 图 1：组合价值曲线（平滑） =========
        value_fig_path = os.path.join(self.dir_path, "training_value_curve.png")

        if len(value_history) > 0:
            # 用 config.days 做平滑窗口，太大会自动截断
            window_size = max(1, min(config.days, len(value_history)))
            v_x, v_y = smooth_series(value_history, k=window_size)

            plt.figure(figsize=(10, 5))
            if v_y is not None:
                plt.plot(v_x, v_y, label='Smoothed Portfolio Value')
            else:
                # 数据太少就画原始
                plt.plot(value_history, label='Portfolio Value')
            plt.title("Portfolio Value History")
            plt.xlabel("Step")
            plt.ylabel("Portfolio Value")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(value_fig_path, dpi=200)
            plt.close()
            self.logger.info(f"组合价值曲线保存到: {value_fig_path}")
        else:
            self.logger.warning("value_history 为空，未生成组合价值曲线图。")

        # ========= 图 2：2x2 子图：outer/inner 牛熊 =========
        metric_fig_path = os.path.join(self.dir_path, "training_outer_inner_metrics.png")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.subplots_adjust(hspace=0.3, wspace=0.25)

        # 左上：outer 牛市 Sharpe
        x_bull_s, y_bull_s = smooth_series(bull_outer_sharpe_history, k=50)
        ax = axes[0, 0]
        if y_bull_s is not None:
            ax.plot(x_bull_s, y_bull_s, label='Bull Outer Sharpe (smoothed)')
        elif len(bull_outer_sharpe_history) > 0:
            ax.plot(bull_outer_sharpe_history, label='Bull Outer Sharpe')
        ax.set_title("Outer Bull Market Sharpe")
        ax.set_xlabel("Update Step")
        ax.set_ylabel("Sharpe")
        ax.grid(True)
        ax.legend()

        # 右上：outer 熊市 Sharpe
        x_bear_s, y_bear_s = smooth_series(bear_outer_sharpe_history, k=50)
        ax = axes[0, 1]
        if y_bear_s is not None:
            ax.plot(x_bear_s, y_bear_s, label='Bear Outer Sharpe (smoothed)')
        elif len(bear_outer_sharpe_history) > 0:
            ax.plot(bear_outer_sharpe_history, label='Bear Outer Sharpe')
        ax.set_title("Outer Bear Market Sharpe")
        ax.set_xlabel("Update Step")
        ax.set_ylabel("Sharpe")
        ax.grid(True)
        ax.legend()

        # 左下：inner 牛市 ΔlogR
        x_bull_i, y_bull_i = smooth_series(bull_inner_improve_history, k=50)
        ax = axes[1, 0]
        if y_bull_i is not None:
            ax.plot(x_bull_i, y_bull_i, label='Bull Inner ΔlogR (smoothed)')
        elif len(bull_inner_improve_history) > 0:
            ax.plot(bull_inner_improve_history, label='Bull Inner ΔlogR')
        ax.set_title("Inner Bull Market Relative Improvement")
        ax.set_xlabel("Update Step")
        ax.set_ylabel("Δ log R")
        ax.grid(True)
        ax.legend()

        # 右下：inner 熊市 ΔlogR
        x_bear_i, y_bear_i = smooth_series(bear_inner_improve_history, k=50)
        ax = axes[1, 1]
        if y_bear_i is not None:
            ax.plot(x_bear_i, y_bear_i, label='Bear Inner ΔlogR (smoothed)')
        elif len(bear_inner_improve_history) > 0:
            ax.plot(bear_inner_improve_history, label='Bear Inner ΔlogR')
        ax.set_title("Inner Bear Market Relative Improvement")
        ax.set_xlabel("Update Step")
        ax.set_ylabel("Δ log R")
        ax.grid(True)
        ax.legend()

        plt.tight_layout()
        plt.savefig(metric_fig_path, dpi=200)
        plt.close(fig)

        self.logger.info(f"outer/inner 牛熊指标图保存到: {metric_fig_path}")


    def run(self):
        """执行完整的训练和测试流程"""
        self.logger.info('开始执行流程')

        action_path = os.path.join(self.dir_path, 'actions')
        # if not os.path.exists(action_path):
        #     os.makedirs(action_path)
        # self.args.mode = 'train'
        # self.env = self.create_env(
        #     'train',
        #     config.train_start_date,
        #     config.train_end_date,
        # )
        # action_dim = self.env.action_dim
        #
        # self.agent = self.create_agent(action_dim, self.args.agent_type, self.args.feature_extractor)
        # self.run_train()


        self.args.mode = 'test'
        self.env = self.create_env(
            'test',
            config.test_start_date,
            config.test_end_date
        )
        action_dim = self.env.action_dim
        self.agent = self.create_agent(action_dim, self.args.agent_type, self.args.feature_extractor)

        model_path = os.path.join(self.dir_path, 'portfolio_model-0.pth')
        if os.path.exists(model_path):
            self.agent.load_model(model_path, training=False)
            self.logger.info(f"成功加载模型：{model_path}")
            self.run_test()
        else:
            self.logger.error(f"测试模型未找到: {model_path}")


# 原函数接口保持不变
def Hier_RL(cun_path, logger):
    rl_trading = HierTrading(cun_path, logger)
    rl_trading.run()
