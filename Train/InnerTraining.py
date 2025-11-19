from env import *
import utils.config as config
from utils.draw_process import (
    load_prices,
    load_weights,
    compute_asset_contributions,
    plot_price_and_contrib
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


class InnerTraining:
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
        parser = argparse.ArgumentParser(description='强化学习交易系统参数配置 - 仅训练内层模型')

        # 基本配置
        parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                            help='运行模式: train(训练), test(测试)')
        parser.add_argument('--outer_batch-size', type=int, default=200,
                            help='outer批次大小')
        parser.add_argument('--inner_batch-size', type=int, default=200,
                            help='inner批次大小')
        parser.add_argument('--episodes', type=int, default=100,
                            help='训练/测试轮次')

        # 模型配置
        parser.add_argument('--agent-type', type=str, default='HierAgent',
                            help='智能体类型')
        parser.add_argument('--feature-extractor', type=str, default='HierAgent',
                            help='特征提取器类型')
        parser.add_argument('--state', type=str, default='one',
                            help='状态类型')
        parser.add_argument('--Envtype', type=str, default='Hier',
                            help='环境模式')
        parser.add_argument('--feature-dim', type=int, default=128,
                            help='特征维度')
        parser.add_argument('--hidden-dim', type=int, default=128,
                            help='隐藏层维度')

        # 结果保存配置
        parser.add_argument('--lastfix', type=str, default='InnerOnly-sharpe框-纠错',
                            help='结果目录后缀')

        return parser.parse_args()

    def _setup_defaults(self):
        """设置默认参数"""
        self.args.outer_batch_size = config.outer_batch_size
        self.args.inner_batch_size = config.inner_batch_size
        self.args.agent_type = 'HierAgent'
        self.args.train_episodes = config.train_episodes
        self.args.inner_train_episodes = config.inner_train_episodes
        self.args.test_episodes = config.test_episodes
        self.args.feature_extractor = 'HierAgent'
        self.args.Envtype = 'Hier'
        self.args.lastfix = '国内股市-sharpe框-纠错'
        self.logger.info("\n=== 参数配置 (InnerTraining) ===")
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

    def create_agent(self, action_dim: int, agent_type: str, feature_extractor: str):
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
            window_size=self.T
        )


    # ===================== Inner 训练：outer/inner 都不按 sign 分支 =====================
    def run_train(self, outer_model_path):
        """
        训练模式运行:
        - Outer: 预训练 + 冻结，只负责给 outer_action（统一接口，不按 sign 分支）
        - Inner: 单一 inner actor，不分 bull / bear
        """
        reward_history = []
        value_history = []
        steps_history = []
        self.logger.info(
            f"开始训练内层模型，共{self.args.inner_train_episodes}轮 "
            f"(Outer: Frozen, Inner: Single Actor, Outer 也不按 sign 选择)"
        )

        # --- 加载并冻结外层模型 ---
        if outer_model_path and os.path.exists(outer_model_path):
            self.agent.load_outer_models(outer_model_path)
        else:
            self.logger.error(f"错误：未提供或未找到预训练的外层模型路径: {outer_model_path}")
            return

        for ep in range(self.args.inner_train_episodes):
            batch_len = self.env._shuffle()
            batch_pbar = tqdm(
                range(batch_len),
                desc=f"Epi{ep + 1}/{self.args.inner_train_episodes}",
                leave=False
            )

            for i in batch_pbar:
                continue_step = 0
                step = 0
                (outer_prices,
                 outer_state,
                 inner_state,
                 outer_ssm_hidden,
                 inner_ssm_hidden,
                 prev_weight) = self.env.reset()
                total_reward = 0.0
                done = False
                outer_action = None

                while not done:
                    # ---------- 第一次 outer 决策 ----------
                    if outer_action is None:
                        # 外层决策（无梯度，不再按 sign 分支）
                        with torch.no_grad():
                            outer_action = self.agent.select_outer_action(
                                outer_state, outer_ssm_hidden
                            )

                        # 单一 inner actor
                        action = self.agent.select_inner_action(
                            inner_state, inner_ssm_hidden, outer_action, prev_weight
                        )

                        (next_outer_prices,
                         next_outer_state,
                         next_inner_state,
                         next_outer_ssm_hidden,
                         next_inner_ssm_hidden,
                         next_prev_weight,
                         next_outer_action,
                         future_ratio,
                         reward,
                         done,
                         info) = self.env.step(action, outer_action)

                        # 单一 inner buffer
                        self.agent.store_inner_transition(
                            inner_state, inner_ssm_hidden, outer_action, prev_weight,
                            future_ratio
                        )

                        total_reward += reward.item()

                        step += 1

                    else:
                        # 单一 inner actor
                        action = self.agent.select_inner_action(
                            inner_state, inner_ssm_hidden, realtime_outer_action, prev_weight
                        )

                        (next_outer_prices,
                         next_outer_state,
                         next_inner_state,
                         next_outer_ssm_hidden,
                         next_inner_ssm_hidden,
                         next_prev_weight,
                         next_outer_action,
                         future_ratio,
                         reward,
                         done,
                         info) = self.env.step(action, realtime_outer_action)

                        self.agent.store_inner_transition(
                            inner_state,inner_ssm_hidden, realtime_outer_action, prev_weight,  future_ratio
                        )

                        total_reward += reward.item()

                        step += 1

                    # total_reward += reward.item()
                    inner_state, prev_weight, realtime_outer_action  = next_inner_state, next_prev_weight, next_outer_action
                    outer_ssm_hidden, inner_ssm_hidden = next_outer_ssm_hidden, next_inner_ssm_hidden
                    # ---------- outer horizon 或 牛熊反转：只重置 outer_action，不更新 outer ----------
                    if step == self.T:
                        outer_state = next_outer_state
                        step = 0
                        # 外层决策（无梯度，不按 sign）
                        with torch.no_grad():
                            realtime_outer_action = self.agent.select_outer_action(
                                outer_state, outer_ssm_hidden
                            )
                        outer_action = realtime_outer_action

                    continue_step += 1

                # --- 只更新单一 inner 模型 ---
                self.agent.inner_update()

                # --- Logging and history ---
                reward_history.append(total_reward)
                value_history.append(info['portfolio_value'].item())
                steps_history.append(continue_step)
                final_portfolio_value = info['portfolio_value'].item()

                batch_pbar.set_postfix({
                    'Ba': f"{i + 1}/{batch_len}",
                    'Rew': f"{total_reward:.3f}",
                    'Val': f"{final_portfolio_value:.4f}",
                    'St': step
                })

            avg_reward = np.mean(reward_history[-batch_len:])
            avg_value = np.mean(value_history[-batch_len:])
            avg_steps = np.mean(steps_history[-batch_len:])
            self.logger.info(
                f"Episode {ep + 1:4d} | "
                f"Avg Reward : {avg_reward:7.2f} | "
                f"Avg Value: {avg_value:8.2f} | "
                f"Avg Steps: {avg_steps:.1f}"
            )

            model_path = os.path.join(self.dir_path, f'inner_retrained_model-{ep}.pth')
            self.agent.save_model(model_path)
            self.logger.info(f"模型已保存到: {model_path}")

        # --- 画训练过程的曲线 ---
        pic_path = os.path.join(self.dir_path, 'training_history.png')
        window_size = config.days
        smoothed_value_history = np.convolve(
            value_history, np.ones(window_size) / window_size, mode='valid'
        )
        smoothed_epi = list(range(window_size, len(value_history) + 1))
        smoothed_reward_history = np.convolve(
            reward_history, np.ones(window_size) / window_size, mode='valid'
        )
        smoothed_epi_reward = list(range(window_size, len(reward_history) + 1))

        plt.figure(figsize=(18, 6))
        plt.subplot(1, 2, 1)
        plt.plot(smoothed_epi, smoothed_value_history, label='Smoothed Portfolio Value')
        plt.title("Portfolio Value History (Inner Training)")
        plt.xlabel("Batch")
        plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(smoothed_epi_reward, smoothed_reward_history, label='Raw Reward')
        plt.title("Reward History (Inner Training)")
        plt.xlabel("Batch")
        plt.legend()
        plt.tight_layout()
        plt.savefig(pic_path)
        plt.close()

    # ===================== Inner 测试：outer/inner 都不按 sign 分支 =====================

    def run_test(self):
        """测试模式运行（单一 inner actor + 单一 outer 接口）"""
        portfolio_values = []
        returns = []
        raw_folder = config.dataset['data_path']
        self.logger.info(f"开始测试，共{self.args.test_episodes}轮（GPU 模式）")

        for ep in range(self.args.test_episodes):
            outer_state, inner_state, outer_ssm_hidden, inner_ssm_hidden, prev_weight = self.env.test_reset()
            done = False
            episode_values = [self.env.initial_amount]
            outer_action = None
            step = 0

            with torch.no_grad():
                while not done:
                    # ---------- 第一次 outer 决策 ----------
                    if outer_action is None:
                        outer_action = self.agent.select_outer_action(
                            outer_state, outer_ssm_hidden
                        )

                        action = self.agent.select_inner_action(
                            inner_state, inner_ssm_hidden, outer_action, prev_weight
                        )

                        (next_outer_state,
                         next_inner_state,
                         next_outer_ssm_hidden,
                         next_inner_ssm_hidden,
                         next_prev_weight,
                         next_outer_action,
                         done,
                         info
                         ) = self.env.test_step(action, outer_action)

                        step += 1

                    else:
                        # ---------- 后续 inner 决策 ----------
                        action = self.agent.select_inner_action(
                            inner_state,inner_ssm_hidden,realtime_outer_action, prev_weight
                        )

                        (next_outer_state,
                         next_inner_state,
                         next_outer_ssm_hidden,
                         next_inner_ssm_hidden,
                         next_prev_weight,
                         next_outer_action,
                         done,
                         info) = self.env.test_step(action, realtime_outer_action)
                        step += 1

                    inner_state, prev_weight, realtime_outer_action = next_inner_state, next_prev_weight, next_outer_action
                    outer_ssm_hidden, inner_ssm_hidden = next_outer_ssm_hidden, next_inner_ssm_hidden

                    # outer horizon 或 牛熊反转：只在这里用 sign 判一下是否重置
                    if step == self.T:
                        outer_state = next_outer_state
                        step = 0
                        realtime_outer_action = self.agent.select_outer_action(
                            outer_state, outer_ssm_hidden
                        )
                        outer_action = realtime_outer_action

                    episode_values.append(info['portfolio_value'])

            portfolio_values.append(episode_values[-1])
            returns.append((episode_values[-1] / self.env.initial_amount) - 1)
            self.logger.info(
                f"Test Episode {ep + 1}/{self.args.test_episodes} | "
                f"Final Value: {episode_values[-1]:.2f} | "
                f"Return: {returns[-1]:.2%}"
            )

        # 绘图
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

    def run(self, outer_model_path: str = None):
        """执行完整的训练和/或测试流程：先加载 Outer 模型训练 Inner，再在测试集回测 Inner。"""
        action_path = os.path.join(self.dir_path, 'actions')
        if not os.path.exists(action_path):
            os.makedirs(action_path)

        # # ===== 1. 训练 Inner（加载 OuterTraining 的网络权重） =====
        # self.args.mode = 'train'
        # self.env = self.create_env(
        #     mode='train',
        #     start_date=config.train_start_date,
        #     end_date=config.train_end_date,
        # )
        # action_dim = self.env.action_dim
        # self.agent = self.create_agent(
        #     action_dim=action_dim,
        #     agent_type=self.args.agent_type,
        #     feature_extractor=self.args.feature_extractor
        # )
        #
        # # 如果外层模型路径未显式给出，则使用默认路径（与 OuterTraining.save_dir 对齐）
        # if outer_model_path is None:
        #     default_outer_dir = "./runs_outer_only"
        #     default_outer_ckpt = "outer_only_epoch3.pth"
        #     outer_model_path = os.path.join(default_outer_dir, default_outer_ckpt)
        #
        # self.logger.info(f"[InnerTraining] 使用外层模型路径: {outer_model_path}")
        # if not os.path.exists(outer_model_path):
        #     self.logger.error(f"[InnerTraining] 找不到外层模型文件: {outer_model_path}，终止 Inner 训练。")
        # else:
        #     # 调用内层训练逻辑（内部会 load_outer_models 并冻结 outer）
        #     self.run_train(outer_model_path)

        # ===== 2. 使用训练好的 Inner 模型在测试集回测 =====
        self.args.mode = 'test'
        self.env = self.create_env(
            mode='test',
            start_date=config.test_start_date,
            end_date=config.test_end_date,
        )
        action_dim = self.env.action_dim
        self.agent = self.create_agent(
            action_dim=action_dim,
            agent_type=self.args.agent_type,
            feature_extractor=self.args.feature_extractor
        )

        # 默认加载第 0 轮保存的内层模型进行测试
        inner_ckpt = os.path.join(self.dir_path, 'inner_retrained_model-1.pth')
        if os.path.exists(inner_ckpt):
            self.agent.load_model(inner_ckpt, training=False)
            self.logger.info(f"[InnerTraining] 成功加载内层模型进行测试: {inner_ckpt}")
            self.run_test()
        else:
            self.logger.error(f"[InnerTraining] 测试模型未找到: {inner_ckpt}")


# 主函数接口
def Inner_RL(cun_path, logger):
    # 假设你要用 outer_only_epoch3.pth 做 inner 的 teacher
    outer_ckpt = "./runs_outer_only/outer_only_epoch3.pth"
    rl_trading = InnerTraining(cun_path, logger)
    rl_trading.run(outer_ckpt)
