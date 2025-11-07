from env import BaselineEnv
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

class RLTrading:
    def __init__(self, cun_path, logger):
        self.cun_path = cun_path
        self.logger = logger
        self.args = self.parse_args()
        self._setup_defaults()
        self.dir_path = self._create_dir_path()
        self._create_directory()

        # 初始化环境和智能体变量
        self.env = None
        self.agent = None

    def parse_args(self):
        """解析命令行参数"""
        parser = argparse.ArgumentParser(description='强化学习交易系统参数配置')

        # 基本配置
        parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'],
                            help='运行模式: train(训练) 或 test(测试)')
        parser.add_argument('--batch-size', type=int, default=200,
                            help='批次大小')
        parser.add_argument('--episodes', type=int, default=100,
                            help='训练/测试轮次')
        parser.add_argument('--model-path', type=str, default=None,
                            help='测试模式下加载的模型路径')

        # 模型配置
        parser.add_argument('--agent-type', type=str, default='sac_double_hc_kd2',
                            choices=['sac_double_hc_kd', 'sac_double_hc_kd2'],
                            help='智能体类型')
        parser.add_argument('--feature-extractor', type=str, default='fe_end',
                            help='特征提取器类型')
        parser.add_argument('--state', type=str, default='one',
                            help='状态类型')
        parser.add_argument('--RLtype', type=str, default='KD',
                            help='RL模式')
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
        self.args.batch_size = config.batch_size
        self.args.agent_type = 'SAC'
        self.args.train_episodes = config.train_episodes
        self.args.test_episodes = config.test_episodes
        self.args.feature_extractor = 'BaseSAC'
        self.args.RLtype = 'BaselineSAC'
        self.args.lastfix = '国内股市-持续型决策'
        self.logger.info("\n=== 参数配置 ===")
        for arg in vars(self.args):
            self.logger.info(f"{arg}: {getattr(self.args, arg)}")
        self.logger.info("======================\n")

    def _create_dir_path(self):
        """创建目录路径"""
        return os.path.join(
            self.cun_path,
            f'{self.args.agent_type}-{self.args.feature_extractor}-{self.args.state}-{self.args.RLtype}-{self.args.lastfix}'
        )

    def _create_directory(self):
        """创建保存结果的目录"""
        try:
            os.makedirs(self.dir_path, exist_ok=True)
            self.logger.info(f"成功创建目录: {self.dir_path}")
        except OSError as e:
            self.logger.info(f"创建目录失败: {e}")

    def create_agent(self, state_shape, action_dim: int, agent_type:str, feature_extractor:str):
        """创建智能体"""
        agents = {
            'SAC': SACAgent,
        }
        return agents[agent_type](
            state_shape=state_shape,
            action_dim=action_dim,
            extractor_type=feature_extractor
        )

    def create_env(self, mode, start_date, end_date):
        """创建环境"""
        env_dict = {
            'BaselineSAC': BaselineEnv
        }
        return env_dict[self.args.RLtype](
            mode=mode,
            start_date=start_date,
            end_date=end_date,
            cun_file=self.dir_path,
            logger=self.logger
        )

    def run_test(self):
        """测试模式运行"""
        portfolio_values = []
        returns = []
        raw_folder = config.dataset['raw_path']
        self.logger.info(f"开始测试，共{self.args.test_episodes}轮")

        for ep in range(self.args.test_episodes):
            asset_state, prev_weight = self.env.test_reset()
            done = False
            episode_values = [self.env.initial_amount]

            with torch.no_grad():
                while not done:
                    action, _ = self.agent.select_action(asset_state, prev_weight)
                    next_asset_state, next_prev_weight, reward, done, info = self.env.test_step(action)
                    episode_values.append(info['portfolio_value'])
                    asset_state, prev_weight = next_asset_state, next_prev_weight

            portfolio_values.append(episode_values)
            returns.append(info['portfolio_value'] / self.env.initial_amount - 1)
            self.logger.info(
                f"Test Episode {ep + 1}/{self.args.test_episodes} | Final Value: {info['portfolio_value']:.2f} | Return: {returns[-1]:.2%}")

        self.logger.info("\n=== 测试结果汇总 ===")
        self.logger.info(
            f"平均收益率: {np.mean(returns):.2%} | 最大收益率: {np.max(returns):.2%} | 最小收益率: {np.min(returns):.2%} | 收益波动率: {np.std(returns):.2%}")

        # 读取股票列表并绘制图表
        with open(config.dataset['stocks_path']) as f:
            stocks = [s.strip() for s in f]

        prices_df = load_prices(raw_folder, stocks)

        for epi in range(1, self.args.test_episodes + 1):
            w_file = f"{self.dir_path}/actions/actions_epi{epi}.csv"
            weights_df = load_weights(w_file)

            contrib_df = compute_asset_contributions(
                weights_df, prices_df,
                transaction_cost_pct=0.001,
                initial_value=1000
            )

            plot_price_and_contrib(
                weights_df, prices_df, contrib_df,
                save_path=f"{self.dir_path}/combined_ep{epi}.png"
            )

    def run_train(self):
        """训练模式运行"""
        print_interval = config.print_interval
        reward_history = []
        value_history = []
        steps_history = []
        epi = []
        # 读取股票列表并绘制图表
        with open(config.dataset['stocks_path']) as f:
            stocks = [s.strip() for s in f]
        asset_name= stocks
        self.logger.info(f"开始训练，共{self.args.train_episodes}轮")
        # 创建进度条并设置自定义显示格式
        pbar = tqdm(range(self.args.train_episodes), desc="Training Episodes")
        for ep in pbar:
            # 初始化股票市场和初始投资组合
            asset_state, prev_weight = self.env.reset()
            total_reward = 0
            done = False
            step = 0
            episode_alphas = []
            # 用于记录最后5个epoch的表现
            actions_history = []
            date_history = []

            while not done:
                # 根据股市和当天的投资组合决策
                action, _ = self.agent.select_action(asset_state, prev_weight)
                # 需要pre_weight是因为actor决策需要上一个动作，那么next_prev_weight就是action
                next_asset_state,  next_prev_weight, reward, done, info = self.env.step(action)
                self.agent.store_transition(asset_state,prev_weight, action, reward, next_asset_state,done)

                # 记录alpha值
                episode_alphas.append(self.agent.alpha.item())
                if step % 100 == 0:
                    self.agent.update()

                total_reward += reward
                asset_state, prev_weight = next_asset_state, next_prev_weight
                step += 1
                if ep >= self.args.train_episodes - 5:
                    actions_history.append(info['actions'])
                    date_history.append(info['date'])

            if ep >= self.args.train_episodes - 5:
                actions_array = np.array(actions_history)  # 形状: (num_dates, num_stocks + 1)
                # 创建动作DataFrame（行为日期，列为资产名）
                actions_df = pd.DataFrame(
                    data=actions_array,
                    index=pd.to_datetime(date_history),  # 使用日期作为索引
                    columns=asset_name
                )
                # 保存动作到CSV
                actions_df.to_csv(f"{self.dir_path}/actions/train_actions_epi{ep}.csv")
                raw_folder = config.dataset['raw_path']
                prices_df = load_prices(raw_folder, stocks)

                weights_df = actions_df

                contrib_df = compute_asset_contributions(
                    weights_df, prices_df,
                    transaction_cost_pct=0.001,
                    initial_value=1000
                )

                plot_price_and_contrib(
                    weights_df, prices_df, contrib_df,
                    save_path=f"{self.dir_path}/train_combined_ep{ep}.png"
                )

            reward_history.append(total_reward)
            value_history.append(info['portfolio_value'])
            steps_history.append(step)
            epi.append(ep + 1)
            # 计算本轮的平均alpha
            avg_alpha = np.mean(episode_alphas)
            # 在进度条中显示alpha值
            pbar.set_postfix({
                'Episode': ep + 1,
                'Avg Alpha': f'{avg_alpha:.4f}',
                'Reward': f'{total_reward:.2f}'
            })

            if (ep + 1) % print_interval == 0:
                avg_reward = np.mean(reward_history[-print_interval:])
                avg_steps = np.mean(steps_history[-print_interval:])
                avg_portfolio_value = np.mean(value_history[-print_interval:])
                self.logger.info(
                    f"Episode {ep + 1:4d} | Avg Reward (last {print_interval}): {avg_reward:7.2f} | Avg Value: {avg_portfolio_value:8.2f} | Avg Steps: {avg_steps}")


        # 计算平滑后的价值历史
        window_size = config.days
        smoothed_value_history = np.convolve(value_history, np.ones(window_size) / window_size, mode='valid')
        smoothed_epi = epi[window_size - 1:]

        # 保存模型
        model_path = os.path.join(self.dir_path, 'portfolio_model.pth')
        self.agent.save_model(model_path)
        self.logger.info(f"模型已保存到: {model_path}")

        # 绘制训练历史图表
        pic_path = os.path.join(self.dir_path, 'training_history.png')
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.plot(smoothed_epi, smoothed_value_history)
        plt.title("Portfolio Value History")
        plt.subplot(1, 2, 2)
        plt.plot(epi, reward_history)
        plt.title("Reward History")
        plt.savefig(pic_path)
        plt.close()

    def run(self):
        """执行完整的训练和测试流程"""
        self.logger.info('开始训练Base RL模型')

        action_path = os.path.join(self.dir_path, 'actions')
         # 创建动作保存目录
        if not os.path.exists(action_path):
            os.makedirs(action_path)

        # 训练阶段
        self.args.mode = 'train'
        self.env = self.create_env(
            self.args.mode,
            config.train_start_date,
            config.train_end_date
        )

        # 获取状态空间信息并创建智能体
        asset_state_shape = self.env.asset_state_shape
        state_shape = asset_state_shape
        action_dim = self.env.action_dim
        self.agent = self.create_agent(state_shape, action_dim, self.args.agent_type, self.args.feature_extractor)

        # 执行训练
        self.run_train()

        # 测试阶段
        self.args.mode = 'test'
        self.env = self.create_env(
            self.args.mode,
            config.test_start_date,
            config.test_end_date
        )

        # 重新初始化智能体并加载模型
        asset_state_shape = self.env.asset_state_shape

        state_shape = asset_state_shape
        action_dim = self.env.action_dim
        self.agent = self.create_agent(state_shape, action_dim, self.args.agent_type, self.args.feature_extractor)

        model_path = os.path.join(self.dir_path, 'portfolio_model.pth')
        self.agent.load_model(model_path)
        self.logger.info(f"成功加载模型：{model_path}")

        # 执行测试
        self.run_test()


# 原函数接口保持不变
def Base_RL(cun_path, logger):
    rl_trading = RLTrading(cun_path, logger)
    rl_trading.run()
