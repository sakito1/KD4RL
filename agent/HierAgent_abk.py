import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
import utils.config as config
from Components.HierActor import OuterActor, InnerActor
from Components.HierCritic import outer_Critic, inner_Critic
from Components.ReplayBuffer import ReplayBuffer_outer, ReplayBuffer_inner
import torch.nn.utils as nn_utils


class HierAgent:
    def __init__(self, action_dim, extractor_type):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # --- Load Model Parameters ---
        self.model_params = config.model_dict[extractor_type]['model_param']
        self.outer_bull_actor_params = self.model_params['outer_bull_actor']
        self.outer_bear_actor_params = self.model_params['outer_bear_actor']

        self.inner_actor_params = self.model_params['inner_actor']
        self.inner_critic_params = self.model_params['inner_critic']

        self.num_features = len(config.dataset['features_name']) + len(config.dataset['temporals_name'])
        self.action_dim = action_dim
        self.inner_action_dim = self.inner_actor_params['trade_num']
        # Inject feature dimensions into params
        self.outer_bull_actor_params['in_features'] = self.num_features
        self.outer_bear_actor_params['in_features'] = self.num_features
        self.inner_actor_params['in_features'] = self.num_features
        self.inner_critic_params['in_features'] = self.num_features

        # --- Outer SAC Components ---
        self.bull_outer_log_alpha = torch.tensor(np.log(1.0), requires_grad=True, device=self.device)
        self.bull_outer_alpha_optim = optim.Adam([self.bull_outer_log_alpha], lr=config.lr_alpha)
        self.bull_outer_target_entropy = -torch.tensor(action_dim, dtype=torch.float32, device=self.device)
        self.bear_outer_log_alpha = torch.tensor(np.log(1.0), requires_grad=True, device=self.device)
        self.bear_outer_alpha_optim = optim.Adam([self.bull_outer_log_alpha], lr=config.lr_alpha)
        self.bear_outer_target_entropy = -torch.tensor(action_dim, dtype=torch.float32, device=self.device)

        self.bull_outer_actor = self._build_bull_outer_actor().to(self.device)
        self.bear_outer_actor = self._build_bear_outer_actor().to(self.device)
        self.bull_outer_actor_optim = optim.Adam(self.bull_outer_actor.parameters(), lr=config.lr_actor)
        self.bear_outer_actor_optim = optim.Adam(self.bear_outer_actor.parameters(), lr=config.lr_actor)

        self.bull_outer_replay_buffer = ReplayBuffer_outer(capacity=config.outer_CAPACITY, device=self.device)
        self.bear_outer_replay_buffer = ReplayBuffer_outer(capacity=config.outer_CAPACITY, device=self.device)

        # --- Inner SAC Components ---
        self.bull_inner_log_alpha = torch.tensor(np.log(1.0), requires_grad=True, device=self.device)
        self.bull_inner_alpha_optim = optim.Adam([self.bull_inner_log_alpha], lr=config.lr_alpha)
        self.bear_inner_log_alpha = torch.tensor(np.log(1.0), requires_grad=True, device=self.device)
        self.bear_inner_alpha_optim = optim.Adam([self.bear_inner_log_alpha], lr=config.lr_alpha)
        self.bull_inner_target_entropy = -torch.tensor(self.inner_action_dim, dtype=torch.float32, device=self.device)
        self.bear_inner_target_entropy = -torch.tensor(self.inner_action_dim, dtype=torch.float32, device=self.device)

        self.bull_inner_actor = self._build_inner_actor().to(self.device)
        self.bear_inner_actor = self._build_inner_actor().to(self.device)
        self.bull_inner_actor_optim = optim.Adam(self.bull_inner_actor.parameters(), lr=config.lr_actor)
        self.bear_inner_actor_optim = optim.Adam(self.bear_inner_actor.parameters(), lr=config.lr_actor)

        self.bull_inner_critic1 = self._build_inner_critic().to(self.device)
        self.bear_inner_critic1 = self._build_inner_critic().to(self.device)
        self.bull_inner_critic2 = self._build_inner_critic().to(self.device)
        self.bear_inner_critic2 = self._build_inner_critic().to(self.device)
        self.bull_inner_critic1_target = self._build_inner_critic().to(self.device)
        self.bull_inner_critic2_target = self._build_inner_critic().to(self.device)
        self._hard_update(self.bull_inner_critic1_target, self.bull_inner_critic1)
        self._hard_update(self.bull_inner_critic2_target, self.bull_inner_critic2)
        self.bear_inner_critic1_target = self._build_inner_critic().to(self.device)
        self.bear_inner_critic2_target = self._build_inner_critic().to(self.device)
        self._hard_update(self.bear_inner_critic1_target, self.bear_inner_critic1)
        self._hard_update(self.bear_inner_critic2_target, self.bear_inner_critic2)

        self.bull_inner_actor_optim = optim.Adam(self.bull_inner_actor.parameters(), lr=config.lr_actor)
        self.bear_inner_actor_optim = optim.Adam(self.bear_inner_actor.parameters(), lr=config.lr_actor)
        self.bull_inner_critic_optim = optim.Adam(
            list(self.bull_inner_critic1.parameters()) + list(self.bull_inner_critic2.parameters()),
            lr=config.lr_critic)
        self.bear_inner_critic_optim = optim.Adam(
            list(self.bear_inner_critic1.parameters()) + list(self.bear_inner_critic2.parameters()),
            lr=config.lr_critic)

        self.bull_inner_replay_buffer = ReplayBuffer_inner(capacity=config.inner_CAPACITY, device=self.device)
        self.bear_inner_replay_buffer = ReplayBuffer_inner(capacity=config.inner_CAPACITY, device=self.device)

        # --- Common Parameters ---
        self.gamma = config.gamma
        self.tau = config.tau
        self.outer_batch_size = config.outer_batch_size
        self.inner_batch_size = config.inner_batch_size
        self.acc_steps = 16

    @property
    def bull_outer_alpha(self):
        return self.bull_outer_log_alpha.exp()

    @property
    def bull_inner_alpha(self):
        return self.bull_inner_log_alpha.exp()

    @property
    def bear_outer_alpha(self):
        return self.bear_outer_log_alpha.exp()

    @property
    def bear_inner_alpha(self):
        return self.bear_inner_log_alpha.exp()

    def _hard_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(s.data)

    def _soft_update(self, target, source):
        with torch.no_grad():
            for t, s in zip(target.parameters(), source.parameters()):
                t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def _build_bull_outer_actor(self):
        return OuterActor(**self.outer_bull_actor_params)

    def _build_bear_outer_actor(self):
        return OuterActor(**self.outer_bear_actor_params)

    def _build_inner_actor(self):
        return InnerActor(**self.inner_actor_params)

    def _build_inner_critic(self):
        return inner_Critic(**self.inner_critic_params)

    def select_bull_outer_action(self, outer_state, stocks_score, deterministic=False):
        with torch.no_grad():
            outer_state_tensor = outer_state.unsqueeze(0)
            stocks_score = stocks_score.unsqueeze(0)
            action, log_prob = self.bull_outer_actor(outer_state_tensor, stocks_score, deterministic=deterministic)
            action = action.squeeze(0)
        return action, log_prob

    def select_bear_outer_action(self, outer_state, stocks_score, deterministic=False):
        with torch.no_grad():
            outer_state_tensor = outer_state.unsqueeze(0)
            stocks_score_tensor = stocks_score.unsqueeze(0)
            action, log_prob = self.bear_outer_actor(outer_state_tensor, stocks_score_tensor,
                                                     deterministic=deterministic)
            action = action.squeeze(0)
        return action, log_prob

    def select_bull_inner_action(self, inner_state, outer_action, prev_weight, deterministic=False):
        with torch.no_grad():
            inner_state_tensor = inner_state.unsqueeze(0)
            outer_action_tensor = outer_action.unsqueeze(0)
            prev_weight_tensor = prev_weight.unsqueeze(0)
            action, log_prob = self.bull_inner_actor(inner_state_tensor, outer_action_tensor, prev_weight_tensor,
                                                     deterministic=deterministic)
            action = action.squeeze(0)
        return action

    def select_bear_inner_action(self, inner_state, outer_action, prev_weight, deterministic=False):
        with torch.no_grad():
            inner_state_tensor = inner_state.unsqueeze(0)
            outer_action_tensor = outer_action.unsqueeze(0)
            prev_weight_tensor = prev_weight.unsqueeze(0)
            action, log_prob = self.bear_inner_actor(inner_state_tensor, outer_action_tensor, prev_weight_tensor,
                                                     deterministic=deterministic)
            action = action.squeeze(0)
        return action

    def store_bull_outer_transition(self, outer_state, outer_action, outer_prices, step, stocks_score, next_outer_state,
                                    done):
        self.bull_outer_replay_buffer.store(outer_state, outer_action, outer_prices, step, stocks_score,
                                            next_outer_state, done)

    def store_bear_outer_transition(self, outer_state, outer_action, outer_prices, step, stocks_score, next_outer_state,
                                    done):
        self.bear_outer_replay_buffer.store(outer_state, outer_action, outer_prices, step, stocks_score,
                                            next_outer_state, done)

    def store_bull_inner_transition(self, inner_state, outer_action, prev_weight, action, reward, next_inner_state,
                                    next_outer_actions, done):
        self.bull_inner_replay_buffer.store(inner_state, outer_action, prev_weight, action, reward, next_inner_state,
                                            next_outer_actions, done)

    def store_bear_inner_transition(self, inner_state, outer_action, prev_weight, action, reward, next_inner_state,
                                    next_outer_actions, done):
        self.bear_inner_replay_buffer.store(inner_state, outer_action, prev_weight, action, reward, next_inner_state,
                                            next_outer_actions, done)

    def generate_sharp(self, actions, outer_prices, steps):
        trading_days_per_year = 252
        """获取当前所有股票的价格数据"""
        # 计算得到整个trajectory的夏普收益率，文中未考虑前一时间步的actions
        batch_size, n_assets, max_steps = outer_prices.shape
        max_steps = max_steps - 1
        # 1. 计算投资组合价值序列 (完全向量化)
        # 价格相对变化（相对于初始价格）
        price_relative = outer_prices / outer_prices[:, :, 0:1]  # (batch_size, n_assets, max_steps)

        # 投资组合价值：权重 × 价格相对变化
        portfolio_values = torch.sum(actions.unsqueeze(-1) * price_relative, dim=1)  # (batch_size, max_steps)

        # 计算日收益率: (P_t - P_{t-1}) / P_{t-1}
        portfolio_returns = (portfolio_values[:, 1:] - portfolio_values[:, :-1]) / portfolio_values[:, :-1]

        # 3. 创建有效数据掩码
        time_indices = torch.arange(max_steps, device=outer_prices.device).unsqueeze(0).expand(batch_size, max_steps)
        valid_mask = time_indices < steps.unsqueeze(1)

        # 计算每个样本的有效收益率均值
        portfolio_returns_masked = portfolio_returns * valid_mask.float()

        # 直接计算夏普比率
        mean_returns = torch.sum(portfolio_returns_masked, dim=1) / steps.float()
        diff_squared = (portfolio_returns_masked - mean_returns.unsqueeze(1)) ** 2
        diff_squared[~valid_mask] = 0  # 忽略 NaN
        std_returns = torch.sqrt(torch.sum(diff_squared) / steps.float())

        # 年化夏普比率
        sharpe_ratios = (mean_returns / std_returns)
        return -torch.sum(sharpe_ratios)

    def bull_outer_update(self):
        if len(self.bull_outer_replay_buffer) < self.outer_batch_size:
            return

        # 采样大batch
        outer_states, outer_actions, outer_prices, steps, stocks_scores, next_outer_states, dones = self.bull_outer_replay_buffer.sample(
            self.outer_batch_size)

        # 计算每个小batch的大小 (确保能整除)
        batch_size_per_step = self.outer_batch_size // self.acc_steps
        if self.outer_batch_size % self.acc_steps != 0:
            # 如果不能整除，调整batch_size_per_step并警告
            batch_size_per_step = self.outer_batch_size // self.acc_steps
            print(
                f"Warning: outer_batch_size ({self.outer_batch_size}) not divisible by acc_steps ({self.acc_steps}). Using {batch_size_per_step} per step.")

        # 清零优化器梯度 (只清零一次)
        self.bull_outer_actor_optim.zero_grad()
        self.bull_outer_alpha_optim.zero_grad()

        total_actor_loss = 0
        total_alpha_loss = 0
        # 梯度累积循环
        for step in range(self.acc_steps):
            # 提取当前小batch
            start_idx = step * batch_size_per_step
            end_idx = (step + 1) * batch_size_per_step
            steps_batch = steps[start_idx:end_idx]
            stocks_scores_batch = stocks_scores[start_idx:end_idx]
            states_batch = outer_states[start_idx:end_idx]
            outer_prices_batch = outer_prices[start_idx:end_idx]

            # --- Actor and Alpha Update ---
            pred_outer_actions, log_probs = self.bull_outer_actor(states_batch, stocks_scores_batch)
            sharpe_return = self.generate_sharp(pred_outer_actions, outer_prices_batch, steps_batch) * 1e4
            actor_loss = ((self.bull_outer_alpha * log_probs) + sharpe_return).mean()
            alpha_loss = -(self.bull_outer_alpha * (log_probs + self.bull_outer_target_entropy).detach()).mean(dim=0)

            total_actor_loss += actor_loss
            total_alpha_loss += alpha_loss

        # 累积梯度
        total_actor_loss = (total_actor_loss / self.acc_steps)
        total_alpha_loss = (total_alpha_loss / self.acc_steps)
        total_actor_loss.backward()
        total_alpha_loss.backward()

        # 统一更新优化器
        self.bull_outer_actor_optim.step()
        self.bull_outer_alpha_optim.step()

    def bear_outer_update(self):
        if len(self.bear_outer_replay_buffer) < self.outer_batch_size:
            return

        # 采样大batch
        outer_states, outer_actions, outer_prices, steps, stocks_scores, next_outer_states, dones = self.bear_outer_replay_buffer.sample(
            self.outer_batch_size)

        # 计算每个小batch的大小 (确保能整除)
        batch_size_per_step = self.outer_batch_size // self.acc_steps
        if self.outer_batch_size % self.acc_steps != 0:
            # 如果不能整除，调整batch_size_per_step并警告
            batch_size_per_step = self.outer_batch_size // self.acc_steps
            print(
                f"Warning: outer_batch_size ({self.outer_batch_size}) not divisible by acc_steps ({self.acc_steps}). Using {batch_size_per_step} per step.")

        # 清零优化器梯度 (只清零一次)
        self.bear_outer_actor_optim.zero_grad()
        self.bear_outer_alpha_optim.zero_grad()

        total_actor_loss = 0
        total_alpha_loss = 0
        # 梯度累积循环
        for step in range(self.acc_steps):
            # 提取当前小batch
            start_idx = step * batch_size_per_step
            end_idx = (step + 1) * batch_size_per_step
            states_batch = outer_states[start_idx:end_idx]
            outer_prices_batch = outer_prices[start_idx:end_idx]
            steps_batch = steps[start_idx:end_idx]
            stocks_scores_batch = stocks_scores[start_idx:end_idx]

            # --- Actor and Alpha Update ---
            pred_outer_actions, log_probs = self.bear_outer_actor(states_batch, stocks_scores_batch)
            sharpe_return = self.generate_sharp(pred_outer_actions, outer_prices_batch, steps_batch) * 1e4
            actor_loss = ((self.bear_outer_alpha * log_probs) + sharpe_return).mean()
            alpha_loss = -(self.bear_outer_alpha * (log_probs + self.bear_outer_target_entropy).detach()).mean(dim=0)

            total_actor_loss += actor_loss
            total_alpha_loss += alpha_loss

        # 累积梯度
        total_actor_loss = (total_actor_loss / self.acc_steps)
        total_alpha_loss = (total_alpha_loss / self.acc_steps)
        total_actor_loss.backward()
        total_alpha_loss.backward()

        # 统一更新优化器
        self.bear_outer_actor_optim.step()
        self.bear_outer_alpha_optim.step()

    def bull_inner_update(self):
        if len(self.bull_inner_replay_buffer) < self.inner_batch_size:
            return

        # 采样大batch
        inner_states, outer_actions, prev_weights, actions, rewards, next_inner_states, next_outer_actions, dones = self.bull_inner_replay_buffer.sample(
            self.inner_batch_size)

        # 清零优化器梯度 (只清零一次)
        self.bull_inner_critic_optim.zero_grad()
        self.bull_inner_actor_optim.zero_grad()
        self.bull_inner_alpha_optim.zero_grad()

        # --- Critic Update ---
        with torch.no_grad():
            next_prev_weights = actions
            next_inner_actions, next_log_probs = self.bull_inner_actor(next_inner_states, next_outer_actions,
                                                                       next_prev_weights)
            target_q1 = self.bull_inner_critic1_target(next_inner_states, next_prev_weights, next_inner_actions,
                                                       next_outer_actions) * 1e6
            target_q2 = self.bull_inner_critic2_target(next_inner_states, next_prev_weights, next_inner_actions,
                                                       next_outer_actions) * 1e6
            target_q = torch.min(target_q1, target_q2) - self.bull_inner_alpha * next_log_probs
            target_q = rewards * 1e6 + self.gamma * target_q

        current_q1 = self.bull_inner_critic1(inner_states, prev_weights, actions, outer_actions) * 1e6
        current_q2 = self.bull_inner_critic2(inner_states, prev_weights, actions, outer_actions) * 1e6
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        critic_loss.backward()
        self.bull_inner_critic_optim.step()

        # --- Actor and Alpha Update ---
        pred_inner_actions, log_probs = self.bull_inner_actor(inner_states, outer_actions, prev_weights)
        q1_pred = self.bull_inner_critic1(inner_states, prev_weights, pred_inner_actions, outer_actions) * 1e6
        q2_pred = self.bull_inner_critic2(inner_states, prev_weights, pred_inner_actions, outer_actions) * 1e6
        actor_loss = ((self.bull_inner_alpha * log_probs) - torch.min(q1_pred, q2_pred)).mean()
        actor_loss.backward()
        self.bull_inner_actor_optim.step()

        alpha_loss = -(self.bull_inner_alpha * (log_probs + self.bull_inner_target_entropy).detach()).mean(dim=0)
        alpha_loss.backward()
        self.bull_inner_alpha_optim.step()

        # 更新目标网络
        self._soft_update(self.bull_inner_critic1_target, self.bull_inner_critic1)
        self._soft_update(self.bull_inner_critic2_target, self.bull_inner_critic2)

    def bear_inner_update(self):
        if len(self.bear_inner_replay_buffer) < self.inner_batch_size:
            return

        # 采样大batch
        inner_states, outer_actions, prev_weights, actions, rewards, next_inner_states, next_outer_actions, dones = self.bear_inner_replay_buffer.sample(
            self.inner_batch_size)

        # 清零优化器梯度 (只清零一次)
        self.bear_inner_critic_optim.zero_grad()
        self.bear_inner_actor_optim.zero_grad()
        self.bear_inner_alpha_optim.zero_grad()

        # --- Critic Update ---
        with torch.no_grad():
            next_prev_weights = actions
            next_inner_actions, next_log_probs = self.bear_inner_actor(next_inner_states, next_outer_actions,
                                                                       next_prev_weights)
            target_q1 = self.bear_inner_critic1_target(next_inner_states, next_prev_weights, next_inner_actions,
                                                       next_outer_actions) * 1e6
            target_q2 = self.bear_inner_critic2_target(next_inner_states, next_prev_weights, next_inner_actions,
                                                       next_outer_actions) * 1e6
            target_q = torch.min(target_q1, target_q2) - self.bear_inner_alpha * next_log_probs
            target_q = rewards * 1e6 + self.gamma * target_q

        current_q1 = self.bear_inner_critic1(inner_states, prev_weights, actions, outer_actions) * 1e6
        current_q2 = self.bear_inner_critic2(inner_states, prev_weights, actions, outer_actions) * 1e6
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        critic_loss.backward()
        self.bear_inner_critic_optim.step()

        # --- Actor and Alpha Update ---
        pred_inner_actions, log_probs = self.bear_inner_actor(inner_states, outer_actions, prev_weights)
        q1_pred = self.bear_inner_critic1(inner_states, prev_weights, pred_inner_actions, outer_actions) * 1e6
        q2_pred = self.bear_inner_critic2(inner_states, prev_weights, pred_inner_actions, outer_actions) * 1e6
        actor_loss = ((self.bear_inner_alpha * log_probs) - torch.min(q1_pred, q2_pred)).mean()
        actor_loss.backward()
        self.bear_inner_actor_optim.step()

        alpha_loss = -(self.bear_inner_alpha * (log_probs + self.bear_inner_target_entropy).detach()).mean(dim=0)
        alpha_loss.backward()
        self.bear_inner_alpha_optim.step()

        # 更新目标网络
        self._soft_update(self.bear_inner_critic1_target, self.bear_inner_critic1)
        self._soft_update(self.bear_inner_critic2_target, self.bear_inner_critic2)

    def save_model(self, path):
        torch.save({
            'bull_outer_actor': self.bull_outer_actor.state_dict(),
            'bull_outer_log_alpha': self.bull_outer_log_alpha,
            'bull_outer_actor_optim': self.bull_outer_actor_optim.state_dict(),
            'bull_outer_alpha_optim': self.bull_outer_alpha_optim.state_dict(),

            'bear_outer_actor': self.bear_outer_actor.state_dict(),
            'bear_outer_log_alpha': self.bear_outer_log_alpha,
            'bear_outer_actor_optim': self.bear_outer_actor_optim.state_dict(),
            'bear_outer_alpha_optim': self.bear_outer_alpha_optim.state_dict(),

            'bull_inner_actor': self.bull_inner_actor.state_dict(),
            'bull_inner_critic1': self.bull_inner_critic1.state_dict(),
            'bull_inner_critic2': self.bull_inner_critic2.state_dict(),
            'bull_inner_critic1_target': self.bull_inner_critic1_target.state_dict(),
            'bull_inner_critic2_target': self.bull_inner_critic2_target.state_dict(),
            'bull_inner_log_alpha': self.bull_inner_log_alpha,
            'bull_inner_actor_optim': self.bull_inner_actor_optim.state_dict(),
            'bull_inner_critic_optim': self.bull_inner_critic_optim.state_dict(),
            'bull_inner_alpha_optim': self.bull_inner_alpha_optim.state_dict(),

            'bear_inner_actor': self.bear_inner_actor.state_dict(),
            'bear_inner_critic1': self.bear_inner_critic1.state_dict(),
            'bear_inner_critic2': self.bear_inner_critic2.state_dict(),
            'bear_inner_critic1_target': self.bear_inner_critic1_target.state_dict(),
            'bear_inner_critic2_target': self.bear_inner_critic2_target.state_dict(),
            'bear_inner_log_alpha': self.bear_inner_log_alpha,
            'bear_inner_actor_optim': self.bear_inner_actor_optim.state_dict(),
            'bear_inner_critic_optim': self.bear_inner_critic_optim.state_dict(),
            'bear_inner_alpha_optim': self.bear_inner_alpha_optim.state_dict(),
        }, path)

    def load_model(self, path, training=False, device=None):
        if device is None:
            device = self.device
        checkpoint = torch.load(path, map_location=device)

        # Load model weights
        self.bull_outer_actor.load_state_dict(checkpoint['bull_outer_actor'])
        self.bear_outer_actor.load_state_dict(checkpoint['bear_outer_actor'])
        self.bull_inner_actor.load_state_dict(checkpoint['bull_inner_actor'])
        self.bear_inner_actor.load_state_dict(checkpoint['bear_inner_actor'])

        if training == True:
            self.bear_inner_critic1.load_state_dict(checkpoint['bear_inner_critic1'])
            self.bear_inner_critic2.load_state_dict(checkpoint['bear_inner_critic2'])
            self.bear_inner_critic1_target.load_state_dict(checkpoint['bear_inner_critic1_target'])
            self.bear_inner_critic2_target.load_state_dict(checkpoint['bear_inner_critic2_target'])
            self.bull_inner_critic1.load_state_dict(checkpoint['bull_inner_critic1'])
            self.bull_inner_critic2.load_state_dict(checkpoint['bull_inner_critic2'])
            self.bull_inner_critic1_target.load_state_dict(checkpoint['bull_inner_critic1_target'])
            self.bull_inner_critic2_target.load_state_dict(checkpoint['bull_inner_critic2_target'])
            # Load optimizer states and log_alpha for continued training
            self.bull_outer_log_alpha = checkpoint['bull_outer_log_alpha']
            self.bull_outer_actor_optim.load_state_dict(checkpoint['bull_outer_actor_optim'])
            self.bull_outer_alpha_optim.load_state_dict(checkpoint['bull_outer_alpha_optim'])

            self.bear_outer_log_alpha = checkpoint['bear_outer_log_alpha']
            self.bear_outer_actor_optim.load_state_dict(checkpoint['bear_outer_actor_optim'])
            self.bear_outer_alpha_optim.load_state_dict(checkpoint['bear_outer_alpha_optim'])

            self.bull_inner_log_alpha = checkpoint['bull_inner_log_alpha']
            self.bull_inner_actor_optim.load_state_dict(checkpoint['bull_inner_actor_optim'])
            self.bull_inner_critic_optim.load_state_dict(checkpoint['bull_inner_critic_optim'])

            self.bear_inner_log_alpha = checkpoint['bear_inner_log_alpha']
            self.bear_inner_actor_optim.load_state_dict(checkpoint['bear_inner_actor_optim'])
            self.bear_inner_critic_optim.load_state_dict(checkpoint['bear_inner_critic_optim'])

            self.bull_inner_alpha_optim.load_state_dict(checkpoint['bull_inner_alpha_optim'])
            self.bear_inner_alpha_optim.load_state_dict(checkpoint['bear_inner_alpha_optim'])

            # Set models to training mode
            self.bull_outer_actor.train()
            self.bear_outer_actor.train()

            self.bull_inner_actor.train()
            self.bull_inner_critic1.train()
            self.bull_inner_critic2.train()
            self.bear_inner_actor.train()
            self.bear_inner_critic1.train()
            self.bear_inner_critic2.train()

        else:
            # Original behavior for evaluation
            self.bull_outer_log_alpha = checkpoint['bull_outer_log_alpha']
            self.bear_outer_log_alpha = checkpoint['bear_outer_log_alpha']

            self.bull_outer_actor.eval()
            self.bear_outer_actor.eval()
            self.bull_inner_actor.eval()
            self.bear_inner_actor.eval()

    def load_outer_models(self, path, device=None):
        """
        Loads only the outer actor models from a checkpoint.
        """
        if device is None:
            device = self.device
        print(f"Loading pre-trained OUTER models from: {path}")
        checkpoint = torch.load(path, map_location=device)

        self.bull_outer_actor.load_state_dict(checkpoint['bull_outer_actor'])
        self.bear_outer_actor.load_state_dict(checkpoint['bear_outer_actor'])

        # Set outer models to evaluation mode as they are frozen
        self.bull_outer_actor.eval()
        self.bear_outer_actor.eval()

        print("Successfully loaded and froze outer models.")
