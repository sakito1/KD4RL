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
        self.outer_actor_params = self.model_params['outer_actor']
        self.inner_actor_params = self.model_params['inner_actor']

        self.num_features = len(config.dataset['features_name']) + len(config.dataset['temporals_name'])
        self.action_dim = action_dim
        self.inner_action_dim = self.inner_actor_params['trade_num']
        # Inject feature dimensions into params
        self.outer_actor_params['in_features'] = self.num_features
        self.inner_actor_params['in_features'] = self.num_features

        # --- Outer SAC Components ---
        self.outer_log_alpha = torch.tensor(np.log(1.0), requires_grad=True, device=self.device)
        self.outer_alpha_optim = optim.Adam([self.outer_log_alpha], lr=config.lr_alpha)
        self.outer_target_entropy = -torch.tensor(action_dim, dtype=torch.float32, device=self.device)


        self.outer_actor = self._build_outer_actor().to(self.device)
        self.outer_actor_optim = optim.Adam(self.outer_actor.parameters(), lr=config.lr_actor)


        # ----- Inner 部分：策略梯度 + entropy（无 critic） -----
        self.inner_log_alpha = torch.tensor(
            np.log(1.0), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.inner_alpha_optim = optim.Adam([self.inner_log_alpha], lr=config.lr_alpha)
        self.inner_target_entropy = -torch.tensor(self.inner_action_dim, dtype=torch.float32, device=self.device)
        self.inner_actor = InnerActor(**self.inner_actor_params).to(self.device)
        self.inner_actor_optim = optim.Adam(self.inner_actor.parameters(), lr=config.lr_actor)
        self.inner_replay_buffer = ReplayBuffer_inner(capacity=config.inner_CAPACITY, device=self.device)

        # --- Common Parameters ---
        self.gamma = config.gamma
        self.tau = config.tau
        self.outer_batch_size = config.outer_batch_size
        self.inner_batch_size = config.inner_batch_size
        self.acc_steps = 16



    @property
    def inner_alpha(self):
        return self.inner_log_alpha.exp()

    @property
    def outer_alpha(self):
        return self.outer_log_alpha.exp()


    def _hard_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(s.data)

    def _soft_update(self, target, source):
        with torch.no_grad():
            for t, s in zip(target.parameters(), source.parameters()):
                t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def _build_outer_actor(self):
        return OuterActor(**self.outer_actor_params)


    def _build_inner_actor(self):
        return InnerActor(**self.inner_actor_params)

    # def _build_inner_critic(self):
    #     return inner_Critic(**self.inner_critic_params)

    def select_outer_action(self, outer_state,ssm_input):
        with torch.no_grad():
            outer_state_tensor = outer_state.unsqueeze(0)
            ssm_input = ssm_input.unsqueeze(0)
            action = self.outer_actor(outer_state_tensor,ssm_input)
            action = action.squeeze(0)
        return action


    def select_inner_action(self, inner_state, outer_action, prev_weight):
        with torch.no_grad():
            inner_state_tensor = inner_state.unsqueeze(0)
            outer_action_tensor = outer_action.unsqueeze(0)
            prev_weight_tensor = prev_weight.unsqueeze(0)
            action = self.inner_actor(inner_state_tensor, outer_action_tensor, prev_weight_tensor)
            action = action.squeeze(0)
        return action

    def store_inner_transition(self, inner_state, outer_action, prev_weight, future_ratio):
        self.inner_replay_buffer.store(inner_state, outer_action, prev_weight, future_ratio)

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


    # --------- Inner 更新：仿照 outer 结构，用 reward 做 PG ---------
    def _inner_update_one_side(self,
                               buffer,
                               actor,
                               actor_optim,
                               log_alpha,
                               alpha_optim,
                               target_entropy):
        if len(buffer) < self.inner_batch_size:
            return

        (inner_states,
         outer_actions,
         prev_weights,
         future_ratios) = buffer.sample(self.inner_batch_size)

        actor_optim.zero_grad()
        alpha_optim.zero_grad()

        # 1. 当前策略（基于 inner_states + outer_actions + prev_weights）生成内层权重
        # inner_states: (B,N,5,F)
        inner_actions, log_probs = actor(inner_states, outer_actions, prev_weights)  # (B,N), (B,1)
        log_return_inner = torch.log(torch.sum(future_ratios * inner_actions, dim=-1) + 1e-8)
        log_return_outer = torch.log(torch.sum(future_ratios * outer_actions, dim=-1) + 1e-8)
        # 5. 内层的相对收益提升：
        #    r_improve = log R_inner - log R_outer
        r_improve = log_return_inner-log_return_outer  # (B,)

        # 6. 目标：最大化平均提升 => 最小化 -mean(r_improve)
        improve_loss = -r_improve.mean() * 1e6

        # 7. 熵正则（结构仿 outer）
        alpha = log_alpha.exp()
        entropy_loss = (alpha * log_probs).mean()

        # 8. alpha 自适应更新（和 outer 完全一致）
        alpha_loss = -(alpha * (log_probs + target_entropy).detach()).mean(dim=0)

        total_loss = improve_loss + entropy_loss + alpha_loss
        total_loss.backward()

        actor_optim.step()
        alpha_optim.step()

        # ---------- 检查梯度是否产生 NaN/Inf ----------
        bad_grad = False
        for name, p in actor.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                print(f"[梯度异常-actor] {name} grad 出现 NaN/Inf")
                bad_grad = True

        # log_alpha 在 alpha_optim 的 param_group 里
        for group in alpha_optim.param_groups:
            for p in group['params']:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    print("[梯度异常-alpha] grad 出现 NaN/Inf")
                    bad_grad = True

        if bad_grad:
            # 打印关键调试信息
            print("[调试] 由于梯度 NaN/Inf，跳过本次更新")
            print("log_return_inner:", log_return_inner.detach().cpu().numpy()[:10])
            print("log_return_outer:", log_return_outer.detach().cpu().numpy()[:10])
            print("r_improve:", r_improve.detach().cpu().numpy()[:10])
            print("log_probs:", log_probs.detach().cpu().numpy()[:10])
            actor_optim.zero_grad()
            alpha_optim.zero_grad()
            return

        return r_improve.detach().mean().item()

    def inner_update(self):
        return self._inner_update_one_side(
            buffer=self.inner_replay_buffer,
            actor=self.inner_actor,
            actor_optim=self.inner_actor_optim,
            log_alpha=self.inner_log_alpha,
            alpha_optim=self.inner_alpha_optim,
            target_entropy=self.inner_target_entropy,
        )

        # ===== 模型保存 / 加载 =====

    def save_model(self, path):
        torch.save({
            # outer
            'outer_actor': self.outer_actor.state_dict(),
            'outer_log_alpha': self.outer_log_alpha.detach().cpu(),
            'outer_actor_optim': self.outer_actor_optim.state_dict(),
            'outer_alpha_optim': self.outer_alpha_optim.state_dict(),

            # inner
            'inner_actor': self.inner_actor.state_dict(),
            'inner_log_alpha': self.inner_log_alpha.detach().cpu(),
            'inner_actor_optim': self.inner_actor_optim.state_dict(),
            'inner_alpha_optim': self.inner_alpha_optim.state_dict(),

        }, path)

    def load_model(self, path, training=False, device=None):
        if device is None:
            device = self.device
        ckpt = torch.load(path, map_location=device)

        # outer
        if 'outer_actor' in ckpt:
            self.outer_actor.load_state_dict(ckpt['outer_actor'])
        if 'outer_log_alpha' in ckpt:
            self.outer_log_alpha.data.copy_(ckpt['outer_log_alpha'].to(device))

        # inner
        if 'inner_actor' in ckpt:
            self.inner_actor.load_state_dict(ckpt['inner_actor'])
        if 'inner_log_alpha' in ckpt:
            self.inner_log_alpha.data.copy_(ckpt['inner_log_alpha'].to(device))

        if training:
            if 'outer_actor_optim' in ckpt:
                self.outer_actor_optim.load_state_dict(ckpt['outer_actor_optim'])
            if 'outer_alpha_optim' in ckpt:
                self.outer_alpha_optim.load_state_dict(ckpt['outer_alpha_optim'])

            if 'inner_actor_optim' in ckpt:
                self.inner_actor_optim.load_state_dict(ckpt['inner_actor_optim'])
            if 'inner_alpha_optim' in ckpt:
                self.inner_alpha_optim.load_state_dict(ckpt['inner_alpha_optim'])

            self.outer_actor.train()
            self.inner_actor.train()
        else:
            self.outer_actor.eval()
            self.inner_actor.eval()

    def load_outer_models(self, path, device=None):
        if device is None:
            device = self.device
        print(f"Loading pre-trained OUTER model from: {path}")
        ckpt = torch.load(path, map_location=device)

        self.outer_actor.load_state_dict(ckpt['outer_actor'])
        self.outer_actor.eval()
        print("Successfully loaded and froze outer model.")
