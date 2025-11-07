import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
import utils.config as config
from Components.Actor import PolicyNetSimple  # 需确保该网络输出连续动作（如用tanh激活）
from Components.Critic import QValueNetSimple
from Components import BaseReplayBuffer


# -------------------------- 新增：DDPG探索用OU噪声类 --------------------------
class OUNoise:
    """Ornstein-Uhlenbeck噪声，用于DDPG的动作探索（比高斯噪声更平滑）"""

    def __init__(self, action_dim, mu=0.0, theta=0.15, sigma=0.2):
        self.action_dim = action_dim
        self.mu = mu  # 均值
        self.theta = theta  # 回归系数
        self.sigma = sigma  # 噪声强度
        self.reset()

    def reset(self):
        """重置噪声状态"""
        self.state = np.ones(self.action_dim) * self.mu

    def sample(self):
        """生成噪声"""
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.action_dim)
        self.state += dx
        return self.state


class DDPGAgent:  # 类名从SACAgent改为DDPGAgent
    def __init__(self, state_shape, action_dim, extractor_type):
        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_params = config.model_dict[extractor_type]
        self.actor_params = self.model_params['actor']
        self.critic_params = self.model_params['critic']
        self.num_features = len(config.dataset['features_name']) + len(config.dataset['temporals_name'])
        self.action_dim = action_dim

        # 调整Actor/Critic网络输入输出（DDPG用连续动作，需确保PolicyNetSimple输出连续值）
        self.actor_params['num_nodes'] = action_dim  # Actor输出连续动作向量
        self.actor_params['in_features'] = self.num_features
        self.critic_params['num_nodes'] = action_dim  # Critic输入动作维度
        self.critic_params['in_features'] = self.num_features

        # 经验回放（复用原逻辑）
        self.CAPACITY = config.CAPACITY
        self.replay_buffer = BaseReplayBuffer(capacity=self.CAPACITY, device=self.device)
        self.batch_size = config.batch_size
        self.gamma = config.gamma  # 折扣因子
        self.tau = config.tau  # 软更新系数

        # -------------------------- 改动1：DDPG核心网络（新增目标Actor） --------------------------
        # 主Actor（确定性策略，输出连续动作）
        self.actor = self._build_actor(action_dim).to(self.device)
        # 目标Actor（稳定目标Q值计算，SAC无此网络）
        self.actor_target = self._build_actor(action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())  # 初始复制主Actor参数

        # 双Critic（保留双Critic以减少Q值高估，DDPG可单可双，此处复用原双Critic）
        self.critic1 = self._build_critic(action_dim).to(self.device)
        self.critic2 = self._build_critic(action_dim).to(self.device)
        # 目标Critic（复用原逻辑）
        self.critic1_target = self._build_critic(action_dim).to(self.device)
        self.critic2_target = self._build_critic(action_dim).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        # -------------------------- 改动2：优化器（移除alpha优化器） --------------------------
        # Actor优化器
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=1e-4)
        # Critic优化器（复用原双Critic优化）
        self.critic_optim = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=3e-4
        )

        # -------------------------- 改动3：初始化探索噪声（DDPG核心） --------------------------
        self.ou_noise = OUNoise(action_dim=action_dim)

    def _build_critic(self, action_dim):
        return QValueNetSimple(**self.critic_params)

    def _build_actor(self, action_dim):
        # 关键：确保PolicyNetSimple输出层用tanh激活（限制动作范围到[-1,1]，符合DDPG连续动作需求）
        # 若原网络用softmax（SAC离散动作），需修改为tanh！
        return PolicyNetSimple(**self.actor_params)

    def _soft_update(self, target, source):
        """软更新目标网络（复用原逻辑，新增目标Actor更新）"""
        with torch.no_grad():
            for t, s in zip(target.parameters(), source.parameters()):
                t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def store_transition(self, asset_state, prev_weight, action, reward, next_asset_state, done):
        """复用原经验存储逻辑（若任务无需prev_weight，可删除该参数）"""
        asset_state = np.ascontiguousarray(asset_state)
        prev_weight = np.ascontiguousarray(prev_weight)
        action = np.ascontiguousarray(action)
        next_asset_state = np.ascontiguousarray(next_asset_state)
        self.replay_buffer.store(asset_state, prev_weight, action, reward, next_asset_state, done)

    # -------------------------- 改动4：动作选择（确定性动作+OU噪声，移除log_prob） --------------------------
    def select_action(self, asset_state, prev_weight, is_training=True):
        """
        DDPG动作选择逻辑：
        - 训练时：主Actor输出确定性动作 + OU噪声（探索）
        - 测试时：仅主Actor输出动作（无噪声，利用）
        """
        with torch.no_grad():
            # 转换输入为张量
            asset_state_tensor = torch.FloatTensor(asset_state).unsqueeze(0).to(self.device)
            prev_weight_tensor = torch.FloatTensor(prev_weight).unsqueeze(0).to(self.device)
            # 主Actor输出确定性动作（无分布，无log_prob）
            action = self.actor(asset_state_tensor, prev_weight_tensor).squeeze(0).cpu().numpy()

        # 训练时添加OU噪声（探索）
        if is_training:
            noise = self.ou_noise.sample()
            action = np.clip(action + noise, -1.0, 1.0)  # 裁剪动作到[-1,1]（避免噪声过大）

        return action  # DDPG无动作概率，仅返回动作向量

    # -------------------------- 改动5：核心更新逻辑（移除熵相关，新增目标Actor计算） --------------------------
    def update(self):
        if self.replay_buffer.__len__() < self.batch_size:
            return  # 回放池未填满，不更新

        # 1. 从回放池采样批次数据
        asset_states, prev_weights, actions, rewards, next_asset_states, dones = self.replay_buffer.sample(
            self.batch_size)
        # 转换数据类型（确保与网络输出匹配）
        actions = actions.float()
        rewards = rewards.float().unsqueeze(1)
        dones = dones.float().unsqueeze(1)  # done=1时，未来收益为0

        # 2. 计算目标Q值（DDPG核心：目标Critic输入目标Actor的动作）
        with torch.no_grad():
            # 目标Actor输出next_state的确定性动作（无噪声）
            next_actions = self.actor_target(next_asset_states, actions)  # prev_weight为当前动作
            # 目标Critic计算Q值（双Critic取min，减少高估）
            target_q1 = self.critic1_target(next_asset_states, next_actions)
            target_q2 = self.critic2_target(next_asset_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            # DDPG目标Q公式：r + gamma * target_q * (1 - done)（无熵项）
            target_q = rewards + self.gamma * target_q * (1 - dones)

        # 3. 更新双Critic网络（最小化当前Q与目标Q的MSE）
        current_q1 = self.critic1(asset_states, actions)
        current_q2 = self.critic2(asset_states, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(list(self.critic1.parameters()) + list(self.critic2.parameters()), 1.0)
        self.critic_optim.step()

        # 4. 更新主Actor网络（最大化Critic评估的Q值，DDPG无熵正则）
        # 冻结Critic梯度（仅更新Actor）
        for param in self.critic1.parameters():
            param.requires_grad = False
        for param in self.critic2.parameters():
            param.requires_grad = False

        # Actor输出当前state的动作，最小化 -Q值（等价于最大化Q值）
        new_actions = self.actor(asset_states, prev_weights)
        actor_loss = -torch.min(self.critic1(asset_states, new_actions), self.critic2(asset_states, new_actions)).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optim.step()

        # 解冻Critic梯度
        for param in self.critic1.parameters():
            param.requires_grad = True
        for param in self.critic2.parameters():
            param.requires_grad = True

        # 5. 软更新所有目标网络（新增目标Actor的更新，SAC无此步）
        self._soft_update(self.critic1_target, self.critic1)
        self._soft_update(self.critic2_target, self.critic2)
        self._soft_update(self.actor_target, self.actor)

    # -------------------------- 改动6：保存/加载模型（新增目标Actor参数） --------------------------
    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),  # 新增目标Actor
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'actor_optim': self.actor_optim.state_dict(),
            'critic_optim': self.critic_optim.state_dict()
        }, path)

    def load_model(self, path, device=None):
        if device is None:
            device = self.device
        checkpoint = torch.load(path, map_location=device)

        # 加载网络参数（新增目标Actor）
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_target.load_state_dict(checkpoint['critic1_target'])
        self.critic2_target.load_state_dict(checkpoint['critic2_target'])

        # 加载优化器状态
        self.actor_optim.load_state_dict(checkpoint['actor_optim'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim'])

        # 设置评估模式
        self.actor.eval()
        self.actor_target.eval()
        self.critic1.eval()
        self.critic2.eval()
        self.critic1_target.eval()
        self.critic2_target.eval()