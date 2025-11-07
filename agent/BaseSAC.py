import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
import utils.config as config
from Components.Actor import PolicyNetSimple
from Components.Critic import QValueNetSimple
from Components import BaseReplayBuffer

class SACAgent:
    def __init__(self, state_shape, action_dim, extractor_type):
        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_params = config.model_dict[extractor_type]
        self.actor_params = self.model_params['actor']
        self.critic_params = self.model_params['critic']
        self.num_features = len(config.dataset['features_name']) + len(config.dataset['temporals_name'])
        self.action_dim = action_dim
        self.actor_params['num_nodes'] = action_dim   # 减去现金节点
        self.actor_params['in_features'] = self.num_features
        self.critic_params['num_nodes'] = action_dim   # 减去现金节点
        self.critic_params['in_features'] = self.num_features
        # 初始化回放
        self.CAPACITY = config.CAPACITY
        self.beta_div=1

        # Actor网络（输出动作分布参数）
        self.actor = self._build_actor(action_dim).to(self.device)

        # 双Critic网络，用来减少Q值的高估，target网络是用来固定Q，从而更新主网络，主网络是用于训练和预测的
        self.critic1 = self._build_critic(action_dim).to(self.device)
        self.critic2 = self._build_critic(action_dim).to(self.device)

        # 目标网络
        self.critic1_target = self._build_critic(action_dim).to(self.device)
        self.critic2_target = self._build_critic(action_dim).to(self.device)
        # 复制网络参数
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())


        # 优化器
        self.actor_optim = optim.Adam([
            {'params': self.actor.parameters()}
        ], lr = 1e-4)

        self.critic_optim = optim.Adam([
            {'params': self.critic1.parameters()},
            {'params': self.critic2.parameters()}
        ], lr = 3e-4)

        # 熵系数，alpha是熵正则化权重系数，使用对数形式可以将alpha的值映射到更平滑的范围内，提高训练稳定性
        # SAC中alpha被设置为一个可学习的参数，自动调整适应, 这个熵是经验得到的
        self.target_entropy = torch.tensor(config.target_entropy,dtype=torch.float32 , device=self.device)
        self.log_alpha = torch.tensor(0.0, requires_grad=True, device=self.device)
        # self.alpha=torch.tensor(ALPHA, requires_grad=True, device=self.device)
        self.alpha_optim = optim.Adam([self.log_alpha], lr=3e-4)

        # 经验回放
        self.replay_buffer = BaseReplayBuffer(capacity=self.CAPACITY,device = self.device)
        self.batch_size = config.batch_size
        self.gamma = config.gamma
        self.tau = config.tau

    @property
    #装饰类，变成属性调用
    def alpha(self):
        return self.log_alpha.exp()

    def _hard_update(self, target, source):
        for t, s in zip(target.parameters(), source.parameters()):
            t.data.copy_(s.data)

    def store_transition(self, asset_state,  prev_weight, action, reward, next_asset_state, done):
        """存储经验到回放池"""
        asset_state = np.ascontiguousarray(asset_state)
        prev_weight = np.ascontiguousarray(prev_weight)
        action = np.ascontiguousarray(action)
        next_asset_state = np.ascontiguousarray(next_asset_state)
        self.replay_buffer.store(asset_state, prev_weight, action, reward, next_asset_state,  done)

    def _build_critic(self,action_dim ):
        return QValueNetSimple(**self.critic_params)

    def _build_actor(self, action_dim):
        return PolicyNetSimple(**self.actor_params)

    def _calc_beta(self, current_step):
        return min(1.0, 0.4 + 0.6 * current_step / 100)

    # 预测均值和方差，然后从分布中抽取动作，最后对动作进行softmax。
    def select_action(self, asset_state, prev_weight):
        with torch.no_grad():
            asset_state_tensor = torch.FloatTensor(asset_state).unsqueeze(0).to(self.device)  # 添加batch维度
            prev_weight_tensor = torch.FloatTensor(prev_weight).unsqueeze(0).to(self.device)
            action, log_prob= self.actor(asset_state_tensor, prev_weight_tensor)
        return action.squeeze(0).cpu().numpy(),log_prob.squeeze(0).cpu().numpy()

    def _sample_action(self, asset_states, prev_weights):
        actions, log_probs = self.actor(asset_states, prev_weights)
        return actions, log_probs

    def _soft_update(self, target, source):
        with torch.no_grad():
            for t, s in zip(target.parameters(), source.parameters()):
                t.data.copy_(t.data * (1.0 - self.tau) + s.data * self.tau)

    def update(self):
        if self.replay_buffer.__len__() < self.batch_size: # 只有填满了经验回放池才开始进行update
            return
        # 采样批次
        asset_states, prev_weights, actions, rewards, next_asset_states,  dones = self.replay_buffer.sample(self.batch_size)
        # 计算目标Q值
        next_actions, next_log_probs = self._sample_action(next_asset_states, actions)
        target_q1 = self.critic1_target(next_asset_states, next_actions)
        target_q2 = self.critic2_target(next_asset_states, next_actions)
        # next_log_probs越小不确定性越高，让target_q同时保持探索性和收益性
        target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
        # 不人为构建终点
        target_q = rewards + self.gamma * target_q

        # 计算当前Q值
        current_q1 = self.critic1(asset_states, actions)
        current_q2 = self.critic2(asset_states, actions)

        td_errors1 = F.mse_loss(current_q1, target_q.detach(), reduction='none')
        td_errors2 = F.mse_loss(current_q2, target_q.detach(), reduction='none')

        critic_loss = td_errors1.mean() + td_errors2.mean()

        # FIXME: 进行了梯度裁剪
        self.critic_optim.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic_optim.step()

        # Actor更新，actor的梯度反传不涉及feature的特征提取
        new_actions, log_probs = self._sample_action(asset_states, prev_weights)
        actor_q1 = self.critic1(asset_states, new_actions)
        actor_q2 = self.critic2(asset_states, new_actions)
        # actor_loss同样保持了探索性和收益性
        actor_loss = (self.alpha.detach() * log_probs - torch.min(actor_q1, actor_q2)).mean()

        # TODO: actor更新，涉及熵的部分
        self.actor_optim.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optim.step()


        # 当log_probs越大，探索性过强的时候，会限制alpha的大小，alpha下降
        alpha_loss = (self.alpha * (-log_probs - self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        # 软更新目标网络
        self._soft_update(self.critic1_target, self.critic1)
        self._soft_update(self.critic2_target, self.critic2)

    def save_model(self, path):
        """保存完整模型参数"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'log_alpha': self.log_alpha,
            'actor_optim': self.actor_optim.state_dict(),
            'critic_optim': self.critic_optim.state_dict(),
            'alpha_optim': self.alpha_optim.state_dict()
        }, path)


    def load_model(self, path, device=None):
        """加载模型参数"""
        if device is None:
            device = self.device

        checkpoint = torch.load(path, map_location=device)

        # 加载网络参数
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_target.load_state_dict(checkpoint['critic1_target'])
        self.critic2_target.load_state_dict(checkpoint['critic2_target'])

        # 加载优化器状态
        self.actor_optim.load_state_dict(checkpoint['actor_optim'])
        self.critic_optim.load_state_dict(checkpoint['critic_optim'])
        self.alpha_optim.load_state_dict(checkpoint['alpha_optim'])

        # 加载alpha参数
        self.log_alpha = checkpoint['log_alpha']

        # 设置为评估模式
        self.actor.eval()
        self.critic1.eval()
        self.critic2.eval()