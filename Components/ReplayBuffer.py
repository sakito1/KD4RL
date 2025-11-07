import torch
import numpy as np
from collections import deque

# FIXME: sample返回的tensor需要在cuda上
class ReplayBuffer:

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)  # 主存储队列

    def store(self, asset_state, prev_weight, action, reward, next_asset_state, done):
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'asset_state': asset_state.astype(np.float32),
            'prev_weight': prev_weight.astype(np.float32),
            'action': action.astype(np.float32),
            'reward': np.float32(reward),
            'next_asset_state': next_asset_state.astype(np.float32),
            'done': np.float32(done)
        })


    def sample(self, batch_size):
        pass


    def update_priorities(self, indices, priorities):
        pass


    def __len__(self):
        return len(self.buffer)


# TODO: 均匀采样的方法
class BaseReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, asset_state, prev_weight, action, reward, next_asset_state, done):
        # 直接使用父类的deque存储，无需手动管理position
        super().store(asset_state, prev_weight, action, reward, next_asset_state, done)

    def sample(self, batch_size, **kwargs):
        indices = np.random.choice(len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]

        # 使用字典键访问数据
        asset_states = torch.stack([torch.tensor(x['asset_state']) for x in batch]).to(self.device)

        prev_weights = torch.stack([torch.tensor(x['prev_weight']) for x in batch]).to(self.device)
        actions = torch.stack([torch.tensor(x['action']) for x in batch]).to(self.device)
        rewards = torch.stack([torch.tensor(x['reward']) for x in batch]).unsqueeze(1).to(self.device)
        next_asset_states = torch.stack([torch.tensor(x['next_asset_state']) for x in batch]).to(self.device)

        dones = torch.stack([torch.tensor(x['done']) for x in batch]).unsqueeze(1).to(self.device)

        return asset_states,  prev_weights, actions, rewards, next_asset_states,  dones



class ReplayBuffer_outer(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, outer_state, outer_action, outer_prices, step, stocks_score, next_outer_state, done):
        # 直接使用父类的deque存储，无需手动管理position
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'outer_state': outer_state.cpu().numpy(),
            'outer_action': outer_action.cpu().numpy(),
            'outer_prices': outer_prices.cpu().numpy(),
            'step': step,
            'stocks_score': stocks_score.cpu().numpy(),
            'next_outer_state': next_outer_state.cpu().numpy(),
            'done': done
        })

    def sample(self, batch_size, **kwargs):
        """
        关键优化2：直接对存储的 Tensor 进行 stack，无任何设备迁移
        返回的所有 Tensor 均在指定 GPU 上，可直接传入 agent 计算
        """
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer 容量不足（当前 {len(self.buffer)}，需 {batch_size}）")

        # 随机采样索引
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        # # 从buffer末尾取最后batch_size个元素（最近存储的经验）
        # batch = list(self.buffer)[-batch_size:]

        # 1. 提取批量数据并 stack（直接用存储的 Tensor，无需 torch.tensor() 转换）
        outer_states = torch.tensor(np.stack([x['outer_state'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        outer_actions = torch.tensor(np.stack([x['outer_action'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        outer_prices = torch.tensor(np.stack([x['outer_prices'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        steps = torch.tensor(np.stack([x['step'] for x in batch],axis = 0), dtype=torch.long, device=self.device)
        stocks_scores = torch.tensor(np.stack([x['stocks_score'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        next_outer_states = torch.tensor(np.stack([x['next_outer_state'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)

        dones = torch.tensor(np.stack([x['done'] for x in batch],axis = 0), dtype=torch.float32, device=self.device).unsqueeze(1)

        return (
            outer_states,
            outer_actions,
            outer_prices,
            steps,
            stocks_scores,
            next_outer_states,
            dones
        )

class ReplayBuffer_inner(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)  # 复用父类 deque 初始化
        self.device = device

    def store(self, inner_state, outer_action, prev_weight, action, reward, next_inner_state, next_outer_action, done):
        """
        关键优化3：彻底删除 numpy 转换（astype(np.float32)）
        输入参数均为 GPU Tensor，直接存储即可，避免 GPU→CPU→numpy→CPU Tensor→GPU 的冗余迁移
        """
        self.buffer.append({
            'inner_state': inner_state.cpu().numpy(),  # 形状：(num_stocks, num_feats)（inner_window 已压缩）
            'outer_action': outer_action.cpu().numpy(),  # 与 outer buffer 中的 outer_action 一致
            'prev_weight': prev_weight.cpu().numpy(),  # 形状：(num_stocks,)（上一步权重）
            'action': action.cpu().numpy(),  # 形状：(num_stocks,)（当前动作权重）
            'reward': reward.item(),  # 形状：()（标量奖励 Tensor）
            'next_inner_state': next_inner_state.cpu().numpy(),  # 与 inner_state 形状一致
            'next_outer_action': next_outer_action.cpu().numpy(),
            'done': done  # 转成 Tensor  # 形状：()（bool 类型 Tensor）
        })

    def sample(self, batch_size, **kwargs):
        if len(self.buffer) < batch_size:
            raise ValueError(f"Buffer 容量不足（当前 {len(self.buffer)}，需 {batch_size}）")

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        # 批量提取并 stack，所有操作均在 GPU 上完成
        # inner_state 形状：(batch_size, num_stocks, num_feats)
        inner_states = torch.tensor(np.stack([x['inner_state'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        # outer_action 形状：(batch_size, num_stocks)
        outer_actions = torch.tensor(np.stack([x['outer_action'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        # prev_weight 形状：(batch_size, num_stocks)
        prev_weights = torch.tensor(np.stack([x['prev_weight'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        # action 形状：(batch_size, num_stocks)
        actions = torch.tensor(np.stack([x['action'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        # reward 转为 (batch_size, 1)
        rewards = torch.tensor(np.stack([x['reward'] for x in batch],axis = 0), dtype=torch.float32, device=self.device).unsqueeze(1)
        # next_inner_state 形状与 inner_states 一致
        next_inner_states = torch.tensor(np.stack([x['next_inner_state'] for x in batch],axis = 0), dtype=torch.float32, device=self.device)
        next_outer_actions = torch.tensor(np.stack([x['next_outer_action'] for x in batch], axis=0), dtype=torch.float32, device=self.device)
        # done 转为 float32，形状 (batch_size, 1)
        dones = torch.tensor(np.stack([x['done'] for x in batch],axis = 0), dtype=torch.float32, device=self.device).unsqueeze(1)

        # 容错：确保设备一致性
        return (
            inner_states,
            outer_actions,
            prev_weights,
            actions,
            rewards,
            next_inner_states,
            next_outer_actions,
            dones
        )


