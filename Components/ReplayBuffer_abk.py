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

class DouReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, asset_state, prev_weight, action, reward, short_term_reward, next_asset_state, done):
        # 直接使用父类的deque存储，无需手动管理position
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'asset_state': asset_state.astype(np.float32),

            'prev_weight': prev_weight.astype(np.float32),
            'action': action.astype(np.float32),
            'reward': np.float32(reward),
            'short_term_reward': np.float32(short_term_reward),
            'next_asset_state': next_asset_state.astype(np.float32),

            'done': np.float32(done)
        })

    def sample(self, batch_size, **kwargs):
        indices = np.random.choice(len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]

        # 使用字典键访问数据
        asset_states = torch.stack([torch.tensor(x['asset_state']) for x in batch]).to(self.device)

        prev_weights = torch.stack([torch.tensor(x['prev_weight']) for x in batch]).to(self.device)
        actions = torch.stack([torch.tensor(x['action']) for x in batch]).to(self.device)
        rewards = torch.stack([torch.tensor(x['reward']) for x in batch]).unsqueeze(1).to(self.device)
        short_term_rewards = torch.stack([torch.tensor(x['short_term_reward']) for x in batch]).unsqueeze(1).to(self.device)
        next_asset_states = torch.stack([torch.tensor(x['next_asset_state']) for x in batch]).to(self.device)

        dones = torch.stack([torch.tensor(x['done']) for x in batch]).unsqueeze(1).to(self.device)

        return asset_states, prev_weights, actions, rewards, short_term_rewards, next_asset_states, dones


class ReplayBuffer_v2(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, asset_state, prev_weight, action,  score, reward, sharp, next_asset_state, done):
        # 直接使用父类的deque存储，无需手动管理position
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'asset_state': asset_state.astype(np.float32),
            'prev_weight': prev_weight.astype(np.float32),
            'action': action.astype(np.float32),
            'score': np.float32(score),
            'reward': np.float32(reward),
            'sharp': np.float32(sharp),
            'next_asset_state': next_asset_state.astype(np.float32),
            'done': np.float32(done)
        })

    def sample(self, batch_size, **kwargs):
        indices = np.random.choice(len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]

        # 使用字典键访问数据
        asset_states = torch.stack([torch.tensor(x['asset_state']) for x in batch]).to(self.device)
        prev_weights = torch.stack([torch.tensor(x['prev_weight']) for x in batch]).to(self.device)
        actions = torch.stack([torch.tensor(x['action']) for x in batch]).to(self.device)
        rewards = torch.stack([torch.tensor(x['reward']) for x in batch]).unsqueeze(1).to(self.device)
        scores = torch.stack([torch.tensor(x['score']) for x in batch]).to(self.device)
        sharp = torch.stack([torch.tensor(x['sharp']) for x in batch]).to(self.device)
        next_asset_states = torch.stack([torch.tensor(x['next_asset_state']) for x in batch]).to(self.device)
        dones = torch.stack([torch.tensor(x['done']) for x in batch]).unsqueeze(1).to(self.device)

        return asset_states, prev_weights, actions, scores, rewards,  sharp, next_asset_states, dones


class ReplayBuffer_outer(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, outer_state, outer_action, sharpe, next_outer_state, done):
        # 直接使用父类的deque存储，无需手动管理position
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'outer_state': outer_state.astype(np.float32),
            'outer_action': outer_action.astype(np.float32),
            'sharpe': np.float32(sharpe),
            'next_outer_state': next_outer_state.astype(np.float32),
            'done': np.float32(done)
        })

    def sample(self, batch_size, **kwargs):
        indices = np.random.choice(len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]

        # 使用字典键访问数据
        outer_states = torch.stack([torch.tensor(x['outer_state']) for x in batch]).to(self.device)
        outer_actions = torch.stack([torch.tensor(x['outer_action']) for x in batch]).to(self.device)
        sharpes = torch.stack([torch.tensor(x['sharpe']) for x in batch]).unsqueeze(1).to(self.device)
        next_outer_states = torch.stack([torch.tensor(x['next_outer_state']) for x in batch]).to(self.device)
        dones = torch.stack([torch.tensor(x['done']) for x in batch]).unsqueeze(1).to(self.device)

        return outer_states, outer_actions, sharpes, next_outer_states, dones


class ReplayBuffer_inner(ReplayBuffer):
    def __init__(self, capacity, device):
        super().__init__(capacity)
        self.capacity = capacity
        self.device = device

    def store(self, inner_state, outer_action, outer_idx, prev_weight, action, reward, next_inner_state,done):
        # 直接使用父类的deque存储，无需手动管理position
        """ 存储经验并自动淘汰旧数据 """
        self.buffer.append({
            'inner_state': inner_state.astype(np.float32),
            'outer_action': outer_action.astype(np.float32),
            'outer_idx': outer_idx,
            'prev_weight': prev_weight.astype(np.float32),
            'action': action.astype(np.float32),
            'reward': np.float32(reward),
            'next_inner_state': next_inner_state.astype(np.float32),
            'done': np.float32(done)
        })

    def sample(self, batch_size, **kwargs):
        indices = np.random.choice(len(self.buffer), batch_size)
        batch = [self.buffer[i] for i in indices]

        # 使用字典键访问数据
        inner_states = torch.stack([torch.tensor(x['inner_state']) for x in batch]).to(self.device)
        outer_actions = torch.stack([torch.tensor(x['outer_action']) for x in batch]).to(self.device)
        outer_idxs = torch.stack([torch.tensor(x['outer_idx']) for x in batch]).to(self.device)
        prev_weights = torch.stack([torch.tensor(x['prev_weight']) for x in batch]).to(self.device)
        actions = torch.stack([torch.tensor(x['action']) for x in batch]).to(self.device)
        rewards = torch.stack([torch.tensor(x['reward']) for x in batch]).unsqueeze(1).to(self.device)
        next_inner_states = torch.stack([torch.tensor(x['next_inner_state']) for x in batch]).to(self.device)
        dones = torch.stack([torch.tensor(x['done']) for x in batch]).unsqueeze(1).to(self.device)

        return inner_states, outer_actions, outer_idxs, prev_weights, actions, rewards, next_inner_states, dones
