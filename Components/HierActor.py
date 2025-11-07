import torch
import torch.nn as nn
import torch.nn.functional as F
from Components.Feature import AssetLSTMATTN, CAAN
import torch.distributions as distributions

class OuterActor_abk(nn.Module):
    """外层Actor：对30支股票打分，选择前10支并确定基础权重（SAC版本）"""

    def __init__(self, hidden_dim1, hidden_dim2, in_features, trade_num):
        super(OuterActor, self).__init__()
        self.asset_lstm = AssetLSTMATTN(input_dim=in_features,
                                        hidden_dim=hidden_dim1,
                                        num_layers=2,
                                        dropout=0.2)
        # 注意：CAAN的输入维度需要+1，这里假设CAAN内部能处理或已修改
        self.caan = CAAN(
            hidden_dim=hidden_dim2,
            dropout_p=0.2
        )
        self.trade_num = trade_num
        
        # SAC: 输出分布的均值和对数标准差
        self.mean_layer = nn.Sequential(
            nn.Linear(hidden_dim2, 1),
            nn.Sigmoid())
        self.log_std_layer = nn.Linear(hidden_dim2, 1)

    def forward(self, outer_input,  deterministic=False):
        asset_features = self.asset_lstm(outer_input)  # [B, N, H1]

        # 使用CAAN或其他方式获取特征
        # 注意：这里的self.caan可能需要调整以输出适合生成均值和标准差的特征
        # 假设caan的输出是 [B, N, H2]
        processed_features = self.caan(asset_features) # [B, N, H2]

        mean = self.mean_layer(processed_features).squeeze(-1) # [B, N]
        log_std = self.log_std_layer(processed_features).squeeze(-1) # [B, N]
        log_std = torch.clamp(log_std, min=-20, max=-1) # 限制范围
        std = torch.exp(log_std)

        # 创建正态分布
        dist = distributions.Normal(mean, std)
        
        if deterministic:
            scores = dist.mean
        else:
            scores = dist.rsample() # 使用rsample()以允许梯度回传
        
        # 计算log_prob
        log_prob = dist.log_prob(scores).sum(dim=-1, keepdim=True)

        # ---接下来的逻辑与DDPG版本类似，但基于采样出的scores---
        
        # 计算买卖目标
        top_val, top_indices = torch.topk(scores, k=self.trade_num)

        # 计算买卖比例（使用softmax）
        buy_por = F.softmax(top_val, dim=1)
        
        # 创建一个与原始分数相同维度的零张量
        actions = torch.zeros_like(scores)
        
        # # 生成批次索引
        # batch_idx = torch.arange(actions.size(0), device=actions.device).unsqueeze(1)
        
        # 将buy_por填充到对应的topk索引位置
        actions = actions.scatter(1, top_indices, buy_por)

        return actions, log_prob, top_indices


class OuterActor(nn.Module):
    """外层Actor：对30支股票打分，选择前10支并确定基础权重（SAC版本）"""

    def __init__(self, hidden_dim1, hidden_dim2, in_features, trade_num):
        super(OuterActor, self).__init__()
        self.asset_lstm = AssetLSTMATTN(input_dim=in_features,
                                        hidden_dim=hidden_dim1,
                                        num_layers=2,
                                        dropout=0.2)
        # 注意：CAAN的输入维度需要+1，这里假设CAAN内部能处理或已修改
        self.caan = CAAN(
            hidden_dim=hidden_dim2,
            dropout_p=0.2
        )

        self.trade_num = trade_num

        # SAC: 输出分布的均值和对数标准差
        self.mean_layer = nn.Sequential(
            nn.Linear(hidden_dim2, 1),
            nn.Sigmoid())
        self.log_std_layer = nn.Linear(hidden_dim2, 1)

    def forward(self, outer_input, stocks_score, deterministic=False):
        asset_features = self.asset_lstm(outer_input)  # [B, N, H1]

        # 使用CAAN或其他方式获取特征
        # 注意：这里的self.caan可能需要调整以输出适合生成均值和标准差的特征
        # 假设caan的输出是 [B, N, H2]
        processed_features = self.caan(asset_features)  # [B, N, H2]

        mean = self.mean_layer(processed_features).squeeze(-1)  # [B, N]
        log_std = self.log_std_layer(processed_features).squeeze(-1)  # [B, N]
        log_std = torch.clamp(log_std, min=-20, max=-1)  # 限制范围
        std = torch.exp(log_std)

        # 创建正态分布
        dist = distributions.Normal(mean, std)

        if deterministic:
            scores = dist.mean
        else:
            scores = dist.rsample()  # 使用rsample()以允许梯度回传

        # 计算log_prob
        log_prob = dist.log_prob(scores).sum(dim=-1, keepdim=True)
        scores = scores*stocks_score

        # 计算买卖目标
        top_val, top_indices = torch.topk(scores, k=self.trade_num)

        # 计算买卖比例（使用softmax）
        buy_por = F.softmax(top_val, dim=1)

        # 创建一个与原始分数相同维度的零张量
        actions = torch.zeros_like(scores)

        # # 生成批次索引
        # batch_idx = torch.arange(actions.size(0), device=actions.device).unsqueeze(1)

        # 将buy_por填充到对应的topk索引位置
        actions = actions.scatter(1, top_indices, buy_por)

        return actions, log_prob

class InnerActor_abk(nn.Module):
    """内层Actor：对选中的10支股票再次评分，权重波动限制在外层的20%以内（SAC版本）"""
    def __init__(self, num_pool, num_nodes, max_boundary, trade_num, in_features, hidden_dim, dropout=0.2):
        super(InnerActor_abk, self).__init__()
        self.m = trade_num
        self.max_boundary = max_boundary
        self.num_nodes = num_nodes
        
        # 输入维度+1，因为拼接了prev_weight
        self.attention = nn.MultiheadAttention(
            embed_dim=in_features + 1,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        
        # SAC: MLP网络输出均值和对数标准差
        self.mlp_mean = nn.Sequential(
            nn.Linear(in_features + 1, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.mlp_log_std = nn.Sequential(
            nn.Linear(in_features + 1, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, inner_input, base_weights, top_indices, prev_weight, deterministic=False):
        batch_size = inner_input.shape[0]

        # 1. 提取10支股票的特征、初始权重和【前一时刻权重】
        top_indices_expanded = top_indices.unsqueeze(-1).repeat(1, 1, inner_input.shape[-1])
        selected_features = torch.gather(inner_input, dim=1, index=top_indices_expanded)
        adjusted_weights = torch.gather(base_weights, dim=1, index=top_indices)
        
        # 提取并拼接prev_weight
        selected_prev_weights = torch.gather(prev_weight, dim=1, index=top_indices).unsqueeze(-1)
        combined_features = torch.cat([selected_features, selected_prev_weights], dim=-1)

        # 2. 生成10支股票的评分分布
        attn_output, _ = self.attention(combined_features, combined_features, combined_features)
        
        mean = self.mlp_mean(attn_output).squeeze(-1) # [B, 10]
        log_std = self.mlp_log_std(attn_output).squeeze(-1) # [B, 10]
        log_std = torch.clamp(log_std, min=-20, max=-1)
        std = torch.exp(log_std)
        
        dist = distributions.Normal(mean, std)
        if deterministic:
            scores = dist.mean
        else:
            scores = dist.rsample() # [B, 10]
        log_prob = dist.log_prob(scores).sum(dim=-1, keepdim=True)

        # 3. 筛选最好和最差的股票
        sorted_scores, sorted_indices = torch.sort(scores, dim=1)
        best_indices = sorted_indices[:, -self.m:]
        worst_indices = sorted_indices[:, :self.m]

        # 4. 调整权重
        best_increments = (torch.gather(F.sigmoid(sorted_scores), 1, torch.arange(self.m, device=scores.device).unsqueeze(0).repeat(batch_size,1)) *
                           torch.gather(adjusted_weights, 1, best_indices) * self.max_boundary)
        adjusted_weights = adjusted_weights.scatter_add(dim=1, index=best_indices, src=best_increments)

        worst_decrements = ((1 - torch.gather(F.sigmoid(sorted_scores), 1, torch.arange(self.m, device=scores.device).unsqueeze(0).repeat(batch_size, 1))) *
                            torch.gather(adjusted_weights, 1, worst_indices) * self.max_boundary)
        adjusted_weights = adjusted_weights.scatter_add(dim=1, index=worst_indices, src=-worst_decrements)

        # 5. 确保权重合法性
        adjusted_weights = torch.clamp(adjusted_weights, min=1e-8)
        adjusted_weights = adjusted_weights / adjusted_weights.sum(dim=1, keepdim=True)

        # 6. 生成30维输出动作
        actions = torch.zeros_like(base_weights)
        actions = actions.scatter(dim=1, index=top_indices, src=adjusted_weights)

        return actions, log_prob


class InnerActor(nn.Module):
    """内层Actor：对选中的10支股票再次评分，权重波动限制在外层的20%以内（SAC版本）"""

    def __init__(self, num_pool, num_nodes, max_boundary, trade_num, in_features, hidden_dim, dropout=0.2):
        super(InnerActor, self).__init__()
        self.m = trade_num
        self.max_boundary = max_boundary
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        # # 输入维度+1，因为拼接了prev_weight
        # self.attention = nn.MultiheadAttention(
        #     embed_dim=in_features + 1,
        #     num_heads=1,
        #     dropout=dropout,
        #     batch_first=True
        # )
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=dropout
        )
        # LSTM输出后映射到1维并通过Tanh限制范围
        self.fc_mean = nn.Sequential(
            nn.Linear(hidden_dim+1, hidden_dim),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        # # SAC: MLP网络输出均值和对数标准差
        # self.mlp_mean = nn.Sequential(
        #     nn.Linear(in_features + 1, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        #     nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        #     nn.Linear(hidden_dim, 1),
        #     nn.Tanh()
        # )
        self.mlp_log_std = nn.Sequential(
            nn.Linear(hidden_dim+1, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, inner_input, base_weights, prev_weight, deterministic=False):
        # x: (batch, num_nodes, window_len, in_features)
        batch_size, num_nodes, window_len, in_features = inner_input.shape

        # 重塑为 (batch * num_nodes, window_len, in_features) 以便并行处理所有资产
        inner_input = inner_input.reshape(-1, window_len, in_features)
        prev_weight = prev_weight.unsqueeze(-1)
        # LSTM生成均值：利用序列信息捕捉股票间的关联
        _, (lstm_out, _) = self.lstm(inner_input)  # [B, num_nodes, hidden_dim]
        lstm_out = lstm_out.reshape(batch_size, num_nodes, self.hidden_dim)
        combined_features = torch.cat([lstm_out, prev_weight], dim=-1)
        mean = self.fc_mean(combined_features).squeeze(-1)  # [B, num_nodes]
        log_std = self.mlp_log_std(combined_features).squeeze(-1)
        log_std = torch.clamp(log_std, min=-20, max=-3)
        std = torch.exp(log_std)

        dist = distributions.Normal(mean, std)
        if deterministic:
            scores = dist.mean
        else:
            scores = dist.rsample()  # [B, 10]
        scores = torch.clamp(scores, min=-1.0, max=1.0)  # 严格限制在[-1,1]
        log_prob = dist.log_prob(scores).sum(dim=-1, keepdim=True)

        adjustments = base_weights * scores * self.max_boundary  # [B, num_nodes]

        # 应用调整（初始权重 + 调整量）
        adjusted_weights = base_weights + adjustments  # [B, num_nodes]

        # 4. 确保权重合法性（非负且归一化）
        adjusted_weights = torch.clamp(adjusted_weights, min=0)  # 避免零权重（数值稳定性）
        adjusted_weights = adjusted_weights / adjusted_weights.sum(dim=1, keepdim=True)  # 权重和为1

        # 5. 最终action即为全量调整后的权重
        actions = adjusted_weights

        return actions, log_prob