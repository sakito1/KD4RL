import torch
import torch.nn as nn
import torch.distributions as distributions

from Baseline.BH.run import buy_and_hold_weights
from Components.Feature import *
# 假设这些模块已经定义
# from your_modules import TCNwithSpatialAttention, AssetLSTMATTN, HiddenAttn
import utils.config as config

class OuterActor(nn.Module):
    """外层Actor：对30支股票打分，选择前10支并确定基础权重"""

    def __init__(self, hidden_dim1,hidden_dim2,in_features,trade_num):
        super(OuterActor, self).__init__()
        self.asset_lstm = AssetLSTMATTN(input_dim=in_features,
                                        hidden_dim=hidden_dim1,
                                        num_layers=2,
                                        dropout=0.2)
        self.caan = CAAN(
            hidden_dim=hidden_dim2,
            dropout_p=0.2
        )
        self.trade_num = trade_num
        self.std = 0.2
        self.lam = 1.0

    def forward(self, outer_input):
        asset_features = self.asset_lstm(outer_input)  # 输出形状: [batch_size, num_stocks, hidden_dim1]
        score = self.caan(asset_features)
        if self.training:
            # 噪声服从均值为0，标准差为noise_strength的正态分布
            noise = torch.normal(
                mean=0.0,
                std=self.lam * self.std,
                size=score.shape,
                device=score.device  # 确保噪声与score在同一设备上
            )

            # 添加噪声到分数上
            score = score + noise
        # 计算买卖目标
        top_val, top_indices = torch.topk(score, k=self.trade_num)

        # 计算买卖比例（使用softmax）
        buy_por = F.softmax(top_val, dim=1)
        # 创建一个与原始分数相同维度的零张量
        actions = torch.zeros_like(score)
        # 生成批次索引 [0,1,...,11]，并扩展为 [12,1] 以匹配top_indices的维度
        batch_idx = torch.arange(actions.size(0), device=actions.device).unsqueeze(1)
        # 将buy_por填充到对应的topk索引位置
        actions = actions.scatter(1, top_indices, buy_por)

        return actions, top_indices


# # 模块计算inner actor决策时间
# class T_window(nn.Module):
#     def __init__(self,window_len):
#         self.window_len=window_len
#
#     def forward(self,x):
#         batch_size,num_nodes,_,in_features = x.shape
#         x_reshaped = x.view(batch_size * num_nodes, self.window_len, in_features)
#         return x_reshaped

# 预测动作，attn，生成score
class InnerActor(nn.Module):
    """内层Actor：对选中的10支股票再次评分，权重波动限制在外层的20%以内"""
    def __init__(self, num_pool, num_nodes, max_boundary, trade_num, in_features, hidden_dim, dropout=0.2):
        super(InnerActor, self).__init__()
        self.m = trade_num
        self.max_boundary = max_boundary
        self.num_nodes = num_nodes
        # 注意力层：保持输出形状与输入一致 (batch, num_stocks, feature_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=in_features,
            num_heads=1,
            dropout=dropout,
            batch_first=True  # 确保batch维度在前
        )

        # MLP网络：处理注意力输出并生成评分
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # 生成[0,1]范围的评分
        )

        self.score_mlp = nn.Sequential(
            nn.Linear(num_nodes+num_pool, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_nodes),
            nn.Sigmoid()  # 生成[0,1]范围的评分
        )

        # 噪声参数（随epoch衰减）
        self.std = 0.1
        self.lam = 1.0

    def forward(self, inner_input, base_weights, top_indices, prev_weight):
        """
        输入：
            inner_input: 所有30支股票的状态 (batch, 30, feature_dim)
            top_indices: 外层选中的10支股票的索引 (batch, 10) → 对应30支中的位置
            base_weights: 外层给出的权重 (batch, 30) → 仅10支有值，其余为0
            epoch: 当前训练轮次
        输出：
            actions: 调整后的权重 (batch, 30) → 仅10支有值，其余为0
        """
        batch_size = inner_input.shape[0]

        # -------------------------- 1. 提取10支股票的特征和初始权重 --------------------------
        # 从30支中提取10支的特征 (batch, 10, feature_dim)
        top_indices_expanded = top_indices.unsqueeze(-1).repeat(1, 1, inner_input.shape[-1])
        selected_features = torch.gather(inner_input, dim=1, index=top_indices_expanded)

        # 从base_weights(batch,30)中提取10支的初始权重 → (batch, 10)
        adjusted_weights = torch.gather(base_weights, dim=1, index=top_indices)  # 关键修改：适配30维输入

        # -------------------------- 2. 生成10支股票的评分 --------------------------
        attn_output, _ = self.attention(selected_features, selected_features, selected_features)
        raw_scores = self.mlp(attn_output).squeeze(-1)  # (batch, 10)

        # 拼接当前评分和前一次权重
        score_input = torch.cat([raw_scores, prev_weight], dim=1)
        # 生成当前评分
        current_scores = self.score_mlp(score_input).squeeze(-1)  # (batch, 1)

        # 训练模式加噪声
        if self.training:
            noise = torch.normal(
                mean=0.0,
                std=self.lam*self.std,
                size=current_scores.shape,
                device=current_scores.device
            )
            current_scores = current_scores + noise


        # -------------------------- 3. 筛选10支中最好和最差的3支 --------------------------
        sorted_scores, sorted_indices = torch.sort(current_scores, dim=1)  # 升序排序
        best_indices = sorted_indices[:, -self.m:]  # 10支中评分前3 → (batch, 3)
        worst_indices = sorted_indices[:, :self.m]  # 10支中评分后3 → (batch, 3)

        # -------------------------- 4. 调整10支股票的权重 --------------------------
        # 增加最好的3支权重（最多增加初始权重的20%）
        best_increments = (
                torch.gather(sorted_scores, 1, torch.arange(self.m, device=current_scores.device).unsqueeze(0).repeat(batch_size,1)) *
                torch.gather(adjusted_weights, 1, best_indices) *
                self.max_boundary
        )
        adjusted_weights = adjusted_weights.scatter_add(dim=1, index=best_indices, src=best_increments)

        # 减少最差的3支权重（最多减少初始权重的20%）
        worst_decrements = (
                (1 - torch.gather(sorted_scores, 1,
                                  torch.arange(self.m, device=current_scores.device).unsqueeze(0).repeat(
                                      batch_size, 1))) *
                torch.gather(adjusted_weights, 1, worst_indices) *
                self.max_boundary
        )
        adjusted_weights = adjusted_weights.scatter_add(dim=1, index=worst_indices, src=-worst_decrements)

        # -------------------------- 5. 确保权重合法性 --------------------------
        adjusted_weights = torch.clamp(adjusted_weights, min=1e-8)  # 防止负权重
        adjusted_weights = adjusted_weights / adjusted_weights.sum(dim=1, keepdim=True)  # 归一化

        # -------------------------- 6. 生成30维输出动作 --------------------------
        actions = torch.zeros_like(base_weights)  # (batch, 30)，初始全为0
        actions = actions.scatter(dim=1, index=top_indices, src=adjusted_weights)  # 仅10支位置赋值

        return actions

