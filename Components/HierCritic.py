import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class StockAttention(nn.Module):
    """
    简化版股票特征自注意力模块（单头）
    输入形状: (batch, num_stocks, feature_dim)
    输出形状: (batch, num_stocks, feature_dim)
    """

    def __init__(self, feature_dim, dropout=0.1):
        super(StockAttention, self).__init__()
        self.feature_dim = feature_dim

        # 线性变换生成查询、键、值
        self.q_proj = nn.Linear(feature_dim, feature_dim)
        self.k_proj = nn.Linear(feature_dim, feature_dim)
        self.v_proj = nn.Linear(feature_dim, feature_dim)

        # 输出投影层
        self.out_proj = nn.Linear(feature_dim, feature_dim)

        # 层归一化和dropout
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x形状: (batch, num_stocks, feature_dim)
        batch_size, num_stocks, feature_dim = x.size()
        residual = x  # 残差连接

        # 生成查询、键、值
        q = self.q_proj(x)  # (batch, num_stocks, feature_dim)
        k = self.k_proj(x)  # (batch, num_stocks, feature_dim)
        v = self.v_proj(x)  # (batch, num_stocks, feature_dim)

        # 计算注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1))  # (batch, num_stocks, num_stocks)
        attn_scores = attn_scores / (feature_dim ** 0.5)  # 缩放

        # 注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)  # (batch, num_stocks, num_stocks)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力
        attn_output = torch.matmul(attn_weights, v)  # (batch, num_stocks, feature_dim)

        # 输出投影和残差连接
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)

        # 层归一化
        output = self.norm(residual + attn_output)

        return output

class HiddenAttn(nn.Module):
    """
    针对LSTM输出的hn（所有时间步隐藏态）设计注意力模块，完全遵循AlphaStock论文3.2节思想：
    1. 以hn的「最后时间步隐藏态」为查询（Q），捕捉时序特征的最终压缩信息；
    2. 以hn的「所有时间步隐藏态」为键值（K/V），覆盖完整时序信息；
    3. 通过注意力加权融合全局依赖，输出优于单一隐藏态的资产表示。
    """
    def __init__(self, hidden_dim, dropout=0.2):
        super(HiddenAttn, self).__init__()
        # 注意力参数（严格对应论文公式13-14：α_k = w^T·tanh(W1·h_k + W2·h_K)）
        self.w_attn = nn.Parameter(torch.randn(hidden_dim))  # 注意力权重向量
        self.W1 = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 对所有时间步隐藏态h_k的投影
        self.W2 = nn.Parameter(torch.randn(hidden_dim, hidden_dim))  # 对最后时间步隐藏态h_K的投影
        self.dropout = nn.Dropout(dropout)  # 防止过拟合，参考论文实验设置（论文5.1节dropout=0.2）
        self.hidden_dim = hidden_dim

    def forward(self, hn, batch_size, num_nodes):
        """
        输入：
            hn: (window_len, batch*num_nodes, hidden_dim) → LSTM最后一层所有时间步的隐藏态（对应论文3.2节的h_1~h_K）
            batch_size: 批次大小 → 用于重塑维度
            num_nodes: 资产数量 → 用于重塑维度（对应论文中的「股票数量I」）
        输出：
            attn_feat: (batch_size, num_nodes, hidden_dim) → 融合注意力的资产时序表示（对应论文3.2节的r^(i)）
        """
        # -------------------------- Step 2：确定注意力的Q（查询）与K/V（键值） --------------------------
        # Q：最后时间步的隐藏态（论文3.2节的h_K，代表时序特征的最终压缩结果）
        query = hn[:, -1, :]  # (B*N, H) → 取每个资产的最后时间步隐藏态
        query = self.dropout(query)  # 防止过拟合

        # K/V：所有时间步的隐藏态（论文3.2节的h_1~h_K，代表完整的时序信息）
        key = hn  # (B*N, T, H)
        value = hn
        key = self.dropout(key)
        value = self.dropout(value)

        # -------------------------- Step 3：计算注意力权重（论文公式13-14） --------------------------
        # 1. 投影计算：W1·key（对所有h_k投影）、W2·query（对h_K投影）
        # key投影：(B*N, T, H) → (B*N, T, H)
        key_proj = torch.matmul(key, self.W1)
        # query投影：(B*N, H) → (B*N, 1, H)（广播适配时间步维度T）
        query_proj = torch.matmul(query, self.W2).unsqueeze(1)

        # 2. 注意力分数α_k：α_k = w_attn^T · tanh(key_proj + query_proj)（论文公式14）
        # tanh激活：融合key与query的交互信息，避免梯度消失
        tanh_out = torch.tanh(key_proj + query_proj)  # (B*N, T, H)
        # 点积计算分数：(B*N, T, H) · (H,) → (B*N, T)
        alpha = torch.matmul(tanh_out, self.w_attn.unsqueeze(-1)).squeeze(-1)

        # 3. softmax归一化：得到注意力权重（论文公式13：ATT(h_K, h_k) = exp(α_k)/Σexp(α_k)）
        attn_weights = F.softmax(alpha, dim=-1).unsqueeze(-1)  # (B*N, T, 1)

        # -------------------------- Step 4：注意力加权融合（论文公式12） --------------------------
        # 加权求和：value * 注意力权重 → 融合所有时间步的关键信息
        attn_feat = torch.sum(value * attn_weights, dim=1)  # (B*N, H)

        # -------------------------- Step 5：恢复原始维度（适配资产分组） --------------------------
        # 从 (B*N, H) 重塑为 (B, N, H)，与AssetLSTM输出格式一致，便于后续策略网络使用
        attn_feat = attn_feat.reshape(batch_size, num_nodes, self.hidden_dim)

        return attn_feat

class AssetLSTMATTN(nn.Module):
    """处理每个资产时序的LSTM模块"""

    def __init__(self, input_dim, hidden_dim=32, num_layers=1, dropout=0.2):
        super(AssetLSTMATTN, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.hidden_dim = hidden_dim
        self.ATTN = HiddenAttn(hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x):
        # x: (batch, num_nodes, window_len, in_features)
        batch_size, num_nodes, window_len, in_features = x.shape

        # 重塑为 (batch * num_nodes, window_len, in_features) 以便并行处理所有资产
        x = x.reshape(-1, window_len, in_features)

        # LSTM处理
        hn, (_, _) = self.lstm(x)  # hn: ( batch*num_nodes, window_len, hidden_dim)
        # 注意力融合LSTM所有时间步隐藏态，生成资产时序表示
        attn_feat = self.ATTN(hn, batch_size, num_nodes)  # (batch, num_nodes, hidden_dim)
        return attn_feat



class outer_Critic(nn.Module):
    def __init__(self,hidden_dim1,in_features):
        super(outer_Critic, self).__init__()

        self.asset_lstm = AssetLSTMATTN(input_dim=in_features,
                                        hidden_dim=hidden_dim1,
                                        num_layers=2,
                                        dropout=0.2)
        # Q网络的输入维度+1，因为拼接了prev_weight
        self.q = nn.Sequential(
            nn.Linear(hidden_dim1,hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1,1)
        )


    def forward(self, inputs, actions):
        asset_features = self.asset_lstm(inputs) # 输出形状: [batch_size, num_stocks, hidden_dim1]
        q = (self.q(asset_features)*actions.unsqueeze(-1)).sum(dim=1)

        return q

class inner_Critic(nn.Module):
    def __init__(self,hidden_dim1,in_features):
        super(inner_Critic, self).__init__()
        self.hidden_dim = hidden_dim1
        # 输入维度+1，因为拼接了prev_weight
        # self.asset_attn = StockAttention(feature_dim=in_features + 1,
        #                                 dropout=0.2)
        self.q = nn.Sequential(
            nn.Linear(hidden_dim1 + 1,hidden_dim1),
            nn.Linear(hidden_dim1,1)
        )

        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim1,
            num_layers=1,
            batch_first=True,
            dropout=0.2
        )
    def forward(self, inputs, prev_weight, actions, outer_actions):
        batch_size, num_nodes, window_len, in_features = inputs.shape

        # 重塑为 (batch * num_nodes, window_len, in_features) 以便并行处理所有资产
        inner_input = inputs.reshape(-1, window_len, in_features)
        # LSTM生成均值：利用序列信息捕捉股票间的关联
        _, (lstm_out, _) = self.lstm(inner_input)  # [B, num_nodes, hidden_dim]
        lstm_out = lstm_out.reshape(batch_size, num_nodes, self.hidden_dim)
        # 将上一步的动作(prev_weight)作为特征拼接
        prev_weight_expanded = prev_weight.unsqueeze(-1) # [batch_size, num_stocks, 1]
        combined_inputs = torch.cat([lstm_out, prev_weight_expanded], dim=-1) # [batch_size, num_stocks, in_features+1]

        q = (self.q(combined_inputs) * (actions-outer_actions).unsqueeze(-1)).sum(dim=1)

        return q



