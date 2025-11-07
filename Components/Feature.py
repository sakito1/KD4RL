import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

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


class CAAN(nn.Module):
    """论文3.3：Cross-Asset Attention Network（跨资产注意力网络）
    输入：LSTM-HA输出的股票表示r (stock_num, hidden_size2)、价格排名c (stock_num,)
    输出：Winner Score s (stock_num,) —— 表示股票成为“赢家”的概率
    """

    def __init__(self, hidden_dim, dropout_p=0.5):
        """
        Args:
            hidden_dim: 输入资产表示r的维度（即LSTM-HA的输出维度，论文中对应r(i)的维度）
            dropout_p: Dropout丢弃概率（用于防止过拟合，训练时生效）
        """
        super().__init__()
        self.hidden_dim = hidden_dim  # 对应论文中的Dk（Key向量维度）

        # 1. Query/Key/Value投影层（论文公式14）
        self.W_Q = nn.Linear(hidden_dim, hidden_dim)  # W(Q)：r(i) → q(i)
        self.W_K = nn.Linear(hidden_dim, hidden_dim)  # W(K)：r(i) → k(i)
        self.W_V = nn.Linear(hidden_dim, hidden_dim)  # W(V)：r(i) → v(i)

        # 2. Winner Score全连接层（论文公式18）
        self.W_s = nn.Linear(hidden_dim, 1)  # w(s)：a(i) → 线性输出
        self.b_s = nn.Parameter(torch.zeros(1))  # e(s)：偏置项

        # Dropout层（可选，用于正则化）
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, r):
        """
        前向传播：基于自注意力建模资产间相关性，生成Winner Score
        Args:
            r: 资产表示矩阵，shape=(stock_num, hidden_dim)，stock_num为资产总数
        Returns:
            s: Winner Score向量，shape=(stock_num,)
        """
        stock_num = r.size(0)

        # Step 1：生成Query/Key/Value向量（论文公式14）
        q = self.W_Q(r)  # (stock_num, hidden_dim) —— 每个资产的Query
        k = self.W_K(r)  # (stock_num, hidden_dim) —— 每个资产的Key
        v = self.W_V(r)  # (stock_num, hidden_dim) —— 每个资产的Value

        # 可选：Dropout正则化（对投影后向量进行随机丢弃）
        q = self.dropout(q)
        k = self.dropout(k)
        v = self.dropout(v)

        # Step 2：计算资产间原始相关性βij（论文公式15）
        # q与k的点积：shape=(stock_num, stock_num)，其中β[i][j] = q(i)⊤ · k(j)
        beta = torch.matmul(q, k.transpose(1, 2))
        # 缩放：除以√Dk（Dk=hidden_dim），避免点积结果过大
        beta = beta / torch.sqrt(torch.tensor(self.hidden_dim, dtype=torch.float32, device=beta.device))

        # Step 3：注意力权重归一化（论文公式17）
        # Softmax沿j维度（对每个i，归一化所有j的βij）
        attn_weights = F.softmax(beta, dim=1)  # (stock_num, stock_num)
        # 可选：对注意力权重进行Dropout（进一步正则化）
        attn_weights = self.dropout(attn_weights)

        # Step 4：注意力加权融合Value（论文公式16）
        # a(i) = Σj [SATT(q(i),k(j)) · v(j)]，shape=(stock_num, hidden_dim)
        a = torch.matmul(attn_weights, v)

        return a

class LSTMDRL(nn.Module):
    def __init__(self,hidden_dim1,hidden_dim2,in_features,trade_num):
        super(LSTMDRL, self).__init__()

        self.asset_lstm = AssetLSTMATTN(input_dim=in_features,
                                        hidden_dim=hidden_dim1,
                                        num_layers=2,
                                        dropout=0.2)
        self.caan = CAAN(
            hidden_dim=hidden_dim2,
            dropout_p= 0.2
        )
        self.trade_num = trade_num
        self.std = 0.2

    def forward(self, inputs, lam = 1.0):
        """
        前向传播
        inputs: 输入数据列表，每个元素形状为[batch_size, num_stocks, window_size, num_features]
        trade_num: 每个时间步的交易股票数量
        """
        asset_features = self.asset_lstm(inputs) # 输出形状: [batch_size, num_stocks, hidden_dim1]
        score = self.caan(asset_features)
        if self.training:
            # 噪声服从均值为0，标准差为noise_strength的正态分布
            noise = torch.normal(
                mean=0.0,
                std=lam*self.std,
                size=score.shape,
                device=score.device  # 确保噪声与score在同一设备上
            )

            # 添加噪声到分数上
            score = score + noise
        else:
            score = score
        # 计算买卖目标
        top_val, top_indices = torch.topk(score, k=self.trade_num)

        # 计算买卖比例（使用softmax）
        buy_por = F.softmax(top_val, dim=1)
        # 创建一个与原始分数相同维度的零张量
        actions = torch.zeros_like(score)
        # 生成批次索引 [0,1,...,11]，并扩展为 [12,1] 以匹配top_indices的维度
        batch_idx = torch.arange(actions.size(0), device=actions.device).unsqueeze(1)
        # 将buy_por填充到对应的topk索引位置
        actions[batch_idx, top_indices] = buy_por

        return actions, top_indices


class SpatialAttentionLayer(nn.Module):
    def __init__(self, num_nodes, in_features, in_len):
        super(SpatialAttentionLayer, self).__init__()
        self.W1 = nn.Linear(in_len, 1, bias=False)
        self.W2 = nn.Linear(in_features, in_len, bias=False)
        self.W3 = nn.Linear(in_features, 1, bias=False)
        self.V = nn.Linear(num_nodes, num_nodes)

        self.bn_w1 = nn.BatchNorm1d(num_features=num_nodes)
        self.bn_w3 = nn.BatchNorm1d(num_features=num_nodes)
        self.bn_w2 = nn.BatchNorm1d(num_features=num_nodes)

    def forward(self, asset_data):
        # asset_data: (batch, num_features, num_nodes, window_len)
        part1 = asset_data.permute(0, 2, 1, 3)  # (batch, num_nodes, num_features, window_len)
        part2 = asset_data.permute(0, 2, 3, 1)  # (batch, num_nodes, window_len, num_features)
        part1 = self.bn_w1(self.W1(part1).squeeze(-1))
        part1 = self.bn_w2(self.W2(part1))
        part2 = self.bn_w3(self.W3(part2).squeeze(-1)).permute(0, 2, 1)
        S = torch.softmax(self.V(torch.relu(torch.bmm(part1, part2))), dim=-1)
        return S


class TCNwithSpatialAttention(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim, window_len,
                 dropout=0.3, kernel_size=2, layers=4):
        super(TCNwithSpatialAttention, self).__init__()
        self.dropout = dropout
        self.layers = layers
        self.sans = nn.ModuleList()
        self.tcns = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        # 输入特征映射
        self.start_conv = nn.Conv2d(in_features, hidden_dim, kernel_size=(1, 1))
        self.bn_start = nn.BatchNorm2d(hidden_dim)

        # 计算每层的时间维度长度和感受野
        current_window_len = window_len
        dilation = 1

        # 修正：正确计算感受野p
        self.receptive_field = 1  # TCN感受野初始值
        for _ in range(layers):
            self.receptive_field += (kernel_size - 1) * dilation
            dilation *= 2

        # 重置dilation用于层初始化
        dilation = 1
        self.layer_window_lens = [current_window_len]

        for l in range(layers):
            # 时序卷积模块
            tcn_sequence = nn.Sequential(
                nn.Conv2d(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                    kernel_size=(1, kernel_size),
                    dilation=dilation
                ),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm2d(hidden_dim)
            )
            self.tcns.append(tcn_sequence)

            # 残差连接卷积
            self.residual_convs.append(
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 1))
            )
            self.bns.append(nn.BatchNorm2d(hidden_dim))

            # 计算卷积后的时间长度
            conv_output_len = current_window_len - dilation * (kernel_size - 1)
            self.sans.append(
                SpatialAttentionLayer(
                    num_nodes=num_nodes,
                    in_features=hidden_dim,
                    in_len=conv_output_len
                )
            )

            # 更新参数
            dilation *= 2
            current_window_len = conv_output_len
            self.layer_window_lens.append(current_window_len)

    def forward(self, X):
        # X: (batch, num_nodes, window_len, num_features)
        X = X.permute(0, 3, 1, 2)  # (batch, num_features, num_nodes, window_len)
        in_len = X.shape[3]

        # 补齐时间长度以匹配感受野
        if in_len < self.receptive_field:
            pad_length = self.receptive_field - in_len
            x = nn.functional.pad(X, (pad_length, 0, 0, 0))  # 在时间维度左侧补零
        else:
            x = X

        # 初始特征映射
        x = self.bn_start(self.start_conv(x))

        for i in range(self.layers):
            # 计算残差
            residual = self.residual_convs[i](x)

            # 时序卷积
            x = self.tcns[i](x)

            # 应用空间注意力
            attn_weights = self.sans[i](x)
            x = torch.einsum('bnm, bfml->bfnl', (attn_weights, x))

            # 残差连接
            x = x + residual[:, :, :, -x.shape[3]:]
            x = self.bns[i](x)

        # 输出形状: (batch, hidden_dim, num_nodes, time_steps)
        return x


class MarketLSTM(nn.Module):
    """处理市场时间序列的LSTM模块"""

    def __init__(self, input_dim=1, hidden_dim=32, num_layers=1, dropout=0.3):
        super(MarketLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.hidden_dim = hidden_dim

        # 市场特征处理层
        self.market_feature_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        # x: (batch, window_size) -> 需要转换为 (batch, window_size, 1)
        _, (hn, _) = self.lstm(x)  # hn: (num_layers, batch, hidden_dim)
        # 取最后一层的隐状态
        last_hidden = hn[-1, :, :]  # (batch, hidden_dim)

        # 生成市场特征
        market_feature = self.market_feature_proj(last_hidden)  # (batch, hidden_dim)
        return market_feature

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

    def __init__(self, input_dim, hidden_dim=32, num_layers=2, dropout=0.2):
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


class LiteTCN(nn.Module):
    def __init__(self, in_features, hidden_size, num_layers, kernel_size=2, dropout=0.4):
        super(LiteTCN, self).__init__()
        self.num_layers = num_layers
        self.tcns = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        self.start_conv = nn.Conv1d(in_features, hidden_size, kernel_size=1)
        self.end_conv = nn.Conv1d(hidden_size, 1, kernel_size=1)

        receptive_field = 1
        additional_scope = kernel_size - 1
        dilation = 1
        for l in range(num_layers):
            tcn_sequence = nn.Sequential(nn.Conv1d(in_channels=hidden_size,
                                                   out_channels=hidden_size,
                                                   kernel_size=kernel_size,
                                                   dilation=dilation),
                                         nn.BatchNorm1d(hidden_size),
                                         nn.ReLU(),
                                         nn.Dropout(dropout),
                                         )

            self.tcns.append(tcn_sequence)

            self.bns.append(nn.BatchNorm1d(hidden_size))

            dilation *= 2
            receptive_field += additional_scope
            additional_scope *= 2
        self.receptive_field = receptive_field

    def forward(self, X):
        X = X.permute(0, 3, 1, 2)
        in_len = X.shape[3]
        if in_len < self.receptive_field:
            x = nn.functional.pad(X, (self.receptive_field - in_len, 0))
        else:
            x = X

        x = self.start_conv(x)

        for i in range(self.num_layers):
            residual = x
            assert not torch.isnan(x).any()
            x = self.tcns[i](x)
            assert not torch.isnan(x).any()
            x = x + residual[:, :, -x.shape[-1]:]

            x = self.bns[i](x)
        assert not torch.isnan(x).any()
        x = self.end_conv(x)

        return torch.sigmoid(x.squeeze())

# 占位符，下面这个暂时禁用
class FeatureExtract(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim, window_len,
                 lstm_hidden=32, asset_lstm_layers=1,
                 dropout=0.2, kernel_size=2, layers=5):
        super(FeatureExtract, self).__init__()

        self.tcn = LiteTCN(
            in_features=in_features,
            hidden_size=hidden_dim,
            num_layers=layers,
            kernel_size=kernel_size,
            dropout=dropout
        )
