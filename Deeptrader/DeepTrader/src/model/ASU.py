import math

import torch
import torch.nn as nn


class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,vw->ncwl', (x, A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class GraphConvNet(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=2, order=2):
        super(GraphConvNet, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = nn.functional.dropout(h, self.dropout, training=self.training)
        return h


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

    def forward(self, inputs):
        # inputs: (batch, num_features, num_nodes, window_len)
        part1 = inputs.permute(0, 2, 1, 3)
        part2 = inputs.permute(0, 2, 3, 1)
        part1 = self.bn_w1(self.W1(part1).squeeze(-1))
        part1 = self.bn_w2(self.W2(part1))
        part2 = self.bn_w3(self.W3(part2).squeeze(-1)).permute(0, 2, 1)  #
        S = torch.softmax(self.V(torch.relu(torch.bmm(part1, part2))), dim=-1)
        return S


class SAGCN(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim, window_len,
                 dropout=0.3, kernel_size=2, layers=4, supports=None,
                 spatial_bool=True, addaptiveadj=True, aptinit=None):

        super(SAGCN, self).__init__()
        self.dropout = dropout
        self.layers = layers
        if spatial_bool:
            self.gcn_bool = True
            self.spatialattn_bool = True
        else:
            self.gcn_bool = False
            self.spatialattn_bool = False
        self.addaptiveadj = addaptiveadj

        self.tcns = nn.ModuleList()
        self.gcns = nn.ModuleList()
        self.sans = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.supports = supports

        self.start_conv = nn.Conv1d(in_features, hidden_dim, kernel_size=(1, 1))

        self.bn_start = nn.BatchNorm2d(hidden_dim)

        receptive_field = 1
        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)

        if self.gcn_bool and addaptiveadj:
            if aptinit is None:
                if supports is None:
                    self.supports = []
                self.nodevec = nn.Parameter(torch.randn(num_nodes, 1), requires_grad=True)
                self.supports_len += 1

            else:
                raise NotImplementedError

        additional_scope = kernel_size - 1
        a_s_records = []
        dilation = 1
        for l in range(layers):
            tcn_sequence = nn.Sequential(nn.Conv1d(in_channels=hidden_dim,
                                                   out_channels=hidden_dim,
                                                   kernel_size=(1, kernel_size),
                                                   dilation=dilation),
                                         nn.ReLU(),
                                         nn.Dropout(dropout),
                                         nn.BatchNorm2d(hidden_dim))

            self.tcns.append(tcn_sequence)

            self.residual_convs.append(nn.Conv1d(in_channels=hidden_dim,
                                                 out_channels=hidden_dim,
                                                 kernel_size=(1, 1)))

            self.bns.append(nn.BatchNorm2d(hidden_dim))

            if self.gcn_bool:
                self.gcns.append(GraphConvNet(hidden_dim, hidden_dim, dropout, support_len=self.supports_len))

            dilation *= 2
            a_s_records.append(additional_scope)
            receptive_field += additional_scope
            additional_scope *= 2

        self.receptive_field = receptive_field
        if self.spatialattn_bool:
            for i in range(layers):
                self.sans.append(SpatialAttentionLayer(num_nodes, hidden_dim, receptive_field - a_s_records[i]))
                receptive_field -= a_s_records[i]

    def forward(self, X):
        X = X.permute(0, 3, 1, 2)  # [batch, feature, stocks, length]
        in_len = X.shape[3]
        if in_len < self.receptive_field:
            x = nn.functional.pad(X, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = X
        assert not torch.isnan(x).any()

        x = self.bn_start(self.start_conv(x))
        new_supports = None
        if self.gcn_bool and self.addaptiveadj and self.supports is not None:
            adp_matrix = torch.softmax(torch.relu(torch.mm(self.nodevec, self.nodevec.t())), dim=0)
            new_supports = self.supports + [adp_matrix]

        for i in range(self.layers):
            residual = self.residual_convs[i](x)
            x = self.tcns[i](x)
            if self.gcn_bool and self.supports is not None:
                if self.addaptiveadj:
                    x = self.gcns[i](x, new_supports)
                else:
                    x = self.gcns[i](x, self.supports)

            if self.spatialattn_bool:
                attn_weights = self.sans[i](x)
                x = torch.einsum('bnm, bfml->bfnl', (attn_weights, x))

            x = x + residual[:, :, :, -x.shape[3]:]

            x = self.bns[i](x)

        # (batch, num_nodes, hidden_dim)
        return x.squeeze(-1).permute(0, 2, 1)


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
        X = X.permute(0, 2, 1)
        in_len = X.shape[2]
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


class ASU(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim, window_len,
                 dropout=0.3, kernel_size=2, layers=4, supports=None,
                 spatial_bool=True, addaptiveadj=True, aptinit=None):
        super(ASU, self).__init__()
        self.sagcn = SAGCN(num_nodes, in_features, hidden_dim, window_len, dropout, kernel_size, layers,
                           supports, spatial_bool, addaptiveadj, aptinit)
        self.linear1 = nn.Linear(hidden_dim, 1)

        self.bn1 = nn.BatchNorm1d(num_features=num_nodes)
        self.in1 = nn.InstanceNorm1d(num_features=num_nodes)

        self.lstm = nn.LSTM(input_size=in_features, hidden_size=hidden_dim, )
        self.hidden_dim = hidden_dim

    def forward(self, inputs, mask):
        """
        inputs: [batch, num_stock, window_len, num_features]
        mask: [batch, num_stock]
        outputs: [batch, scores]
        """

        x = self.bn1(self.sagcn(inputs))
        x = self.linear1(x).squeeze(-1)
        score = 1 / ((-x).exp() + 1)
        score[mask] = -math.inf
        return score

if __name__ == "__main__":

    # ------------------------------------------------------
    # 1. 定义输入参数（根据你的股票池数据调整）
    # ------------------------------------------------------
    batch_size = 8  # 批次大小：一次输入8个样本
    num_nodes = 200  # 股票数量：对应你的200支股票
    window_len = 10  # 时间窗口长度：用过去10天的数据预测
    in_features = 5  # 每支股票的特征数：例如[开盘价、最高价、最低价、收盘价、成交量]
    hidden_dim = 64  # 隐藏层维度：模型中间层特征维度
    layers = 2  # 网络层数：简化模型，用2层替代默认的4层（避免训练过慢）
    kernel_size = 2  # TCN卷积核大小
    dropout = 0.2  # dropout概率：防止过拟合
    spatial_bool = True  # 是否启用空间注意力
    addaptiveadj = True  # 是否启用自适应邻接矩阵

    # ------------------------------------------------------
    # 2. 生成模拟输入数据（模拟200支股票的时序特征）
    # ------------------------------------------------------
    # 输入形状：[batch, num_stock, window_len, num_features]
    # 模拟数据：随机生成符合股票特征分布的数值（实际应替换为真实数据）
    inputs = torch.randn(batch_size, num_nodes, window_len, in_features)

    # Mask矩阵：标记哪些股票是有效数据（例如排除停牌股票）
    # 形状：[batch, num_stock]，True表示无效（停牌），False表示有效
    mask = torch.zeros(batch_size, num_nodes, dtype=torch.bool)
    # 随机让5%的股票停牌（模拟真实场景）
    mask = torch.bernoulli(torch.full((batch_size, num_nodes), 0.05)).bool()

    # ------------------------------------------------------
    # 3. 初始化模型（ASU是最终调用的模型）
    # ------------------------------------------------------
    model = ASU(
        num_nodes=num_nodes,
        in_features=in_features,
        hidden_dim=hidden_dim,
        window_len=window_len,
        dropout=dropout,
        kernel_size=kernel_size,
        layers=layers,
        supports=None,  # 若有预定义的邻接矩阵可传入，此处用自适应矩阵
        spatial_bool=spatial_bool,
        addaptiveadj=addaptiveadj,
        aptinit=None
    )

    # 切换模型为评估模式（若训练需用model.train()）
    model.eval()

    # ------------------------------------------------------
    # 4. 前向传播（模型推理）
    # ------------------------------------------------------
    with torch.no_grad():  # 关闭梯度计算，加速推理
        scores = model(inputs, mask)  # 调用ASU的forward方法

    # ------------------------------------------------------
    # 5. 输出结果解读
    # ------------------------------------------------------
    print("=" * 50)
    print(f"输入数据形状：{inputs.shape} → [batch, 股票数量, 时间窗口, 特征数]")
    print(f"Mask矩阵形状：{mask.shape} → [batch, 股票数量]（True表示停牌股票）")
    print(f"输出分数形状：{scores.shape} → [batch, 股票数量]（每支股票的评分）")
    print("=" * 50)
    print("\n第一批样本的股票评分（前5支有效股票）：")
    # 提取第一批样本中有效股票的评分（排除mask为True的停牌股票）
    first_batch_scores = scores[0]
    valid_indices = ~mask[0]  # 有效股票的索引
    valid_scores = first_batch_scores[valid_indices]
    print(valid_scores[:5].numpy())  # 打印前5支有效股票的评分