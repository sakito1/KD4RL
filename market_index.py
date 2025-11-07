# 绘制股票池的牛熊情况，用来判断将市场分开来训练是否可行

from utils.PriceMatrix import Datamatrix_bull
import utils.config as config
import matplotlib.pyplot as plt

with open(config.dataset['stocks_path']) as f:
    stocks = [line.strip() for line in f]

baseline_idx = 0.6
start_train = config.train_start_date
end_train = config.train_end_date
start_test = config.test_start_date
end_test = config.test_end_date

bull = Datamatrix_bull(
    file_paths=config.dataset['data_path'],
    stocks=stocks,
    start_date=start_train,  # buffer
    end_date=end_test
)
# 按行计算平均值（axis=1），生成Series
row_means = bull.mean(axis=1)
# 可给Series命名（可选）
row_means.name = 'average_score'

"""
绘制Series折线图，在baseline_idx水平线处填充颜色（上方红色，下方绿色）

参数:
    series: 索引为Date的Series，值为需要绘制的数据
    title: 图表标题
"""
# 计算大于baseline_idx的比例
total_days = len(row_means)
days_above_05 = sum(row_means > baseline_idx)  # 统计值大于baseline_idx的天数
ratio_above_05 = days_above_05 / total_days if total_days > 0 else 0  # 计算比例

# 打印结果（保留2位小数）
print(f"总天数: {total_days}")
print(f"平均值大于baseline_idx的天数: {days_above_05}")
print(f"大于baseline_idx的比例: {ratio_above_05:.2%}")  # 按百分比显示

# 创建画布和轴
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制折线图
ax.plot(row_means.index, row_means.values, color='none', linewidth=2, label='average_score')

# 绘制baseline_idx水平线
ax.axhline(y=baseline_idx, color='black', linestyle='--', linewidth=1.5, label='baseline (baseline_idx)')

# 填充颜色：baseline_idx以上红色，以下绿色
ax.fill_between(
    row_means.index,
    row_means.values,
    baseline_idx,  # 填充基准线
    where=(row_means.values >= baseline_idx),  # 条件：大于等于baseline_idx的区域
    interpolate=True,
    color='red',
    alpha=0.3,  # 透明度
    label='bull'
)
ax.fill_between(
    row_means.index,
    row_means.values,
    baseline_idx,
    where=(row_means.values < baseline_idx),  # 条件：小于baseline_idx的区域
    interpolate=True,
    color='green',
    alpha=0.3,
    label='bear'
)

# 添加网格线
ax.grid(True, linestyle='--', alpha=0.7)

# 添加图例
ax.legend(loc='best')

# 调整布局
plt.tight_layout()

plt.savefig('/home/tongwenxuan/KD4RL/Dataset/Nas100数据/market_bull.png')