
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体，避免图表中文乱码
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# ---------------------- 1. 读取数据 ----------------------
# 读取 CSV 文件
df = pd.read_csv('/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature_abk_abk/MCHP.O.csv')
df['Regime'] = 1-df['Regime']
df.to_csv('/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature_abk_abk/MCHP.O.csv')
# 查看数据的前几行和列名，确保数据读取正确
print("数据前5行：")
print(df.head())
print("\n列名：")
print(df.columns.tolist())

# 检查是否存在 adjopen 和 regime 列
if "adjopen" not in df.columns or "Regime" not in df.columns:
    raise ValueError("CSV 文件中缺少 'adjopen' 或 'regime' 列，请检查数据！")

# ---------------------- 2. 数据预处理 ----------------------
# 确保 regime 列是数值类型
df["Regime"] = pd.to_numeric(df["Regime"], errors="coerce")
# 删除 regime 为空的行（避免绘图时出错）
df.dropna(subset=["adjopen", "Regime"], inplace=True)

# 创建时间索引（如果 CSV 中有日期列，可以用日期作为索引，这里用默认行索引作为时间轴）
df.reset_index(drop=True, inplace=True)  # 重置索引，确保索引连续

# ---------------------- 3. 绘制分块区间图 ----------------------
plt.figure(figsize=(14, 7))  # 设置图表大小

# 绘制 adjopen 时间序列曲线（黑色实线，透明度0.8）
plt.plot(
    df.index, df["adjopen"], color="black", linewidth=1.5, alpha=0.8, label="adjopen"
)

# ---------------------- 4. 填充不同颜色的区间 ----------------------
# 方法：找到 regime > 0.5 和 regime < 0.5 的连续区间，分别填充红、绿色
n = len(df)
i = 0

while i < n:
    # 找到当前区间的起始索引
    start = i

    # 判断当前区间的 regime 类型（>0.5 或 <0.5）
    if df.loc[i, "Regime"] > 0.5:
        color = "red"
        label = "regime > 0.5" if start == 0 else ""  # 只在第一个区间添加图例
        # 向后延伸，找到连续的 regime > 0.5 的结束索引
        while i < n and df.loc[i, "Regime"] > 0.5:
            i += 1
    elif df.loc[i, "Regime"] < 0.5:
        color = "green"
        label = "regime < 0.5" if start == 0 else ""  # 只在第一个区间添加图例
        # 向后延伸，找到连续的 regime < 0.5 的结束索引
        while i < n and df.loc[i, "Regime"] < 0.5:
            i += 1
    else:
        # 跳过 regime == 0.5 的行（如果有的话）
        i += 1
        continue

    # 填充当前区间（alpha 控制透明度，0.3 表示半透明）
    plt.axvspan(
        xmin=start, xmax=i - 1, color=color, alpha=0.3, label=label
    )

# ---------------------- 5. 图表美化 ----------------------
plt.title("adjopen 时间序列与 regime 分块区间", fontsize=15)
plt.xlabel("时间索引", fontsize=12)
plt.ylabel("adjopen 价格", fontsize=12)
plt.legend(loc="best", fontsize=10)  # 显示图例
plt.grid(True, alpha=0.3)  # 添加网格线
plt.tight_layout()  # 调整布局，避免标签被截断

# ---------------------- 6. 显示图表 ----------------------
plt.show()

import glob
import pandas as pd
import os
# 1. 定义文件夹路径和文件模式
folder_path = '/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature_abk_abk'
# 使用 glob 查找所有 .csv 文件，返回一个包含完整路径的列表
csv_files = glob.glob(os.path.join(folder_path, '*.csv'))
df = pd.read_csv('/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature_abk_abk/MCHP.O.csv')
# # 2. 初始化列表
# all_dataframes = []
#
# # 3. 遍历找到的CSV文件路径
# for file_path in csv_files:
#     print(f"正在读取文件: {file_path}")
#     try:
#         df = pd.read_csv(file_path)
#         df['source_file'] = os.path.basename(file_path) # 添加来源文件名
#     except Exception as e:
#         print(f"读取文件 {file_path} 时出错: {e}")

