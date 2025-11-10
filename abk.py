import os
import pandas as pd
import matplotlib.pyplot as plt

# ==== 配置部分 ====
# 数据目录：如果你有 config.dataset['data_path']，可以换成那个
DATA_DIR = "/home/tongwenxuan/KD4RL/Dataset/沪深数据/feature_abk_abk"          # 改成你的 dataset 路径
OUT_DIR = os.path.join(DATA_DIR, "regime_plots")
os.makedirs(OUT_DIR, exist_ok=True)

START_DATE = pd.to_datetime("2020-01-02")
REGIME_COL = "Regime"
PRICE_COL = "adjopen"
DATE_COL = "Date"

def add_regime_blocks(ax, dates, regime, thr=0.5):
    """
    在已有价格曲线上叠加 regime 色块：
    regime > thr : 红色
    regime < thr : 绿色
    连续区间画成块，而不是一个个点。
    """
    # 确保是 Series
    dates = pd.Series(dates).reset_index(drop=True)
    regime = pd.Series(regime).reset_index(drop=True)

    # 使用当前坐标轴的 y 范围填充全高度色块
    y_min, y_max = ax.get_ylim()

    # 画某种条件下的连续区间
    def draw_blocks(mask, color, alpha=0.12):
        mask = mask.astype(bool)
        start_idx = None
        for i, flag in enumerate(mask):
            if flag and start_idx is None:
                start_idx = i
            elif (not flag) and start_idx is not None:
                # 结束一个区间 [start_idx, i-1]
                ax.axvspan(dates[start_idx], dates[i-1], 
                           facecolor=color, alpha=alpha, linewidth=0)
                start_idx = None
        # 末尾如果还在区间内，收尾
        if start_idx is not None:
            ax.axvspan(dates[start_idx], dates[len(mask) - 1],
                       facecolor=color, alpha=alpha, linewidth=0)

    # regime > 0.5 -> 红色
    draw_blocks(regime > thr, color="red", alpha=0.12)
    # regime < 0.5 -> 绿色
    draw_blocks(regime < thr, color="green", alpha=0.12)

def process_file(csv_path):
    name = os.path.basename(csv_path)
    try:
        df = pd.read_csv(csv_path)

        # 处理日期
        if DATE_COL in df.columns:
            df[DATE_COL] = pd.to_datetime(df[DATE_COL])
            df = df.sort_values(DATE_COL)
            df = df[df[DATE_COL] > START_DATE]
            dates = df[DATE_COL]
        else:
            # 若无 Date 列，尝试用索引
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            df = df[df.index > START_DATE]
            dates = df.index

        if df.empty:
            print(f"[跳过] {name}: 2020-01-02 之后无数据")
            return

        # 检查必要列
        if PRICE_COL not in df.columns or REGIME_COL not in df.columns:
            print(f"[跳过] {name}: 缺少 {PRICE_COL} 或 {REGIME_COL}")
            return

        price = df[PRICE_COL]
        regime = df[REGIME_COL]

        # 绘图
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates, price, linewidth=1.0, label=PRICE_COL, color="black")

        # 添加色块
        add_regime_blocks(ax, dates, regime, thr=0.5)

        ax.set_title(f"{name} adjopen & regime (>{START_DATE.date()})")
        ax.set_xlabel("Date")
        ax.set_ylabel(PRICE_COL)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

        plt.tight_layout()
        out_path = os.path.join(
            OUT_DIR,
            os.path.splitext(name)[0] + "_regime.png"
        )
        plt.savefig(out_path, dpi=200)
        plt.close(fig)

        print(f"[完成] {name} -> {out_path}")
    except Exception as e:
        print(f"[错误] {name}: {e}")

def main():
    for fname in os.listdir(DATA_DIR):
        if not fname.lower().endswith(".csv"):
            continue
        csv_path = os.path.join(DATA_DIR, fname)
        if os.path.isfile(csv_path):
            process_file(csv_path)

if __name__ == "__main__":
    main()
