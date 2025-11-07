import pandas as pd
import utils.config as config
import os
from jumpmodels.utils import filter_date_range        # useful helpers
from jumpmodels.jump import JumpModel                 # class of JM & CJM
from jumpmodels.sparse_jump import SparseJumpModel    # class of Sparse JM
from jumpmodels.feature import DataLoader
import matplotlib.pyplot as plt
from jumpmodels.plot import plot_regimes_and_cumret, savefig_plt
plt.rcParams.update({
    "text.usetex": False,  # 禁用 LaTeX 渲染
    "font.family": "sans-serif",  # 使用无衬线字体
    "font.sans-serif": ["SimHei", "Arial", "Helvetica"]  # 可选：添加中文字体支持
})
feature_names = config.dataset["features_name"] + config.dataset["temporals_name"]+config.dataset['labels_name']
save_names = ['Date']+config.dataset["features_name"] + config.dataset["temporals_name"]+config.dataset['labels_name']+['Bull','Bear']
path = '/home/tongwenxuan/KD4RL/jumpmodels/Nas100'
with open('utils/NAS100_pool.txt') as f:
    stocks = [line.strip() for line in f.readlines()]

for stock in stocks:
    save_dir = os.path.join(path, stock)
    # 检查文件夹是否存在
    if not os.path.exists(save_dir):
        # 创建文件夹（exist_ok=True 表示若已存在则不报错）
        os.makedirs(save_dir, exist_ok=True)
        print(f"文件夹创建成功：{save_dir}")
    else:
        print(f"文件夹已存在：{save_dir}")
    data = DataLoader(feature_name=feature_names, root="/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature", ticker=stock, ver="v0").load()
    print("Daily returns stored in `data.ret_ser`:", "-"*50, sep="\n")
    print(data.ret_ser, "-"*50, sep="\n")
    print("Features stored in `data.X`:", "-"*50, sep="\n")
    print(data.X)
    train_end_date = "2019-12-31"
    test_start_date = "2020-01-02"
    # filter dates
    X_train = filter_date_range(data.X, end_date=train_end_date)
    X_test = filter_date_range(data.X, start_date=test_start_date)
    # print time split
    train_start, train_end = X_train.index[[0, -1]]
    test_start, test_end = X_test.index[[0, -1]]
    print("Training starts at:", train_start, "and ends at:", train_end)
    print("Testing starts at:", test_start, "and ends at:", test_end)
    # set the jump penalty
    jump_penalty=50.
    # initlalize the JM instance
    jm = JumpModel(n_components=2, jump_penalty=jump_penalty, cont=True, )
    # call .fit()
    jm.fit(X_train, data.ret_ser, sort_by="cumret")
    print("Scaled Cluster Centroids:", pd.DataFrame(jm.centers_, index=["Bull", "Bear"], columns=X_train.columns), sep="\n" + "-"*50 + "\n")

    ax, ax2 = plot_regimes_and_cumret(jm.labels_, data.ret_ser, n_c=2, start_date=train_start, end_date=train_end, )
    ax.set(title=f"In-Sample Fitted Regimes by the JM (lambda={jump_penalty})")
    savefig_plt(f"{save_dir}/plots/JM_lambd-{jump_penalty}_train.png")

    labels_test_online = jm.predict_proba_online(X_test)
    labels_train_online = jm.predict_proba_online(X_train)
    labels_train_online = labels_train_online.rename(columns={0: "Bull", 1: "Bear"})
    labels_test_online = labels_test_online.rename(columns={0: "Bull", 1: "Bear"})
    # plot and save
    ax, ax2 = plot_regimes_and_cumret(labels_test_online, data.ret_ser, n_c=2, start_date=test_start, end_date=test_end, )
    ax.set(title=f"Out-of-Sample Online Inferred Regimes by the JM (lambda={jump_penalty})")
    savefig_plt(f"{save_dir}/plots/JM_lambd-{jump_penalty}_test_online.png")
    labels = pd.concat([labels_train_online, labels_test_online], axis=0)
    # 方法1：使用 merge，按索引合并（how='outer' 保留所有索引，可改为 'inner' 只保留重叠索引）
    df = pd.read_csv(f"/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature/{stock}.csv", parse_dates=["Date"], index_col="Date")
    df_merge = pd.merge(df, labels, left_index=True, right_index=True, how='left')
    df_merge.to_csv(f"/home/tongwenxuan/KD4RL/Dataset/Nas100数据/feature_abk/{stock}.csv", index=True)
    print(1)

path = '/home/tongwenxuan/KD4RL/jumpmodels/沪深300'
with open('utils/SH_pool.txt') as f:
    stocks = [line.strip() for line in f.readlines()]

for stock in stocks:
    save_dir = os.path.join(path, stock)
    # 检查文件夹是否存在
    if not os.path.exists(save_dir):
        # 创建文件夹（exist_ok=True 表示若已存在则不报错）
        os.makedirs(save_dir, exist_ok=True)
        print(f"文件夹创建成功：{save_dir}")
    else:
        print(f"文件夹已存在：{save_dir}")
    data = DataLoader(feature_name=feature_names, root="/home/tongwenxuan/KD4RL/Dataset/沪深数据/feature", ticker=stock, ver="v0").load()
    print("Daily returns stored in `data.ret_ser`:", "-"*50, sep="\n")
    print(data.ret_ser, "-"*50, sep="\n")
    print("Features stored in `data.X`:", "-"*50, sep="\n")
    print(data.X)
    train_end_date = "2019-12-31"
    test_start_date = "2020-01-02"
    # filter dates
    X_train = filter_date_range(data.X, end_date=train_end_date)
    X_test = filter_date_range(data.X, start_date=test_start_date)
    # print time split
    train_start, train_end = X_train.index[[0, -1]]
    test_start, test_end = X_test.index[[0, -1]]
    print("Training starts at:", train_start, "and ends at:", train_end)
    print("Testing starts at:", test_start, "and ends at:", test_end)
    # set the jump penalty
    jump_penalty=50.
    # initlalize the JM instance
    jm = JumpModel(n_components=2, jump_penalty=jump_penalty, cont=True, )
    # call .fit()
    jm.fit(X_train, data.ret_ser, sort_by="cumret")
    print("Scaled Cluster Centroids:", pd.DataFrame(jm.centers_, index=["Bull", "Bear"], columns=X_train.columns), sep="\n" + "-"*50 + "\n")

    ax, ax2 = plot_regimes_and_cumret(jm.labels_, data.ret_ser, n_c=2, start_date=train_start, end_date=train_end, )
    ax.set(title=f"In-Sample Fitted Regimes by the JM (lambda={jump_penalty})")
    savefig_plt(f"{save_dir}/plots/JM_lambd-{jump_penalty}_train.png")

    labels_test_online = jm.predict_proba_online(X_test)
    labels_train_online = jm.predict_proba_online(X_train)
    labels_train_online = labels_train_online.rename(columns={0: "Bull", 1: "Bear"})
    labels_test_online = labels_test_online.rename(columns={0: "Bull", 1: "Bear"})
    # plot and save
    ax, ax2 = plot_regimes_and_cumret(labels_test_online, data.ret_ser, n_c=2, start_date=test_start, end_date=test_end, )
    ax.set(title=f"Out-of-Sample Online Inferred Regimes by the JM (lambda={jump_penalty})")
    savefig_plt(f"{save_dir}/plots/JM_lambd-{jump_penalty}_test_online.png")
    labels = pd.concat([labels_train_online, labels_test_online], axis=0)
    # 方法1：使用 merge，按索引合并（how='outer' 保留所有索引，可改为 'inner' 只保留重叠索引）
    df = pd.read_csv(f"/home/tongwenxuan/KD4RL/Dataset/沪深数据/feature/{stock}.csv", parse_dates=["Date"], index_col="Date")
    df_merge = pd.merge(df, labels, left_index=True, right_index=True, how='left')
    df_merge.to_csv(f"/home/tongwenxuan/KD4RL/Dataset/沪深数据/feature_abk/{stock}.csv", index=True)
    print(1)