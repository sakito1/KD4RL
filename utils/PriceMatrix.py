import os
import pandas as pd
import numpy as np

# 以下代码获取每个资产的时序，及每个时间步的特征
def process_files(file_paths,stocks,feature_cols,dates):
    # 存储每个资产的数据
    asset_data = {}
    # 存储所有出现的时间点
    prices_name = ['open', 'high', 'low', 'close','adjopen','adjclose']
    # 存储所有资产共有的时间点（交集）
    common_dates = None

    # 遍历每个文件路径
    for stock in stocks:
        stock_path=stock+'.csv'
        # 读取CSV文件
        df = pd.read_csv(os.path.join(file_paths, stock_path),index_col='Date',parse_dates=['Date'])
        # 将日期转换为pandas的日期时间类型
        df.index = pd.to_datetime(df.index)
        asset_data[stock] = df
        # 计算日期交集
        if common_dates is None:
            common_dates = set(df.index)
        else:
            common_dates.intersection_update(df.index)

    # 如果没有共同日期，抛出异常
    if not common_dates:
        raise ValueError("没有找到所有资产共有的日期！")

    # 对共同日期进行排序
    common_dates = sorted(common_dates)
    print(f"找到{len(common_dates)}个所有资产共有的日期")

    # 存储每个资产对齐后的数据
    aligned_data = []
    aligned_prices=[]
    aligned_days=[]
    # 存储id到股票名称的映射
    id_to_stocks = {}
    stocks_to_id={}

    for i, (asset_name, df) in enumerate(asset_data.items()):
        # 将数据按照所有日期进行重新索引
        df = df.reindex(common_dates)

        df_features=df[feature_cols]

        df_price = df[prices_name]

        df_days=df[dates]

        # 将DataFrame转换为numpy数组
        aligned_data.append(df_features.values.T)
        aligned_prices.append(df_price.values.T)
        aligned_days.append(df_days.values.T)

        # 存储id到股票名称的映射
        id_to_stocks[i] = asset_name
        stocks_to_id[asset_name] = i

    # 将所有资产的数据堆叠成一个三维Tensor, 将时间步放在第2维感觉会好一些
    data_tensor = np.stack(aligned_data,  axis=0).transpose(0, 2, 1)
    prices = np.stack(aligned_prices, axis=0).transpose(0, 2, 1)
    days = np.stack(aligned_days, axis=0).transpose(0, 2, 1)
    return data_tensor, None, common_dates, id_to_stocks, stocks_to_id, prices, days

def Datamatrix_adjclose(file_paths,stocks,start_date,end_date):
    price_frames=[]
    for stock in stocks:
        stock_path=stock+'.csv'
        # 读取CSV文件
        df = pd.read_csv(os.path.join(file_paths, stock_path),parse_dates=['Date'], usecols=['Date','adjclose'])
        df = df.rename(columns={'adjclose': stock})
        df.set_index('Date', inplace=True)
        price_frames.append(df)
    # 按日期做外连接，自动对齐
    price_matrix = pd.concat(price_frames, axis=1, join='inner').sort_index()
    if start_date is None and end_date is None:
        return price_matrix.copy()
    return price_matrix.loc[start_date:end_date]

def Datamatrix_adjopen(file_paths,stocks,start_date,end_date):
    price_frames=[]
    for stock in stocks:
        stock_path=stock+'.csv'
        # 读取CSV文件
        df = pd.read_csv(os.path.join(file_paths, stock_path),parse_dates=['Date'], usecols=['Date','adjopen'])
        df = df.rename(columns={'adjopen': stock})
        df.set_index('Date', inplace=True)
        price_frames.append(df)
    # 按日期做外连接，自动对齐
    price_matrix = pd.concat(price_frames, axis=1, join='inner').sort_index()
    if start_date is None and end_date is None:
        return price_matrix.copy()
    return price_matrix.loc[start_date:end_date]

# def Datamatrix_bull(file_paths,stocks,start_date=None,end_date=None):
#     price_frames=[]
#
#     for stock in stocks:
#         stock_path=stock+'.csv'
#         # 读取CSV文件
#         df = pd.read_csv(os.path.join(file_paths, stock_path),parse_dates=['Date'], usecols=['Date','Bull'])
#         df = df.rename(columns={'Bull': stock})
#         df.set_index('Date', inplace=True)
#         price_frames.append(df)
#     # 按日期做外连接，自动对齐
#     price_matrix = pd.concat(price_frames, axis=1, join='inner').sort_index()
#     if start_date is None and end_date is None:
#         return price_matrix.copy()
#     return price_matrix.loc[start_date:end_date]

def Datamatrix_bull(file_paths,stocks,start_date=None,end_date=None):
    price_frames=[]

    for stock in stocks:
        stock_path=stock+'.csv'
        # 读取CSV文件
        df = pd.read_csv(os.path.join(file_paths, stock_path),parse_dates=['Date'], usecols=['Date','Regime'])
        df['Regime'] = 1 - df['Regime']  # 假设 'Bull' 概率是 'Regime' 的补数
        df = df.rename(columns={'Regime': stock})
        df.set_index('Date', inplace=True)
        price_frames.append(df)
    # 按日期做外连接，自动对齐
    price_matrix = pd.concat(price_frames, axis=1, join='inner').sort_index()
    if start_date is None and end_date is None:
        return price_matrix.copy()
    return price_matrix.loc[start_date:end_date]

