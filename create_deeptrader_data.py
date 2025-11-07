
import os
import numpy as np
import pandas as pd

def str2num(s):
    y, m = s.split('-')
    return int(y) * 12 + int(m) - 1

def num2str(n):
    y = n // 12
    m = n % 12 + 1
    return f'{y}-{m:02d}'

def create_deeptrader_data():
    data_dir = 'D:/研二/KD4RL/Dataset/沪深数据/feature'
    output_dir = 'D:/研二/KD4RL/Deeptrader/DeepTrader/src/data/MY_DATA'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    stock_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    num_stocks = len(stock_files)

    # Load all data into a dictionary of dataframes
    all_data = {}
    for stock_file in stock_files:
        stock_symbol = stock_file.split('.')[0]
        df = pd.read_csv(os.path.join(data_dir, stock_file), index_col='Date', parse_dates=True)
        all_data[stock_symbol] = df

    # Get the union of all dates
    all_dates = sorted(list(set.union(*[set(df.index) for df in all_data.values()])))
    num_days = len(all_dates)

    # Define the features to use
    features = ['close', 'volume', 'ma_20', 'std_20']
    num_features = len(features)

    # Create the numpy arrays
    stocks_data = np.zeros((num_stocks, num_days, num_features))
    ror_data = np.zeros((num_stocks, num_days))

    for i, stock_file in enumerate(stock_files):
        stock_symbol = stock_file.split('.')[0]
        df = all_data[stock_symbol]
        
        # Reindex the dataframe to include all dates
        df = df.reindex(all_dates, fill_value=np.nan)

        stocks_data[i, :, :] = df[features].values
        ror_data[i, :] = df['ret1'].values

    # Handle NaN values
    stocks_data = np.nan_to_num(stocks_data)
    ror_data = np.nan_to_num(ror_data)

    # Create dummy market data and relation matrix
    market_data = np.zeros((num_days, 1))
    relation_matrix = np.eye(num_stocks)

    # Save the numpy arrays
    np.save(os.path.join(output_dir, 'stocks_data.npy'), stocks_data)
    np.save(os.path.join(output_dir, 'ror.npy'), ror_data)
    np.save(os.path.join(output_dir, 'market_data.npy'), market_data)
    np.save(os.path.join(output_dir, 'industry_classification.npy'), relation_matrix)

    print(f'Data created in {output_dir}')
    print(f'stocks_data.npy shape: {stocks_data.shape}')
    print(f'ror.npy shape: {ror_data.shape}')
    print(f'market_data.npy shape: {market_data.shape}')
    print(f'industry_classification.npy shape: {relation_matrix.shape}')

if __name__ == '__main__':
    create_deeptrader_data()
