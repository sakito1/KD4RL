from WindPy import w
import pandas as pd

w.start() # 默认命令超时时间为120秒，如需设置超时时间可以加入waitTime参数，例如waitTime=60,即设置命令超时时间为60秒

w.isconnected() # 判断WindPy是否已经登录成功

# with open(r"D:\研二\KD4RL\utils\extracted_stock_codes.txt", "r") as file:
#     lines = file.readlines()
#     stock_codes = [line.strip() for line in lines]
# for stock_code in stock_codes:
#     data = w.wsd(stock_code, "open,high,low,close,volume,adjfactor", "2000-01-01", "2025-10-18", "TradingCalendar=NASDAQ")
#     df = pd.DataFrame(data.Data,columns=data.Times,index=data.Fields).T
#     df.to_csv(f"D:/研二/KD4RL/Dataset/Nas100数据/raw/{stock_code}.csv")
#     print(stock_code)