import pymysql
import csv
import os
from pymysql import OperationalError, ProgrammingError


def export_stock_data_to_csv(connection, stock_code):
    """将单只股票的数据导出为CSV文件"""
    try:
        with connection.cursor(pymysql.cursors.DictCursor) as cursor:  # 使用字典游标
            # 假设股票数据存储在stock_data表中，股票代码字段为stock_code
            query = f'''
            SELECT DATE_FORMAT(STR_TO_DATE(TRADE_DT, '%%Y%%m%%d'), '%%Y-%%m-%%d') as `Date`,
                     S_DQ_OPEN as `Open`,
                     S_DQ_HIGH as High,
                     S_DQ_LOW as Low,
                     S_DQ_CLOSE as `Close`,
                     S_DQ_ADJCLOSE as `Adj Close`,
                     S_DQ_VOLUME as Volume
            FROM ASHAREEODPRICES
            WHERE S_INFO_WINDCODE = %s
            '''
            cursor.execute(query, (stock_code,))  # 使用参数化查询，防止SQL注入

            # 获取查询结果
            records = cursor.fetchall()
            if not records:
                print(f"股票代码 {stock_code} 没有找到数据")
                return False

            # 获取列名
            columns = records[0].keys()

            # 创建输出目录
            if not os.path.exists('Dataset/沪深数据/raw'):
                os.makedirs('Dataset/沪深数据/raw')

            # 写入CSV文件
            filename = f"Dataset/沪深数据/raw/{stock_code}.csv"
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=columns)
                writer.writeheader()  # 写入表头
                writer.writerows(records)  # 写入数据

            print(f"股票代码 {stock_code} 的数据已导出到 {filename}，共 {len(records)} 条记录")
            return True

    except ProgrammingError as e:
        print(f"导出股票 {stock_code} 时SQL错误: {e}")
        return False
    except Exception as e:
        print(f"导出股票 {stock_code} 数据时出错: {e}")
        return False


def main():
    # 数据库连接配置，请根据实际情况修改
    db_config = {
        'host': '10.134.11.229',
        'port' : 3306,
        'database': 'wind',  # 你的数据库名
        'user': 'dig_twx',  # 你的数据库用户名
        'password': 'rT9!kQ2x#ZmP',  # 你的数据库密码
        'charset': 'utf8mb4',  # 字符集，支持中文
        'cursorclass': pymysql.cursors.DictCursor
    }

    connection = None
    try:
        # 建立数据库连接
        connection = pymysql.connect(**db_config)
        print("成功连接到数据库")

        with open('./utils/A股可用股票.txt', 'r') as f:
            stock_codes = f.readlines()
            stock_codes = [s.strip() for s in stock_codes]

        print(f"共获取到 {len(stock_codes)} 个股票代码")

        # 逐个导出股票数据
        for code in stock_codes:
            export_stock_data_to_csv(connection, code)

    except OperationalError as e:
        print(f"数据库连接错误: {e}")
    except Exception as e:
        print(f"程序执行出错: {e}")
    finally:
        # 关闭数据库连接
        if connection and connection.open:
            connection.close()
            print("数据库连接已关闭")


if __name__ == "__main__":
    main()
