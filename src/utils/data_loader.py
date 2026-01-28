import os
import sys
import yaml
import pandas as pd
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

# 读取配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

def load_daily_bar(symbol):
    """
    读取指定 ETF 的日线数据
    :param symbol: 代码，如 'sz159915'
    :return: DataFrame (index=date, cols=OHLCV)
    """
    # 构造文件路径
    file_path = os.path.join(project_root, cfg['paths']['parquet'], 'etf_daily', f"{symbol}.parquet")
    
    if not os.path.exists(file_path):
        logger.warning(f"文件不存在: {file_path}")
        return None
    
    try:
        df = pd.read_parquet(file_path, engine='fastparquet')
        
        # 确保日期是索引且排序正确（量化回测的硬性要求）
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        
        df.sort_index(inplace=True)
        return df
        
    except Exception as e:
        logger.error(f"读取数据失败 {symbol}: {e}")
        return None

def get_all_symbols():
    """获取本地已下载的所有 ETF 代码列表"""
    daily_dir = os.path.join(project_root, cfg['paths']['parquet'], 'etf_daily')
    if not os.path.exists(daily_dir):
        return []
    
    files = [f for f in os.listdir(daily_dir) if f.endswith('.parquet')]
    # 去掉 .parquet 后缀
    symbols = [f.replace('.parquet', '') for f in files]
    return symbols

if __name__ == "__main__":
    # 自测代码
    symbols = get_all_symbols()
    if symbols:
        test_symbol = symbols[0]  # 随机取第一个
        print(f"检测到 {len(symbols)} 个数据文件。")
        print(f"正在读取测试: {test_symbol} ...")
        
        df = load_daily_bar(test_symbol)
        if df is not None:
            print("\n数据预览 (Head):")
            print(df.head())
            print("\n数据预览 (Tail):")
            print(df.tail())
            print(f"\n时间跨度: {df.index.min()} 到 {df.index.max()}")
            print(f"总交易日: {len(df)}")
    else:
        print("未找到任何数据文件，请检查 data/parquet/etf_daily/")