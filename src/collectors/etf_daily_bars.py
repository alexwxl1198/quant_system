import sys
import os
import time
import random
import yaml
import akshare as ak
import pandas as pd
from loguru import logger
from tqdm import tqdm  # 进度条库

# --- 1. 环境与配置初始化 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# 配置日志
log_file = os.path.join(project_root, cfg['paths']['logs'], 'daily_bars_collection.log')
logger.add(log_file, rotation="10 MB", encoding="utf-8")

# 定义数据存储子目录 (专门存放日线数据)
DAILY_DATA_DIR = os.path.join(project_root, cfg['paths']['parquet'], 'etf_daily')
if not os.path.exists(DAILY_DATA_DIR):
    os.makedirs(DAILY_DATA_DIR)

def get_single_etf_daily(symbol, name):
    """
    抓取单只 ETF 的全量历史行情
    策略：保守慢速，重试机制
    """
    retry_count = 3
    for i in range(retry_count):
        try:
            # Akshare 接口：新浪财经 ETF 历史行情
            # 接口文档：https://akshare.readthedocs.io/zh_CN/latest/data/fund/fund.html#id20
            df = ak.fund_etf_hist_sina(symbol=symbol)
            
            if df is None or df.empty:
                logger.warning(f"[{symbol}] 数据为空")
                return None
            
            # --- 数据清洗标准动作 ---
            # 1. 重命名为量化标准字段 (OHLCV)
            # 原始列名通常是: date, open, high, low, close, volume
            # Akshare返回已经是英文列名，但为了保险我们强制规范一下
            df.columns = [col.lower() for col in df.columns] 
            
            # 2. 确保日期格式正确
            df['date'] = pd.to_datetime(df['date'])
            
            # 3. 确保数值类型正确 (Float64)
            numeric_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 4. 增加辅助列
            df['symbol'] = symbol
            # 调整列顺序，日期放索引或第一列
            cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
            # 只保留存在的列
            df = df[[c for c in cols if c in df.columns]]
            
            return df

        except Exception as e:
            logger.warning(f"[{symbol}] 第 {i+1} 次抓取失败: {e}")
            time.sleep(random.uniform(2, 5)) # 失败后多睡一会儿
    
    logger.error(f"[{symbol}] {name} 彻底失败，已跳过")
    return None

def run_collection():
    """
    主调度程序
    """
    # 1. 读取 ETF 列表 (Universe)
    universe_path = os.path.join(project_root, cfg['paths']['parquet'], 'etf_universe.parquet')
    if not os.path.exists(universe_path):
        logger.error("未找到 ETF 列表文件，请先运行 etf_universe.py")
        return

    df_universe = pd.read_parquet(universe_path)
    # 假设 symbol 列包含代码，如 sz159915
    tasks = df_universe[['symbol', 'name']].values.tolist()
    
    logger.info(f"开始采集任务，共 {len(tasks)} 只 ETF")
    logger.info(f"存储路径: {DAILY_DATA_DIR}")
    
    # 2. 进度条循环
    pbar = tqdm(tasks, desc="Downloading")
    
    success_count = 0
    skip_count = 0
    
    for symbol, name in pbar:
        # --- 断点续传检查 ---
        save_path = os.path.join(DAILY_DATA_DIR, f"{symbol}.parquet")
        if os.path.exists(save_path):
            # 如果文件存在，且大小正常，跳过 (后期做增量更新时这里逻辑会变)
            skip_count += 1
            pbar.set_postfix({"Skipped": symbol})
            continue

        # --- 执行抓取 ---
        df_daily = get_single_etf_daily(symbol, name)
        
        if df_daily is not None:
            # --- 落盘存储 ---
            # 使用 fastparquet 引擎，压缩算法用 snappy (平衡速度和体积)
            df_daily.to_parquet(save_path, engine='fastparquet', compression='snappy')
            success_count += 1
            
            # --- 关键：反爬虫休眠 ---
            # 随机休眠 1.5 到 3.5 秒
            # 如果你想要极度保守，可以改成 random.uniform(3, 6)
            sleep_time = random.uniform(3, 6)
            time.sleep(sleep_time) 
        
    logger.success(f"采集完成! 成功: {success_count}, 跳过: {skip_count}")

if __name__ == "__main__":
    run_collection()