import sys
import os
import yaml
import akshare as ak
import pandas as pd
from loguru import logger
from datetime import datetime

# --- 1. 环境与配置初始化 ---
# 将项目根目录添加到 python path，以便能引用 config
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取 YAML 配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# 配置日志
log_file = os.path.join(project_root, cfg['paths']['logs'], 'data_collection.log')
logger.add(log_file, rotation="10 MB", encoding="utf-8")

def get_etf_universe():
    """
    获取全市场 ETF 基础信息列表
    """
    logger.info("开始抓取全市场 ETF 列表...")
    
    try:
        # 调用 Akshare 接口：获取所有 ETF 基金
        # 接口说明：http://akshare.readthedocs.io/zh_CN/latest/data/fund/fund.html#id19
        df = ak.fund_etf_category_sina(symbol="ETF基金")
        
        # --- 2. 基础清洗 ---
        # 重命名列名，养成使用英文列名的好习惯（方便后续 parquet/sql 处理）
        # 原始列名通常是：代码, 名称
        df.rename(columns={
            "代码": "symbol",
            "名称": "name"
        }, inplace=True)
        
        # 过滤掉非法的行（如有）
        df = df.dropna(subset=['symbol'])
        
        # 添加更新时间戳
        df['update_time'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        count = len(df)
        logger.success(f"抓取成功，共获取 {count} 只 ETF")
        return df
        
    except Exception as e:
        logger.error(f"抓取 ETF 列表失败: {e}")
        return None

def save_universe(df):
    """
    保存数据到 Parquet 和 CSV (CSV用于人工检查，Parquet用于程序读取)
    """
    if df is None or df.empty:
        logger.warning("数据为空，跳过保存")
        return

    # 构造保存路径
    save_dir_parquet = os.path.join(project_root, cfg['paths']['parquet'])
    save_dir_raw = os.path.join(project_root, cfg['paths']['raw'])
    
    # 1. 存 Parquet (主数据库)
    parquet_path = os.path.join(save_dir_parquet, 'etf_universe.parquet')
    df.to_parquet(parquet_path, engine='fastparquet')
    logger.info(f"已保存 Parquet: {parquet_path}")

    # 2. 存 CSV (备份/人工查看)
    csv_path = os.path.join(save_dir_raw, 'etf_universe.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig') # sig 解决 Excel 中文乱码
    logger.info(f"已保存 CSV: {csv_path}")

if __name__ == "__main__":
    etf_list = get_etf_universe()
    save_universe(etf_list)