import sys
import os
import yaml
import pandas as pd
import akshare as ak
from loguru import logger

# 1. 读取配置
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# 2. 配置日志
log_file = os.path.join(cfg['paths']['logs'], 'system.log')
logger.add(log_file, rotation="10 MB")

def main():
    logger.info("开始环境自检...")
    
    # 3. 测试 Akshare 接口 (获取简单的ETF数据)
    logger.info("测试 Akshare 数据连接...")
    try:
        # 获取 ETF 基金列表作为测试
        etf_list = ak.fund_etf_category_sina(symbol="ETF基金")
        logger.success(f"成功获取 ETF 列表，共 {len(etf_list)} 条数据")
        
        # 4. 测试数据写入 (Parquet)
        save_path = os.path.join(cfg['paths']['parquet'], 'test_etf.parquet')
        etf_list.head(100).to_parquet(save_path, engine='fastparquet')
        logger.success(f"成功写入 Parquet 文件: {save_path}")
        
    except Exception as e:
        logger.error(f"环境测试失败: {e}")

if __name__ == "__main__":
    main()