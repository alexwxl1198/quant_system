import pandas as pd
import numpy as np
import os
import sys
from tqdm import tqdm
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 路径
READY_DIR = os.path.join(project_root, "data", "ready")

def calculate_market_breadth():
    logger.info("🌍 开始计算全市场情绪指标 (Market Breadth)...")
    
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    if not files:
        logger.error("Ready 目录为空，请先运行 data_fusion")
        return

    # 1. 读取全市场 Close 和 Volume
    # 我们用一个大 DataFrame 来装所有标的的数据
    close_dict = {}
    
    # 抽样读取以加快速度（全量读取可能内存爆炸）
    # 但为了准确计算情绪，最好尽可能多读。这里我们读全部，但只取 close 列
    for f in tqdm(files, desc="Reading Market Data"):
        try:
            symbol = f.replace('.parquet', '')
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            if 'close' in df.columns:
                close_dict[symbol] = df['close']
        except: pass
    
    if not close_dict: return

    # 2. 构造成宽表 (index=date, columns=symbols)
    market_close = pd.DataFrame(close_dict).sort_index()
    
    # 计算日收益率
    market_ret = market_close.pct_change()
    
    # 3. 计算情绪特征 (每日)
    logger.info("⚡ 正在衍生情绪因子...")
    breadth = pd.DataFrame(index=market_close.index)
    
    # A. 上涨家数占比 (Sentiment: Up Ratio)
    # 含义：如果 > 0.8 说明普涨，< 0.1 说明普跌
    breadth['mkt_up_ratio'] = (market_ret > 0).sum(axis=1) / market_ret.count(axis=1)
    
    # B. 市场平均收益 (Sentiment: Avg Return)
    breadth['mkt_avg_ret'] = market_ret.mean(axis=1)
    
    # C. 暴跌家数占比 (Panic: Crash Ratio)
    # 定义暴跌为单日跌幅 > 3%
    breadth['mkt_crash_ratio'] = (market_ret < -0.03).sum(axis=1) / market_ret.count(axis=1)
    
    # ... (前面代码不变)

    # D. 情绪平滑 (Sentiment Trend)
    # 改为 5日均线，让情绪更稳定，减少假突破
    breadth['mkt_up_ratio_5d'] = breadth['mkt_up_ratio'].rolling(5).mean()
    
    # 填充空值
    breadth = breadth.fillna(0)
    
    # 4. 注入回每个文件
    logger.info(f"💉 正在将情绪因子注入 {len(files)} 个标的...")
    
    cols_to_add = list(breadth.columns)
    
    for f in tqdm(files, desc="Injecting"):
        try:
            path = os.path.join(READY_DIR, f)
            df = pd.read_parquet(path)
            
            # 先删掉旧的
            df = df.drop(columns=[c for c in cols_to_add if c in df.columns], errors='ignore')
            
            # Left Join
            df = df.join(breadth)
            
            # 🔥 修复 Warning: 使用 ffill() 替代 fillna(method='ffill')
            df[cols_to_add] = df[cols_to_add].ffill().fillna(0)
            
            df.to_parquet(path)
        except: pass
        
    logger.success("✅ 全市场情绪注入完成 (5日平滑版)！")

if __name__ == "__main__":
    calculate_market_breadth()