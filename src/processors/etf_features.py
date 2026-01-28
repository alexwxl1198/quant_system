import sys
import os
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm
import warnings

# 忽略除零警告
warnings.filterwarnings("ignore")

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# ⚠️ 修正路径：不依赖 yaml，直接使用项目相对路径，防止缺少配置文件报错
RAW_ETF_DIR = os.path.join(project_root, "data", "parquet", "etf_daily")
PROCESSED_ETF_DIR = os.path.join(project_root, "data", "processed", "etf")

# 确保输出目录存在
if not os.path.exists(PROCESSED_ETF_DIR):
    os.makedirs(PROCESSED_ETF_DIR)

# --- 指标计算函数 (保持你原有的逻辑) ---

def calculate_rsi(series, period=14):
    """计算 RSI 相对强弱指标"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    # 处理除零异常
    rs = rs.replace([np.inf, -np.inf], 0).fillna(0)
    return 100 - (100 / (1 + rs))

def calculate_macd(series, fast=12, slow=26, signal=9):
    """计算 MACD"""
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist

def process_single_etf(symbol, filename):
    """
    处理单只 ETF：清洗 -> 计算指标 -> 生成标签
    """
    input_path = os.path.join(RAW_ETF_DIR, filename)
    save_path = os.path.join(PROCESSED_ETF_DIR, filename)
    
    # --- 增量跳过逻辑 ---
    if os.path.exists(input_path) and os.path.exists(save_path):
        if os.path.getmtime(save_path) > os.path.getmtime(input_path) + 1:
            return "skipped"
    
    try:
        df = pd.read_parquet(input_path, engine='fastparquet')
        
        # =======================================================
        # 🚑 核心修复：剔除全空列，防止 dropna() 误杀全家
        # =======================================================
        # 1. 剔除明确的干扰列
        cols_to_drop = ['symbol', 'prevclose', '前收盘'] # 常见的包含大量 NaN 的列
        df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True, errors='ignore')
        
        # 2. 如果还有其他全空的列，也删掉
        df.dropna(axis=1, how='all', inplace=True)
        # =======================================================

        # 3. 基础清洗
        df = df[~df.index.duplicated(keep='last')]
        df.sort_index(inplace=True)
        
        if df.empty: return "empty"
        
        # 确保 volume 是数值且 > 0
        if 'volume' in df.columns:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce').fillna(0)
            df = df[df['volume'] > 0]
        
        if len(df) < 60:
            return "too_short"

        # 4. 特征工程 (保持不变)
        df['ma_5'] = df['close'].rolling(window=5).mean()
        df['ma_20'] = df['close'].rolling(window=20).mean()
        df['ma_60'] = df['close'].rolling(window=60).mean()
        
        df['rsi_14'] = calculate_rsi(df['close'], period=14)
        
        macd, signal, hist = calculate_macd(df['close'])
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist
        
        df['volatility_20'] = df['close'].pct_change().rolling(window=20).std() * np.sqrt(252)
        
        std_20 = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['ma_20'] + 2 * std_20
        df['bb_lower'] = df['ma_20'] - 2 * std_20
        
        # 避免除以零
        denom = df['ma_20'].replace(0, np.nan)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / denom

        # 5. 标签生成
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
        df['next_ret_1d'] = df['log_ret'].shift(-1)
        df['next_ret_5d'] = df['log_ret'].rolling(window=5).sum().shift(-5)
        
        # 6. 安全的 Dropna
        # 只剔除特征计算产生的 NaN (前几行)，而不受干扰列影响
        df.dropna(inplace=True)
        
        if df.empty:
            return "empty_after_clean"

        # 7. 保存
        df.to_parquet(save_path, engine='fastparquet', compression='snappy')
        
        return "success"

    except Exception as e:
        # logger.error(f"处理失败 {symbol}: {e}")
        return "error"

def run_feature_engineering():
    logger.info("开始 ETF 特征工程处理...")
    
    if not os.path.exists(RAW_ETF_DIR):
        logger.error(f"找不到原始数据目录: {RAW_ETF_DIR}")
        return

    files = [f for f in os.listdir(RAW_ETF_DIR) if f.endswith('.parquet')]
    logger.info(f"发现 {len(files)} 个待处理文件")
    
    stats = {"success": 0, "skipped": 0, "too_short": 0, "empty": 0, "error": 0}
    
    for filename in tqdm(files, desc="Processing Features"):
        symbol = filename.replace('.parquet', '')
        status = process_single_etf(symbol, filename)
        
        if status == "success":
            stats["success"] += 1
        elif status == "skipped":
            stats["skipped"] += 1 
        elif status == "too_short":
            stats["too_short"] += 1
        elif status == "empty": # empty (原始空) 或 empty_after_clean
            stats["empty"] += 1
        elif status == "empty_after_clean":
            stats["empty"] += 1
        else:
            stats["error"] += 1
            
    logger.success(f"特征工程完成! 统计: {stats}")

if __name__ == "__main__":
    run_feature_engineering()