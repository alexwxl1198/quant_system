import pandas as pd
import numpy as np
import xgboost as xgb
import os
import sys
import joblib
from loguru import logger

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 路径配置
READY_DIR = os.path.join(project_root, "data", "ready")
MODEL_DIR = os.path.join(project_root, "models")
ANALYSIS_DIR = os.path.join(project_root, "backtest", "analysis")
TRASH_FILE = os.path.join(ANALYSIS_DIR, "trash_features.txt")

if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)

def load_data():
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    if not files:
        logger.error("❌ 没有找到训练数据")
        return None
    
    all_data = []
    for f in files:
        try:
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            if 'next_ret_5d' in df.columns:
                all_data.append(df)
        except: pass
        
    if not all_data: return None
    full_df = pd.concat(all_data)
    if not isinstance(full_df.index, pd.DatetimeIndex):
        full_df.index = pd.to_datetime(full_df.index)
    full_df.sort_index(inplace=True)
    return full_df

def load_trash_features():
    """读取建议剔除的垃圾特征列表"""
    if not os.path.exists(TRASH_FILE):
        return []
    try:
        with open(TRASH_FILE, 'r') as f:
            trash = [line.strip() for line in f.readlines() if line.strip()]
        logger.info(f"🗑️ 已加载垃圾特征黑名单: {len(trash)} 个")
        return trash
    except:
        return []

def run_batch_training():
    logger.info("🏋️ 启动生产级模型训练 (Target: 5日收益)...")
    
    df = load_data()
    if df is None: return

    # 1. 准备数据
    valid_data = df.dropna(subset=['next_ret_5d'])
    
    # 2. 特征筛选
    # A. 基础排除 (原始价格等)
    base_exclude = ['symbol', 'next_ret_1d', 'next_ret_5d', 'next_ret_10d', 'next_ret_15d', 
                    'log_ret', 'open', 'high', 'low', 'close', 'volume', 'amount']
    
    # B. 动态排除 (垃圾特征)
    trash_features = load_trash_features()
    
    # C. 生成最终特征列表
    features = [c for c in valid_data.columns 
                if c not in base_exclude 
                and c not in trash_features  # <--- 关键：剔除垃圾
                and not c.startswith('target_')]
    
    logger.info(f"📚 训练样本: {len(valid_data)} | 特征维度: {len(features)} (已剔除 {len(trash_features)} 个噪音)")
    
    # 3. 配置冠军参数
    params = {
        'objective': 'reg:squarederror',
        'n_estimators': 100,
        'max_depth': 8,           
        'learning_rate': 0.05,    
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_jobs': -1,
        'random_state': 42
    }
    
    # 4. 训练模型
    model = xgb.XGBRegressor(**params)
    model.fit(valid_data[features], valid_data['next_ret_5d'])
    
    # 5. 保存模型与特征列表
    model_path = os.path.join(MODEL_DIR, "production_model_5d.pkl")
    joblib.dump(model, model_path)
    
    feature_path = os.path.join(MODEL_DIR, "features_5d.pkl")
    joblib.dump(features, feature_path)
    
    logger.success(f"🏆 瘦身后的生产模型已保存: {model_path}")

if __name__ == "__main__":
    run_batch_training()