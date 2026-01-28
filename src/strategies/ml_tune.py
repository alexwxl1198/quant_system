import sys
import os
import itertools
import pandas as pd
import numpy as np
import xgboost as xgb
from loguru import logger
from tqdm import tqdm

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")

# 🔥 核心修改 1: 必须加载全市场数据，而不是单只
def load_all_data():
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    all_data = []
    logger.info("正在加载全市场数据用于调参...")
    for f in tqdm(files):
        try:
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            # 必须要有 5日收益 (这是我们确定的最佳策略)
            if 'next_ret_5d' in df.columns:
                all_data.append(df)
        except: pass
    
    if not all_data: return None
    full_df = pd.concat(all_data)
    # 按时间排序，防止穿越
    if not isinstance(full_df.index, pd.DatetimeIndex):
        full_df.index = pd.to_datetime(full_df.index)
    full_df.sort_index(inplace=True)
    return full_df

def tune_xgboost():
    df = load_all_data()
    if df is None: return

    # 🔥 核心修改 2: 严格的时间切分 (Train: 2019-2022, Val: 2023)
    # 我们用 2023 年的数据来验证哪个参数最好
    train_mask = (df.index >= "2019-01-01") & (df.index <= "2022-12-31")
    val_mask   = (df.index >= "2023-01-01") & (df.index <= "2023-12-31")
    
    # 🔥 核心修改 3: 目标必须是 next_ret_5d (配合 Hold=5)
    target_col = 'next_ret_5d' 
    
    train_df = df[train_mask].dropna(subset=[target_col])
    val_df   = df[val_mask].dropna(subset=[target_col])
    
    logger.info(f"训练集: {len(train_df)} | 验证集: {len(val_df)}")
    
    # 特征准备
    exclude = ['symbol', 'next_ret_1d', 'next_ret_5d', 'next_ret_10d', 'next_ret_15d', 'log_ret', 
               'target_5d', 'target_10d', 'target_15d', 'open', 'high', 'low', 'close', 'volume', 'amount']
    features = [c for c in train_df.columns if c not in exclude]
    
    X_train, y_train = train_df[features], train_df[target_col]
    X_val, y_val = val_df[features], val_df[target_col]
    
    # --- 参数网格 (精简版，防止跑太久) ---
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6, 8],        # 树深
        'learning_rate': [0.05, 0.1],  # 学习率
        'subsample': [0.8],            # 略微防止过拟合
        'colsample_bytree': [0.8]
    }
    
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    logger.info(f"开始暴力搜索 {len(combinations)} 组参数...")
    
    best_ic = -1.0
    best_params = {}
    
    for i, params in enumerate(combinations):
        model = xgb.XGBRegressor(
            objective='reg:squarederror', n_jobs=-1, random_state=42, **params
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        
        # 计算 IC (Rank IC 更稳健)
        eval_df = pd.DataFrame({'real': y_val, 'pred': preds})
        ic = eval_df.corr(method='spearman').iloc[0, 1]
        
        if ic > best_ic:
            best_ic = ic
            best_params = params
            logger.success(f"🚀 新纪录! IC: {ic:.4f} | Params: {params}")
            
    print("\n" + "="*40)
    print("🏆 最佳 XGBoost 参数")
    print("="*40)
    print(best_params)
    print(f"Best IC: {best_ic}")
    print("="*40)

if __name__ == "__main__":
    tune_xgboost()