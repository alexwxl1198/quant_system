import sys
import os
import yaml
import itertools
import pandas as pd
import numpy as np
import xgboost as xgb
from loguru import logger
from sklearn.metrics import mean_squared_error

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
READY_DIR = os.path.join(project_root, "data", "ready")

def perform_grid_search(symbol):
    path = os.path.join(READY_DIR, f"{symbol}.parquet")
    if not os.path.exists(path):
        return

    logger.info(f"正在为 {symbol} 进行超参数网格搜索...")
    df = pd.read_parquet(path, engine='fastparquet')
    
    # 特征准备
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'log_ret', 
                    'next_ret_1d', 'next_ret_5d', 'date', 'symbol']
    feature_candidates = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_candidates].select_dtypes(include=[np.number])
    y = df['next_ret_1d']
    
    # 严格切分
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # --- 定义参数网格 ---
    param_grid = {
        'n_estimators': [100, 300, 500],       # 树的数量
        'max_depth': [3, 4, 5, 6],             # 树深
        'learning_rate': [0.01, 0.05, 0.1],    # 学习率
        'subsample': [0.6, 0.8],               # 样本采样率
        'colsample_bytree': [0.6, 0.8]         # 特征采样率
    }
    
    # 生成所有组合
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    logger.info(f"共生成 {len(combinations)} 种参数组合，开始暴力搜索...")
    
    # --- 🚨 修复点：初始化逻辑 ---
    best_abs_ic = 0.0  # 用绝对值来比较优劣
    best_raw_ic = 0.0  # 记录原始 IC (带正负号)
    best_params = {}
    
    # 循环测试
    for i, params in enumerate(combinations):
        # 训练模型
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_jobs=-1,
            random_state=42,
            **params
        )
        
        model.fit(X_train, y_train, verbose=False)
        preds = model.predict(X_test)
        
        # 计算 IC
        eval_df = pd.DataFrame({'real': y_test, 'pred': preds})
        ic = eval_df.corr(method='spearman').iloc[0, 1]
        
        # --- 🚨 修复点：比较逻辑 ---
        # 我们关心的是预测能力的强弱，不管是正相关还是负相关
        current_abs_ic = abs(ic)
        
        # 打印进度 (每10个打印一次)
        if i % 10 == 0:
            logger.info(f"进度 {i}/{len(combinations)} | 当前IC: {ic:.4f}")
            
        # 记录最佳
        if current_abs_ic > best_abs_ic:
            best_abs_ic = current_abs_ic
            best_raw_ic = ic
            best_params = params
            logger.success(f"🔥 发现新高! IC: {ic:.4f} | Params: {params}")

    logger.info("==========================================")
    logger.success(f"搜索完成! 最佳 IC: {best_raw_ic:.4f}")
    logger.success(f"最佳参数: {best_params}")
    logger.info("==========================================")
    
    return best_params


if __name__ == "__main__":
    files = os.listdir(READY_DIR)
    target = "sz159915"
    if files:
        target = files[0].replace('.parquet', '')
        
    perform_grid_search(target)