import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
from loguru import logger
import matplotlib.pyplot as plt

# --- 1. 环境与路径配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 定义路径
READY_DIR = os.path.join(project_root, "data", "ready")
PRED_DIR = os.path.join(project_root, "data", "predictions")
MODEL_DIR = os.path.join(project_root, "models") # 新增模型保存路径

# 确保目录存在
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def train_xgb_model(target):
    """
    训练单个标的的 XGBoost 模型
    :param target: 标的代码 (如 sz159915)
    :return: Boolean (成功/失败)
    """
    file_path = os.path.join(READY_DIR, f"{target}.parquet")
    
    # 1. 检查数据
    if not os.path.exists(file_path):
        logger.error(f"❌ 找不到数据: {file_path}")
        return False

    try:
        df = pd.read_parquet(file_path, engine='fastparquet')
        
        # 简单清洗
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        if df.empty:
            logger.warning(f"⚠️ 数据为空，跳过: {target}")
            return False

        # 2. 准备特征与标签
        # 排除非特征列
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                        'log_ret', 'next_ret_1d', 'next_ret_5d', 'date', 'symbol']
        
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # 确保只包含数值列
        X = df[feature_cols].select_dtypes(include=[np.number])
        y = df['next_ret_1d'] # 预测未来1天收益率

        # 3. 时间序列切分 (Time Series Split)
        # 前 80% 训练，后 20% 测试 (用于生成预测文件供回测，实盘模型建议用全量数据)
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # 4. 初始化模型 (使用之前网格搜索的最佳参数)
        # 注意：这里我们使用全量数据重新 fit 一个最终模型用于实盘，
        # 或者保留 split 用于生成回测数据。
        # 为了实盘效果最好，通常建议用 Full Train，但为了保持逻辑简单，
        # 这里演示标准流程：并在最后保存模型。
        
        model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=100,       # 最佳参数
            learning_rate=0.01,     # 最佳参数
            max_depth=4,            # 最佳参数
            subsample=0.8,          # 最佳参数
            colsample_bytree=0.6,   # 最佳参数
            random_state=42,
            n_jobs=1 # 批量训练时设为1，防止多进程冲突导致死锁
        )
        
        # 5. 训练 (不使用早停，强制跑满以获得最佳 IC 表现)
        # 这里我们用 X_train 训练，实际生产环境建议用 pd.concat([X_train, X_test]) 全量训练
        model.fit(X_train, y_train, verbose=False)
        
        # 6. 生成预测 (用于回测)
        # 对测试集进行预测
        y_pred = model.predict(X_test)
        
        # 计算 IC (Information Coefficient)
        df_test = df.iloc[split_idx:].copy()
        df_test['pred'] = y_pred
        df_test['real'] = y_test
        ic = df_test[['pred', 'real']].corr().iloc[0, 1]
        
        # logger.info(f"训练完成 {target}: IC = {ic:.4f}")

        # 7. 保存结果
        
        # A. 保存预测文件 (供 ml_backtest.py 使用)
        output_path = os.path.join(PRED_DIR, f"{target}_pred.parquet")
        df_test.to_parquet(output_path, engine='fastparquet')
        
        # B. 保存模型文件 (供 inference.py 使用) 👈 关键！
        model_save_path = os.path.join(MODEL_DIR, f"{target}_xgb.json")
        model.save_model(model_save_path)
        
        return True

    except Exception as e:
        logger.error(f"❌ 训练异常 {target}: {e}")
        return False

if __name__ == "__main__":
    # 手动测试单个标的
    target = "sz159915"
    logger.info(f"👉 手动测试训练: {target}")
    train_xgb_model(target)