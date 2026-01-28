import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
from tqdm import tqdm
from loguru import logger
import itertools

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")

# ==========================================
# 🎯 战略参数搜索空间
# ==========================================
# 1. 持仓周期 (交易日): 5天(周轮动), 10天(双周), 15天(三周)
HOLD_PERIODS = [5, 10, 15]   

# 2. 交易参数
GRID_PARAMS = {
    'top_k': [1, 2],         # 持仓只数
    'threshold': [0.01, 0.02, 0.03, 0.04, 0.05] # 开仓门槛
}

# 3. 费率设置 (ETF 万一免五)
COMMISSION = 0.0001
SLIPPAGE = 0.0002
MIN_COMM = 0.0

def load_data():
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    all_data = []
    for f in tqdm(files, desc="Loading Data"):
        try:
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            
            # 🔥 核心修复：手动补全 symbol 列
            if 'symbol' not in df.columns:
                df['symbol'] = f.replace('.parquet', '')
                
            # 必须要有 close 才能计算多周期收益
            if 'close' in df.columns: 
                all_data.append(df)
        except: pass
    if not all_data: return None
    full_df = pd.concat(all_data)
    if not isinstance(full_df.index, pd.DatetimeIndex):
        full_df.index = pd.to_datetime(full_df.index)
    full_df.sort_index(inplace=True)
    return full_df

def prepare_target(df, days):
    """
    动态生成 N 日收益率作为训练目标
    """
    df = df.copy()
    # 按照 symbol 分组计算
    df[f'target_{days}d'] = df.groupby('symbol')['close'].transform(lambda x: x.shift(-days) / x - 1)
    return df

def quick_backtest(test_df, model, feature_cols, hold_days, top_k, threshold):
    """回测内核"""
    # 1. 预测
    df = test_df.copy()
    df['pred_score'] = model.predict(df[feature_cols])
    
    capital = 100000.0
    daily_groups = df.groupby(level=0)
    dates = sorted(list(daily_groups.groups.keys()))
    
    current_picks = None
    trade_count = 0
    target_col = f'target_{hold_days}d'
    
    for i, date in enumerate(dates):
        # 按 hold_days 步长调仓
        if i % hold_days == 0:
            # A. 结算
            if current_picks is not None:
                avg_ret = current_picks[target_col].mean()
                
                # 成本计算 (万一免五)
                pos_val = capital / top_k
                comm = pos_val * COMMISSION
                slip = pos_val * SLIPPAGE
                cost = (comm + slip) * top_k * 2
                
                capital = capital * (1 + avg_ret) - cost
            
            # B. 开仓
            todays_data = daily_groups.get_group(date)
            valid_data = todays_data.dropna(subset=[target_col])
            
            if valid_data.empty:
                current_picks = None
                continue

            candidates = valid_data.sort_values('pred_score', ascending=False).head(top_k)
            
            if not candidates.empty and candidates['pred_score'].mean() > threshold:
                current_picks = candidates[[target_col]]
                trade_count += 1
            else:
                current_picks = None
                
    return capital, trade_count

def run_optimization():
    # 1. 加载原始数据
    raw_df = load_data()
    if raw_df is None: return

    results = []

    # 🚀 第一层循环：持仓周期
    for days in HOLD_PERIODS:
        logger.info(f"⏳ 正在评估 {days} 日持仓策略...")
        
        # 1.1 动态生成目标列
        df_with_target = prepare_target(raw_df, days)
        target_col = f'target_{days}d'
        
        # 1.2 切分
        train_mask = (df_with_target.index >= "2019-01-01") & (df_with_target.index <= "2022-12-31")
        test_mask  = (df_with_target.index >= "2023-01-01") & (df_with_target.index <= "2025-01-01")
        
        train_df = df_with_target[train_mask].dropna(subset=[target_col])
        test_df  = df_with_target[test_mask].dropna(subset=[target_col])
        
        # 1.3 训练模型
        # 这里直接使用你在 ml_tune.py 里跑出来的【最佳模型参数】
        # Best Params: {'n_estimators': 100, 'max_depth': 8, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8}
        
        exclude = ['symbol', 'log_ret', 'open', 'high', 'low', 'close', 'volume', 'amount'] 
        features = [c for c in train_df.columns if c not in exclude and not c.startswith('target_') and not c.startswith('next_ret_')]
        
        model = xgb.XGBRegressor(
            n_estimators=100, 
            max_depth=8,         # <--- 使用调参结果
            learning_rate=0.05,  # <--- 使用调参结果
            subsample=0.8, 
            colsample_bytree=0.8,
            n_jobs=-1, 
            random_state=42
        )
        model.fit(train_df[features], train_df[target_col])
        
        # 🚀 第二层循环：交易参数
        keys, values = zip(*GRID_PARAMS.items())
        combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
        
        for params in tqdm(combinations, desc=f"Testing {days}-Day Params"):
            final_cap, trades = quick_backtest(
                test_df, model, features,
                hold_days=days,
                top_k=params['top_k'],
                threshold=params['threshold']
            )
            
            ret_pct = (final_cap - 100000) / 100000
            
            res = params.copy()
            res['Hold_Days'] = days
            res['Total_Return'] = float(f"{ret_pct*100:.2f}")
            res['Trades'] = trades
            results.append(res)

    # 输出结果
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values('Total_Return', ascending=False)
    
    print("\n" + "="*60)
    print("🏆 战略参数排行榜")
    print("="*60)
    print(res_df.head(20).to_string(index=False))
    print("="*60)
    
    best = res_df.iloc[0]
    logger.success(f"👑 冠军组合: 持仓 {int(best['Hold_Days'])} 天 | Top {int(best['top_k'])} | 阈值 {best['threshold']} | 收益 {best['Total_Return']}%")

if __name__ == "__main__":
    run_optimization()