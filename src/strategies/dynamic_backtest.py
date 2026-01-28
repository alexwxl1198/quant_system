import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
from tqdm import tqdm
from loguru import logger
from dateutil.relativedelta import relativedelta

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")
ANALYSIS_DIR = os.path.join(project_root, "backtest", "analysis")
TRASH_FILE = os.path.join(ANALYSIS_DIR, "trash_features.txt")
RESULTS_DIR = os.path.join(project_root, "backtest", "results")
if not os.path.exists(RESULTS_DIR): os.makedirs(RESULTS_DIR)

# ==========================================
# 🔥 策略参数 (Top 1 狙击模式)
# ==========================================
HOLD_DAYS = 5
RETRAIN_MONTHS = 1    # 每月重训
THRESHOLD = 0.01      # 门槛 1%
FEES = 0.0003         # 单边万三

# --- 仓位管理 ---
POSITION_COUNT = 1    # 🔥 只持仓 1 只 (全仓)
MAX_CORRELATION = 0.95 # (备用) 如果未来改成多持仓，用于去重
CORR_WINDOW = 30      # 计算相关性的窗口

def load_trash():
    if os.path.exists(TRASH_FILE):
        with open(TRASH_FILE, 'r') as f:
            return [line.strip() for line in f.readlines() if line.strip()]
    return []

class PortfolioManager:
    def __init__(self, full_df):
        self.full_df = full_df
        
    def get_selection(self, candidates, current_date, top_k=1):
        """
        选股核心逻辑：
        1. 如果 top_k=1，直接返回分数最高的。
        2. 如果 top_k>1，会进行相关性去重。
        """
        # 如果只需要选 1 个，且不需要去重，直接返回第一名
        if top_k == 1:
            return candidates.head(1)
            
        # --- 下面是多持仓时的去重逻辑 (保留以备不时之需) ---
        selected = []
        
        # 准备历史数据计算相关性
        start_dt = current_date - pd.Timedelta(days=CORR_WINDOW * 2) 
        symbols = candidates['symbol'].tolist()
        history = self.full_df[
            (self.full_df['symbol'].isin(symbols)) & 
            (self.full_df.index >= start_dt) & 
            (self.full_df.index < current_date)
        ]
        
        if history.empty:
            return candidates.head(top_k) 
            
        price_matrix = history.pivot_table(index=history.index, columns='symbol', values='close')
        price_matrix = price_matrix.tail(CORR_WINDOW)
        
        # 🔥 优化点：修复 Pandas 警告，指定 fill_method=None
        ret_matrix = price_matrix.pct_change(fill_method=None).dropna()
        
        for _, row in candidates.iterrows():
            if len(selected) >= top_k: break
            
            symbol = row['symbol']
            if not selected:
                selected.append(row)
                continue
                
            is_correlated = False
            if symbol in ret_matrix.columns:
                vec_a = ret_matrix[symbol]
                for picked in selected:
                    picked_sym = picked['symbol']
                    if picked_sym in ret_matrix.columns:
                        vec_b = ret_matrix[picked_sym]
                        if len(vec_a) > 5 and vec_a.corr(vec_b) > MAX_CORRELATION:
                            is_correlated = True
                            break
            
            if not is_correlated:
                selected.append(row)
                
        return pd.DataFrame(selected)

def run_dynamic_backtest():
    logger.info(f"🔄 启动动态回测 (Top {POSITION_COUNT}, Threshold {THRESHOLD})...")
    
    # 1. 加载全量数据
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    all_data = []
    
    for f in tqdm(files, desc="Loading Data"):
        try:
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            if 'close' in df.columns:
                # 🔥 必须加这一行，否则后面会报 KeyError: 'symbol'
                df['symbol'] = f.replace('.parquet', '')
                
                df[f'target_{HOLD_DAYS}d'] = df['close'].shift(-HOLD_DAYS) / df['close'] - 1
                
                # 预计算趋势
                ma20 = df['close'].rolling(20).mean()
                df['is_uptrend'] = df['close'] > ma20
                
                all_data.append(df)
        except: pass
    
    if not all_data: return
    full_df = pd.concat(all_data)
    full_df.index = pd.to_datetime(full_df.index)
    full_df.sort_index(inplace=True)
    
    # 初始化组合管理器
    pm = PortfolioManager(full_df)
    
    # 2. 准备特征
    exclude = ['symbol', 'log_ret', 'open', 'high', 'low', 'close', 'volume', 'amount', 'is_uptrend']
    trash = load_trash()
    features = [c for c in full_df.columns if c not in exclude and c not in trash 
                and not c.startswith('target_') and not c.startswith('next_ret')]
    
    logger.info(f"特征数: {len(features)} | 剔除垃圾特征: {len(trash)}")

    # 3. 设置回测时间轴
    start_date = pd.Timestamp("2023-01-01")
    end_date = pd.Timestamp("2025-01-01")
    current_date = start_date
    capital = 1.0
    history = []
    
    # 4. 滚动训练循环
    while current_date < end_date:
        next_date = current_date + relativedelta(months=RETRAIN_MONTHS)
        if next_date > end_date: next_date = end_date
        
        # A. 动态划分训练集
        train_df = full_df[full_df.index < current_date].dropna(subset=[f'target_{HOLD_DAYS}d'])
        test_df = full_df[(full_df.index >= current_date) & (full_df.index < next_date)].dropna(subset=[f'target_{HOLD_DAYS}d'])
        
        if test_df.empty:
            current_date = next_date
            continue
            
        # B. 训练模型 (全核运行 n_jobs=-1)
        model = xgb.XGBRegressor(
            n_estimators=100, max_depth=8, learning_rate=0.05, 
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42
        )
        model.fit(train_df[features], train_df[f'target_{HOLD_DAYS}d'])
        
        # C. 预测
        test_df['score'] = model.predict(test_df[features])
        
        # D. 模拟交易
        daily_groups = test_df.groupby(level=0)
        dates = sorted(list(daily_groups.groups.keys()))
        
        current_picks = []
        
        for i, date in enumerate(dates):
            # 调仓日
            is_rebalance_day = (i % HOLD_DAYS == 0)
            
            if is_rebalance_day:
                # 1. 结算
                period_ret = 0.0
                if current_picks:
                    for pick in current_picks:
                        weight = 1.0 / POSITION_COUNT
                        r = pick[f'target_{HOLD_DAYS}d']
                        period_ret += weight * (r - FEES * 2)
                capital = capital * (1 + period_ret)
                
                # 2. 选股
                todays = daily_groups.get_group(date).sort_values('score', ascending=False)
                
                # 筛选: 趋势向上 + 分数达标
                candidates = todays[
                    (todays['is_uptrend'] == True) & 
                    (todays['score'] > THRESHOLD)
                ]
                
                if not candidates.empty:
                    # 使用 PortfolioManager 选出 Top 1
                    # 虽然这里是Top1，但保留这个结构方便未来扩展
                    final_df = pm.get_selection(candidates, date, top_k=POSITION_COUNT)
                    current_picks = [row for _, row in final_df.iterrows()]
                    
                    sym_str = ",".join([p['symbol'] for p in current_picks])
                    history.append({'date': date, 'capital': capital, 'action': "BUY", 'symbols': sym_str})
                else:
                    current_picks = []
                    history.append({'date': date, 'capital': capital, 'action': "EMPTY", 'symbols': "CASH"})
            else:
                history.append({'date': date, 'capital': capital, 'action': "HOLD", 'symbols': "SAME"})
        
        logger.info(f"📅 {current_date.date()} 结算 | 净值: {capital:.4f}")
        current_date = next_date

    # 5. 生成报告
    df_res = pd.DataFrame(history).set_index('date')
    if df_res.empty: return

    df_res['year'] = df_res.index.year
    
    print("\n" + "="*50)
    print("🔄 动态回测战报 (Top 1 狙击版)")
    print("="*50)
    
    for year, group in df_res.groupby('year'):
        prev = df_res[df_res['year'] < year]
        start_cap = prev['capital'].iloc[-1] if not prev.empty else 1.0
        end_cap = group['capital'].iloc[-1]
        y_ret = (end_cap - start_cap) / start_cap
        
        trades = len(group[group['action'] == 'BUY'])
        print(f"📅 {year}年: {y_ret*100:6.2f}% | 调仓次数: {trades}")

    total_ret = (capital - 1.0) * 100
    print("-" * 50)
    print(f"💰 总收益: {total_ret:.2f}%")
    print(f"📉 期末净值: {capital:.4f}")
    print("="*50)

if __name__ == "__main__":
    run_dynamic_backtest()