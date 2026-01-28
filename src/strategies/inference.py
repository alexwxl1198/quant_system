import pandas as pd
import numpy as np
import joblib
import os
import sys
from datetime import datetime
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")
MODEL_DIR = os.path.join(project_root, "models")
PRED_DIR = os.path.join(project_root, "data", "predictions")
if not os.path.exists(PRED_DIR): os.makedirs(PRED_DIR)

# ==========================================
# 🔥 最终实盘策略参数
# ==========================================
BUY_THRESHOLD = 0.01  # 门槛 1%: 只要 AI 觉得能涨且趋势好，就买！
TOP_K = 1             # 每日只持有一只最强
MA_WINDOW = 20        # 趋势线周期 (生命线)

def get_latest_data_with_trend():
    """获取全市场特征，并计算 MA20 趋势状态"""
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    latest_rows = []
    
    for f in files:
        try:
            # 读取数据
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            
            # 必须保证数据长度足够计算 MA20
            if not df.empty and len(df) > MA_WINDOW:
                # 1. 提取最后一行作为特征输入给模型
                last_row = df.iloc[[-1]].copy()
                last_row['symbol'] = f.replace('.parquet', '')
                
                # 2. 🔥 核心：计算趋势 (Close > MA20)
                # 取倒数第一天的收盘价和均线
                current_close = df['close'].iloc[-1]
                ma20 = df['close'].rolling(MA_WINDOW).mean().iloc[-1]
                
                last_row['is_uptrend'] = current_close > ma20
                last_row['current_close'] = current_close
                last_row['ma20'] = ma20
                
                latest_rows.append(last_row)
        except: pass
        
    if not latest_rows: return None
    return pd.concat(latest_rows)

def run_batch_inference():
    logger.info(f"🧠 启动 AI 决策扫描 (Trend Filter MA{MA_WINDOW} + Thresh {BUY_THRESHOLD})...")
    
    # 1. 加载模型与特征列表
    model_path = os.path.join(MODEL_DIR, "production_model_5d.pkl")
    feat_path = os.path.join(MODEL_DIR, "features_5d.pkl")
    
    if not os.path.exists(model_path):
        logger.error("❌ 未找到生产模型，请先运行训练！")
        return None
        
    model = joblib.load(model_path)
    features = joblib.load(feat_path)
    
    # 2. 加载数据 (带趋势状态)
    df = get_latest_data_with_trend()
    if df is None: 
        logger.error("❌ 无法获取今日行情数据 (或数据不足20天)")
        return None
    
    # 3. 预处理 (对齐特征)
    # 确保推理时的特征列与训练时完全一致，缺失补0
    for f in features:
        if f not in df.columns:
            df[f] = 0
    X = df[features].fillna(0)
    
    # 4. 预测未来5日涨幅
    df['pred_score'] = model.predict(X)
    
    # 5. 排序与决策
    # 先按预测分降序排列
    candidates = df.sort_values('pred_score', ascending=False)
    
    # 🔥 6. 应用趋势过滤 (Trend Filter)
    # 只保留站上 20日线 的标的 (剔除下跌趋势)
    valid_candidates = candidates[candidates['is_uptrend'] == True]
    
    # 生成报告内容
    today_str = datetime.now().strftime('%Y-%m-%d')
    report = f"【AI 量化狙击日报】{today_str}\n"
    report += "=" * 25 + "\n"
    
    final_pick = None
    
    if valid_candidates.empty:
        report += "🥶 全市场无标的满足趋势条件 (大盘极弱)\n"
        report += "建议: 空仓观望\n"
    else:
        # 取过滤后的第一名
        top_1 = valid_candidates.iloc[0]
        score = top_1['pred_score']
        symbol = top_1['symbol']
        price = top_1['current_close']
        ma20 = top_1['ma20']
        
        if score > BUY_THRESHOLD:
            final_pick = top_1
            report += f"🔥 信号触发: 全仓买入 (BUY)\n"
            report += f"🎯 标的: {symbol}\n"
            report += f"📈 现价: {price:.3f} (MA20: {ma20:.3f})\n"
            report += f"🚀 预测涨幅: {score*100:.2f}% (> {BUY_THRESHOLD*100}%)\n"
        else:
            report += f"👀 趋势向好但动能不足 (HOLD)\n"
            report += f"最高分: {symbol} ({score*100:.2f}%)\n"
            report += f"建议: 继续空仓，等待机会\n"
            
    report += "-" * 25 + "\nTop 5 观察池 (Trend Only):\n"
    
    # 展示前5名 (仅限符合趋势的)
    for i in range(min(5, len(valid_candidates))):
        row = valid_candidates.iloc[i]
        report += f"{i+1}. {row['symbol']}: {row['pred_score']*100:.2f}%\n"
        
    logger.info("\n" + report)
    
    # 保存结果 (保存包含辅助列的完整表)
    save_path = os.path.join(PRED_DIR, f"daily_pred_{today_str}.csv")
    out_cols = ['symbol', 'pred_score', 'is_uptrend', 'current_close']
    candidates[out_cols].to_csv(save_path, index=False)
    
    return report

if __name__ == "__main__":
    run_batch_inference()