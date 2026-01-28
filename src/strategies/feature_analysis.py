import sys
import os
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from tqdm import tqdm
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")
RESULTS_DIR = os.path.join(project_root, "backtest", "analysis")
if not os.path.exists(RESULTS_DIR): os.makedirs(RESULTS_DIR)

# 设置通用绘图风格 (使用默认英文兼容字体)
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'Arial'] 
plt.rcParams['axes.unicode_minus'] = False

def translate_feature_name(name):
    """
    将中文宏观特征名转换为英文，避免绘图报错
    """
    name = str(name)
    # 替换常用宏观术语
    name = name.replace("国内生产总值", "GDP")
    name = name.replace("居民消费价格指数", "CPI")
    name = name.replace("工业品出厂价格指数", "PPI")
    name = name.replace("货币和准货币", "Money")
    name = name.replace("流通中的现金", "Cash")
    name = name.replace("第一产业", "Pri_Ind")
    name = name.replace("第二产业", "Sec_Ind")
    name = name.replace("第三产业", "Ter_Ind")
    name = name.replace("中国国债收益率10年", "Bond_10Y")
    
    # 替换统计术语
    name = name.replace("同比增长", "_YoY")
    name = name.replace("环比增长", "_QoQ")
    name = name.replace("累计", "_Cum")
    name = name.replace("当月", "_Curr")
    name = name.replace("绝对值", "_Val")
    name = name.replace("数量(亿元)", "_Amt")
    name = name.replace("全国", "_Nat")
    name = name.replace("城市", "_City")
    name = name.replace("农村", "_Rural")
    
    # 移除可能残留的中文字符或标点
    name = name.replace("(", "_").replace(")", "")
    return name

def load_data():
    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    all_data = []
    # 采样 300 个标的
    sample_files = files[:300] 
    
    for f in tqdm(sample_files, desc="Loading Sample Data"):
        try:
            df = pd.read_parquet(os.path.join(READY_DIR, f))
            if 'next_ret_5d' in df.columns:
                all_data.append(df)
        except: pass
        
    if not all_data: return None
    full_df = pd.concat(all_data)
    # 聚焦 2023 年以后的数据
    full_df = full_df[full_df.index >= "2023-01-01"]
    return full_df

def analyze_features():
    logger.info("🔬 开始特征重要性分析 (XGBoost Native Gain)...")
    
    df = load_data()
    if df is None: return

    # 1. 准备数据
    target_col = 'next_ret_5d'
    df = df.dropna(subset=[target_col])
    
    # 剔除噪音列
    exclude = ['symbol', 'next_ret_1d', 'next_ret_5d', 'next_ret_10d', 'next_ret_15d', 
               'log_ret', 'open', 'high', 'low', 'close', 'volume', 'amount']
    
    features = [c for c in df.columns if c not in exclude and not c.startswith('target_')]
    
    # 采样 50000 条数据
    if len(df) > 50000:
        sample_df = df.sample(50000, random_state=42)
    else:
        sample_df = df
        
    X = sample_df[features]
    y = sample_df[target_col]
    
    logger.info(f"📊 分析特征数: {len(features)} | 样本量: {len(X)}")

    # 2. 训练模型
    model = xgb.XGBRegressor(
        n_estimators=100, max_depth=6, learning_rate=0.05, 
        n_jobs=-1, random_state=42
    )
    model.fit(X, y)
    
    # 3. 获取重要性 (Gain)
    importance = model.get_booster().get_score(importance_type='gain')
    
    importance_df = pd.DataFrame(list(importance.items()), columns=['feature', 'gain'])
    
    # 补全
    unused_features = set(features) - set(importance_df['feature'])
    if unused_features:
        unused_df = pd.DataFrame({'feature': list(unused_features), 'gain': 0.0})
        importance_df = pd.concat([importance_df, unused_df])
    
    importance_df = importance_df.sort_values('gain', ascending=False)
    
    # 归一化
    max_gain = importance_df['gain'].max()
    importance_df['score'] = (importance_df['gain'] / max_gain) * 100
    
    # 4. 输出报告 (保持原始中文名，方便对照)
    print("\n" + "="*50)
    print("🔥 Feature Importance (Top 25)")
    print("="*50)
    print(importance_df.head(25).to_string(index=False, float_format="%.4f"))
    
    # 保存 CSV (原始名)
    csv_path = os.path.join(RESULTS_DIR, "feature_importance_gain.csv")
    importance_df.to_csv(csv_path, index=False)
    
    # 5. 画图 (使用英文名)
    plt.figure(figsize=(12, 10))
    
    # 准备绘图数据
    plot_df = importance_df.head(30).sort_values('gain', ascending=True).copy()
    # 🔥 关键步骤：翻译特征名为英文
    plot_df['feature_en'] = plot_df['feature'].apply(translate_feature_name)
    
    plt.barh(plot_df['feature_en'], plot_df['gain'], color='#2ca02c', alpha=0.8)
    plt.xlabel("Gain (Impact on Model)")
    plt.title("XGBoost Feature Importance (English Labels)")
    plt.grid(axis='x', linestyle='--', alpha=0.3)
    plt.tight_layout()
    
    img_path = os.path.join(RESULTS_DIR, "xgb_importance.png")
    plt.savefig(img_path)
    
    logger.success(f"✅ 分析完成！\nCSV已保存: {csv_path}\n图表已保存: {img_path}")
    
    # 6. 自动保存垃圾特征 (保持原始名，以便训练脚本剔除)
    trash_features = importance_df[importance_df['score'] < 1.0]['feature'].tolist()
    trash_path = os.path.join(RESULTS_DIR, "trash_features.txt")
    with open(trash_path, 'w') as f:
        for feat in trash_features:
            f.write(feat + "\n")
    logger.info(f"🗑️ 垃圾特征列表已保存 (共 {len(trash_features)} 个)")

if __name__ == "__main__":
    analyze_features()