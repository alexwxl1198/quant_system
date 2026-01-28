import sys
import os
import yaml
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

READY_DIR = os.path.join(project_root, "data", "ready")
RESULTS_DIR = os.path.join(project_root, "backtest", "results")

def analyze_factors(symbol):
    """
    计算各因子与未来收益率的 Rank IC (Spearman Correlation)
    """
    path = os.path.join(READY_DIR, f"{symbol}.parquet")
    if not os.path.exists(path):
        logger.error(f"文件不存在: {path}")
        return

    df = pd.read_parquet(path, engine='fastparquet')
    
    # 1. 定义我们要测试的因子列表
    # 这些列必须在 dataframe 里存在
    factors = [
        'ma_5', 'ma_20', 'ma_60',       # 趋势
        'rsi_14',                       # 动量
        'macd', 'macd_hist',            # MACD
        'volatility_20',                # 波动率
        'bb_width',                     # 布林带宽
        'bond_cn_10y_bond',             # 宏观: 国债
        'northbound_net_inflow'         # 资金: 北向
    ]
    
    # 检查列是否存在
    valid_factors = [f for f in factors if f in df.columns]
    
    # 2. 准备数据
    # 我们要看因子值(T) 与 下一日收益(T+1) 的关系
    target = 'next_ret_1d'
    
    analysis_data = df[valid_factors + [target]].dropna()
    
    ic_results = {}
    
    logger.info(f"正在分析 {symbol} 的因子有效性 (样本数: {len(analysis_data)})...")
    
    # 3. 计算 IC (Information Coefficient)
    for factor in valid_factors:
        # 使用斯皮尔曼秩相关系数 (非线性关系也能测出来)
        corr, p_value = spearmanr(analysis_data[factor], analysis_data[target])
        ic_results[factor] = corr
        
    # 转为 DataFrame 并排序
    df_ic = pd.DataFrame(list(ic_results.items()), columns=['Factor', 'IC'])
    df_ic.sort_values('IC', ascending=False, inplace=True)
    
    print("\n========= 因子 IC 排行榜 =========")
    print(df_ic)
    print("==================================\n")
    
    # 4. 可视化
    plt.figure(figsize=(10, 6))
    sns.barplot(x='IC', y='Factor', data=df_ic, palette='viridis')
    plt.title(f"Factor IC Analysis: {symbol}\n(Correlation with Next Day Return)")
    plt.axvline(x=0, color='black', linestyle='--')
    plt.grid(axis='x', alpha=0.3)
    
    save_path = os.path.join(RESULTS_DIR, f"{symbol}_factor_ic.png")
    plt.savefig(save_path)
    logger.success(f"因子分析图表已保存: {save_path}")

if __name__ == "__main__":
    # 默认分析 创业板ETF
    target = "sz159915"
    
    # 自动查找第一个文件
    files = os.listdir(READY_DIR)
    if files:
        target = files[0].replace('.parquet', '')
        
    analyze_factors(target)