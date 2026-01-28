import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# 引用刚才写好的 loader
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)
from src.utils.data_loader import load_daily_bar, get_all_symbols

def plot_sample(symbol):
    df = load_daily_bar(symbol)
    if df is None:
        return

    # 只画收盘价，简单快速
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['close'], label='Close Price')
    plt.title(f"Price History: {symbol}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.grid(True)
    plt.legend()
    
    # 保存图片到 logs 目录方便查看
    save_path = os.path.join(project_root, 'logs', f'check_{symbol}.png')
    plt.savefig(save_path)
    print(f"图表已生成: {save_path}")
    plt.close()

if __name__ == "__main__":
    # 找一个比较知名的 ETF 看看，比如 创业板ETF(sz159915) 或者 沪深300ETF(sh510300)
    # 如果找不到，就随便画第一个
    target = "sz159915" 
    all_syms = get_all_symbols()
    
    if target not in all_syms and len(all_syms) > 0:
        target = all_syms[0]
        
    print(f"正在绘制 {target} ...")
    plot_sample(target)