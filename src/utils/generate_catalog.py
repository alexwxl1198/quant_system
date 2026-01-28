import os
import yaml
import pandas as pd
from datetime import datetime

# 简易版配置读取
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

def scan_parquet_files():
    base_dir = os.path.join(project_root, cfg['paths']['parquet'])
    
    catalog = []
    
    # 遍历 parquet 目录下的所有文件
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".parquet"):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, project_root)
                file_size = os.path.getsize(full_path) / 1024 # KB
                
                # 读取 metadata (只读头，不读内容，速度快)
                try:
                    pf = pd.read_parquet(full_path, engine='fastparquet')
                    rows = len(pf)
                    cols = list(pf.columns)
                    # 尝试获取时间范围
                    time_range = "N/A"
                    if 'date' in pf.index.names:
                        time_range = f"{pf.index.min()} ~ {pf.index.max()}"
                    elif 'date' in pf.columns:
                        time_range = f"{pf['date'].min()} ~ {pf['date'].max()}"
                        
                except Exception:
                    rows = -1
                    cols = "Error"
                    time_range = "Error"

                catalog.append({
                    "Category": os.path.basename(root), # 文件夹名作为分类
                    "Filename": file,
                    "Path": rel_path,
                    "Size(KB)": round(file_size, 2),
                    "Rows": rows,
                    "Time_Range": str(time_range),
                    "Columns": str(cols)
                })
    
    df_catalog = pd.DataFrame(catalog)
    return df_catalog

if __name__ == "__main__":
    print("正在扫描生成数据资产目录...")
    df = scan_parquet_files()
    
    # 保存目录文件到 data 根目录
    save_path = os.path.join(project_root, "data", "data_catalog.csv")
    df.to_csv(save_path, index=False, encoding='utf-8-sig')
    
    print(f"完成！目录已生成: {save_path}")
    print(df[['Category', 'Filename', 'Rows', 'Time_Range']])