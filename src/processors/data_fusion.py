import sys
import os
import pandas as pd
from tqdm import tqdm
from loguru import logger

# --- 1. 环境与路径配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

PROCESSED_ETF_DIR = os.path.join(project_root, "data", "processed", "etf")
PROCESSED_MACRO_DIR = os.path.join(project_root, "data", "processed", "macro")
READY_DIR = os.path.join(project_root, "data", "ready")

if not os.path.exists(READY_DIR):
    os.makedirs(READY_DIR)

# 🔥 核心修正：函数名改为 run_fusion 以匹配 run_daily.py
def run_fusion():
    logger.info("开始多源数据融合 (Data Fusion)...")
    
    # 1. 加载所有宏观数据 (并强制加前缀)
    macro_dfs = {}
    
    if os.path.exists(PROCESSED_MACRO_DIR):
        macro_files = [f for f in os.listdir(PROCESSED_MACRO_DIR) if f.endswith('.parquet')]
    else:
        macro_files = []
    
    if not macro_files:
        logger.warning("未找到宏观数据，将仅使用 ETF 数据。")

    for f in macro_files:
        path = os.path.join(PROCESSED_MACRO_DIR, f)
        try:
            df_macro = pd.read_parquet(path, engine='fastparquet')
            macro_name = f.replace('.parquet', '')
            
            # --- 强制添加前缀，防止列名冲突 ---
            # 例如: '全国-当月' -> 'cpi_nation_全国-当月' (如果原名是 cpi_nation)
            df_macro = df_macro.add_prefix(f"{macro_name}_")
            
            macro_dfs[macro_name] = df_macro
        except Exception as e:
            logger.error(f"加载宏观数据失败 {f}: {e}")

    # 2. 遍历 ETF 进行融合
    if not os.path.exists(PROCESSED_ETF_DIR):
        logger.error("ETF 数据目录不存在")
        return

    etf_files = [f for f in os.listdir(PROCESSED_ETF_DIR) if f.endswith('.parquet')]
    
    count = 0
    skipped = 0
    
    for filename in tqdm(etf_files, desc="Fusing Data"):
        etf_path = os.path.join(PROCESSED_ETF_DIR, filename)
        output_path = os.path.join(READY_DIR, filename)
        
        # 智能跳过逻辑：如果输出文件存在且比输入文件新，跳过
        if os.path.exists(output_path):
            try:
                etf_mtime = os.path.getmtime(etf_path)
                ready_mtime = os.path.getmtime(output_path)
                # 加 1秒缓冲以防文件系统精度误差
                if ready_mtime > etf_mtime + 1:
                    skipped += 1
                    continue
            except:
                pass

        try:
            df_etf = pd.read_parquet(etf_path, engine='fastparquet')
            
            # 拼接所有宏观数据 (Left Join)
            # 确保宏观数据的索引也是 datetime，否则 join 会失败
            for _, df_macro in macro_dfs.items():
                df_etf = df_etf.join(df_macro, how='left')
            
            # 填充与清洗 (前向填充，因为宏观数据发布频率低)
            df_etf.ffill(inplace=True)
            
            # 剔除因为宏观数据缺失导致的前几行 NaN
            df_etf.dropna(inplace=True)
            
            if not df_etf.empty:
                df_etf.to_parquet(output_path, engine='fastparquet', compression='snappy')
                count += 1
                
        except Exception as e:
            logger.error(f"融合失败 {filename}: {e}")

    logger.success(f"数据融合完成! 新增/更新: {count}, 跳过: {skipped}")

# 为了兼容性，也可以加一个 main 别名
def main():
    run_fusion()

if __name__ == "__main__":
    run_fusion()