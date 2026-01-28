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

def run_data_fusion():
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
            
            # --- 🚨 核心修复：强制添加前缀 ---
            # 例如: '全国-当月' -> 'cpi_全国-当月'
            # 这样保证了特征名的唯一性和一致性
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
        
        # 智能跳过逻辑
        if os.path.exists(output_path):
            try:
                etf_mtime = os.path.getmtime(etf_path)
                ready_mtime = os.path.getmtime(output_path)
                # 如果 Ready 比 ETF 源文件新，说明是最新的
                if ready_mtime > etf_mtime + 1:
                    skipped += 1
                    continue
            except:
                pass

        try:
            df_etf = pd.read_parquet(etf_path, engine='fastparquet')
            
            # 拼接宏观数据
            for _, df_macro in macro_dfs.items():
                df_etf = df_etf.join(df_macro, how='left')
            
            # 填充与清洗
            df_etf.ffill(inplace=True)
            df_etf.dropna(inplace=True)
            
            if not df_etf.empty:
                df_etf.to_parquet(output_path, engine='fastparquet', compression='snappy')
                count += 1
                
        except Exception as e:
            logger.error(f"融合失败 {filename}: {e}")

    logger.success(f"数据融合完成! 新增: {count}, 跳过: {skipped}")

if __name__ == "__main__":
    run_data_fusion()