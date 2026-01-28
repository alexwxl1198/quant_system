import os
import sys
import multiprocessing
from tqdm import tqdm
from loguru import logger

# ==========================================
# 🚨 核心修复：必须在导入 src 模块之前修正路径
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))   # src/strategies
src_dir = os.path.dirname(current_dir)                     # src
project_root = os.path.dirname(src_dir)                    # quant_system

# 将项目根目录加入 python 搜索路径
if project_root not in sys.path:
    sys.path.append(project_root)
# ==========================================

# ✅ 现在可以安全导入了
from src.strategies.ml_train import train_xgb_model

# 路径定义
READY_DIR = os.path.join(project_root, "data", "ready")
MODEL_DIR = os.path.join(project_root, "models")

def train_single_wrapper(symbol):
    """用于多进程的包装函数"""
    try:
        # 简单检查：如果模型文件比数据文件新，就跳过 (节省时间)
        # 如果想强制重训，可以注释掉下面这几行
        model_path = os.path.join(MODEL_DIR, f"{symbol}_xgb.json")
        data_path = os.path.join(READY_DIR, f"{symbol}.parquet")
        
        if os.path.exists(model_path) and os.path.exists(data_path):
             model_time = os.path.getmtime(model_path)
             data_time = os.path.getmtime(data_path)
             if model_time > data_time:
                 return f"skipped_{symbol}"

        # 调用核心训练逻辑
        success = train_xgb_model(symbol)
        if success:
            return f"success_{symbol}"
        else:
            return f"failed_{symbol}"
            
    except Exception as e:
        logger.error(f"训练失败 {symbol}: {e}")
        return f"failed_{symbol}"

def run_batch_training():
    logger.info("🚀 启动全市场批量训练任务...")
    
    # 1. 扫描所有 Ready 数据
    if not os.path.exists(READY_DIR):
        logger.error(f"无 Ready 数据目录: {READY_DIR}")
        return

    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    symbols = [f.replace('.parquet', '') for f in files]
    
    if not symbols:
        logger.warning("未找到任何 .parquet 数据，请先运行数据融合 (Data Fusion)！")
        return

    logger.info(f"发现 {len(symbols)} 个标的待训练/检查")
    
    # 2. 串行训练 (为了稳定)
    # 也可以改用 multiprocessing.Pool(processes=4) 加速
    stats = {"success": 0, "skipped": 0, "failed": 0}
    
    for symbol in tqdm(symbols, desc="Batch Training"):
        res = train_single_wrapper(symbol)
        status = res.split('_')[0]
        stats[status] += 1
        
    logger.success(f"批量训练完成! 统计: {stats}")

if __name__ == "__main__":
    run_batch_training()