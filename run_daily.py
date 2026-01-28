import subprocess
import sys
import os
import time
from loguru import logger

# --- 核心模块导入 ---
# 这些模块必须确保文件已存在于 src/ 目录下
try:
    from src.strategies.train_manager import run_batch_training  # 批量训练管理器
    from src.strategies.inference import run_batch_inference     # 批量推理引擎
    from src.utils.notifier import send_wechat                   # 消息推送工具
except ImportError as e:
    logger.error(f"导入模块失败: {e}")
    logger.error("请确保 src/strategies/train_manager.py, inference.py 和 src/utils/notifier.py 文件存在")
    sys.exit(1)

# ================= 配置区域 =================
# 1. 消息推送 Token (PushPlus)
# 去 http://www.pushplus.plus/ 申请，留空则不发送
PUSH_TOKEN = "b85cb08f085e4508ad01c73d24274711"  # 👈 在这里填入你的 Token，例如 "ab123456..."

# ===========================================

# 获取当前 Python解释器路径
PYTHON_EXE = sys.executable

def run_step(script_path, step_name):
    """
    通用步骤执行器 (使用 subprocess 隔离运行)
    :param script_path: 脚本相对路径 (相对于 src/)
    :param step_name: 步骤名称 (用于日志)
    """
    logger.info(f"▶️ 开始步骤: {step_name} ...")
    start_time = time.time()
    
    full_path = os.path.join("src", script_path)
    
    if not os.path.exists(full_path):
        logger.error(f"❌ 找不到脚本: {full_path}")
        return False
        
    try:
        # check=True 会在脚本返回非0状态码时抛出异常
        subprocess.run([PYTHON_EXE, full_path], check=True)
        duration = time.time() - start_time
        logger.success(f"✅ {step_name} 完成 (耗时: {duration:.2f}s)\n")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {step_name} 失败! 错误码: {e.returncode}")
        return False
    except Exception as e:
        logger.error(f"❌ {step_name} 发生未知错误: {e}")
        return False

def main_pipeline():
    """
    全自动量化流水线主程序
    """
    logger.info("="*50)
    logger.info("🚀 每日全市场量化任务启动")
    logger.info("="*50)
    
    # --- 第1阶段：数据采集 (Data Collection) ---
    # 自动增量更新全市场 1400+ ETF 和宏观数据
    if not run_step("collectors/etf_daily_update.py", "ETF 行情增量更新"): return
    if not run_step("collectors/macro_market_data.py", "宏观市场数据更新"): return
    
    # --- 第2阶段：特征工程 (Feature Engineering) ---
    # 清洗数据、计算 RSI/MACD、融合宏观指标
    if not run_step("processors/clean_macro.py", "宏观数据清洗"): return
    if not run_step("processors/etf_features.py", "ETF 特征计算"): return
    if not run_step("processors/data_fusion.py", "多源数据融合"): return
    
    # --- 第3阶段：批量模型训练 (Batch Training) ---
    # 扫描所有 Ready 数据，为每个 ETF 训练/更新专属 XGBoost 模型
    logger.info("🏋️ 开始全市场模型批量训练 (这可能需要一些时间)...")
    try:
        # 直接调用 Python 函数，而不是 subprocess，方便传递参数控制
        run_batch_training()
        logger.success("✅ 批量训练结束\n")
    except Exception as e:
        logger.error(f"❌ 批量训练过程中断: {e}")
        return # 训练失败则不进行后续推理，防止逻辑错乱
    
    # --- 第4阶段：AI 全市场扫描 (Inference) ---
    logger.info("🧠 开始全市场机会扫描与归因分析...")
    
    try:
        # 不传参数，默认扫描所有 Ready 数据
        html_report = run_batch_inference()
        
        if html_report:
            print("\n=== AI 推荐日报 (Top 20)预览 ===")
            print("已生成策略报告，准备推送...")
            
            # --- 第5阶段：消息推送 (Notification) ---
            if PUSH_TOKEN:
                logger.info(f"📲 正在通过 PushPlus 推送微信通知 (Token: {PUSH_TOKEN[:4]}****)...")
                send_wechat(PUSH_TOKEN, "AI全市场机会日报", html_report)
            else:
                logger.warning("⚠️ 未配置 PUSH_TOKEN，跳过微信推送。")
                logger.info("提示: 请在 run_daily.py 顶部填入你的 PushPlus Token 以启用推送。")
        else:
            logger.info("😴 今日无符合条件的强信号交易机会 (所有预测均未触发阈值)。")
            
    except Exception as e:
        logger.error(f"❌ 推理或推送阶段失败: {e}")

    logger.success("🎉 所有任务执行完毕！")

if __name__ == "__main__":
    main_pipeline()