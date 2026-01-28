import sys
import os
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 导入模块
from src.collectors import etf_daily_update, macro_market_data
from src.processors import etf_features, clean_macro, market_breadth, data_fusion
from src.strategies import train_manager, inference
from src.utils import notifier

# 配置推送 (PushPlus Token)
PUSH_TOKEN = "b85cb08f085e4508ad01c73d24274711" 

def main():
    logger.info("========================================")
    logger.info("🚀 AI 量化系统 - 每日全流程启动")
    logger.info("========================================")

    # 1. 数据采集 (Data Collection)
    try:
        etf_daily_update.main()      # 增量更新 ETF 行情
        macro_market_data.main()     # 更新宏观数据
    except Exception as e:
        logger.error(f"❌ 数据采集失败: {e}")
        return

    # 2. 特征工程 (Feature Engineering)
    try:
        clean_macro.main()                      # 清洗宏观日期
        etf_features.run_feature_engineering()  # 计算个股技术指标 (RSI/MACD等)
        
        # 🔥 新增: 计算全市场情绪指标 (Breadth) 🔥
        # 这会让 AI 学会看大盘脸色
        market_breadth.calculate_market_breadth()
        
        data_fusion.run_fusion()                # 融合所有数据生成 Ready 表
    except Exception as e:
        logger.error(f"❌ 特征工程失败: {e}")
        return

    # 3. 模型训练 (Model Training)
    # 每日重训：让模型适应最新的市场风格 (如2024年的红利慢牛)
    try:
        train_manager.run_batch_training()
    except Exception as e:
        logger.error(f"❌ 模型训练失败: {e}")
        return

    # 4. 推理决策 (Inference)
    # 核心逻辑: XGBoost预测 + MA20趋势过滤
    try:
        report_msg = inference.run_batch_inference()
        
        # 5. 消息推送 (Notification)
        if report_msg and PUSH_TOKEN:
            notifier.send_wechat(PUSH_TOKEN, "AI量化狙击日报", report_msg)
            logger.success("✅ 微信通知已发送")
            
    except Exception as e:
        logger.error(f"❌ 推理决策失败: {e}")
        return

    logger.success("🎉 今日任务全部圆满完成！")

if __name__ == "__main__":
    main()