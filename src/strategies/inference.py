import sys
import os
import pandas as pd
import xgboost as xgb
import numpy as np
import warnings
from loguru import logger
from tqdm import tqdm

# 1. 屏蔽警告
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

# 2. 路径适配
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(src_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

READY_DIR = os.path.join(project_root, "data", "ready")
MODEL_DIR = os.path.join(project_root, "models")

def get_top_contributors(booster, dmatrix, feature_names):
    """
    计算特征贡献度 (SHAP)
    """
    try:
        # 🚨 修复核心：移除 output_margin=True，防止与 pred_contribs 冲突
        # pred_contribs=True 返回矩阵 [rows, features + 1(bias)]
        contribs_matrix = booster.predict(dmatrix, pred_contribs=True)
        
        # 我们只取第一行
        latest_contribs = contribs_matrix[0]
        
        # SHAP 矩阵的最后一列是 Bias（基准值），去掉它
        shap_values = latest_contribs[:-1] 
        
        # 维度检查
        if len(shap_values) != len(feature_names):
            return f"Err: DimMismatch({len(shap_values)}vs{len(feature_names)})"

        # 排序：按绝对值大小降序排列
        indices = np.argsort(np.abs(shap_values))[::-1]
        
        reasons = []
        for i in indices[:3]: # 取前3个
            val = shap_values[i]
            # 简化显示：只取特征名最后一部分
            name = feature_names[i].split('_')[-1]
            reasons.append(f"{name}({val:+.4f})")
            
        return ", ".join(reasons)
        
    except Exception as e:
        # 如果还出错，打印简短错误信息
        return f"Err: {str(e)[:15]}"

def predict_single(symbol):
    """预测单个标的 (含强制类型清洗)"""
    data_path = os.path.join(READY_DIR, f"{symbol}.parquet")
    model_path = os.path.join(MODEL_DIR, f"{symbol}_xgb.json")
    
    if not os.path.exists(data_path) or not os.path.exists(model_path):
        return False, None

    try:
        # 1. 读取数据
        df = pd.read_parquet(data_path, engine='fastparquet')
        if df.empty: return False, None
        
        # 取最新一行
        latest_row = df.iloc[[-1]].copy()
        
        # 2. 准备特征 (严格筛选)
        cols_to_exclude = ['open','high','low','close','volume','log_ret','next_ret_1d','next_ret_5d','date','symbol']
        potential_feats = [c for c in df.columns if c not in cols_to_exclude]
        
        # 强制只取数值列并转 float
        X_clean = latest_row[potential_feats].select_dtypes(include=['number']).astype(float)
        final_feats = X_clean.columns.tolist()
        
        # 3. 加载模型
        model = xgb.XGBRegressor()
        model.load_model(model_path)
        booster = model.get_booster() # 提取底层 Booster
        
        # 4. 构造 DMatrix (必须指定 feature_names)
        dtest = xgb.DMatrix(X_clean, feature_names=final_feats)
        
        # 5. 预测
        pred = booster.predict(dtest)[0]
        
        # 6. 归因
        reason = get_top_contributors(booster, dtest, final_feats)
        
        # 7. 信号判断
        # 策略：反向博弈 (Negative IC)
        # 预测分 < 0 (模型看跌) -> 实际看涨 -> BUY
        signal = "HOLD"
        color = "#808080"
        
        # 阈值设定 (稍微拉大以过滤杂音)
        THRESHOLD = 0.002
        
        if pred < -THRESHOLD:
            signal = "BUY"
            color = "red"
        elif pred > THRESHOLD:
            signal = "SELL"
            color = "green"
            
        return True, {
            "symbol": symbol,
            "score": pred,
            "signal": signal,
            "color": color,
            "reason": reason
        }

    except Exception as e:
        logger.error(f"❌ {symbol} 崩溃: {str(e)}")
        return True, {
            "symbol": symbol,
            "score": 0.0,
            "signal": "ERR",
            "color": "black",
            "reason": f"Err: {str(e)[:15]}"
        }

def run_batch_inference():
    """全市场扫描"""
    logger.info("🧠 开始全市场 AI 扫描...")
    
    if not os.path.exists(READY_DIR):
        logger.error("无 Ready 数据")
        return None

    files = [f for f in os.listdir(READY_DIR) if f.endswith('.parquet')]
    report_list = []
    
    for f in tqdm(files, desc="AI Inference"):
        symbol = f.replace('.parquet', '')
        success, data = predict_single(symbol)
        if success:
            report_list.append(data)
    
    if not report_list:
        logger.error("❌ 无结果生成")
        return None
    
    # 按分数排序 (越负越好 -> BUY)
    report_list.sort(key=lambda x: x['score'])
    
    top_picks = report_list[:20]
    
    html = """
    <h3>AI 全市场机会日报 (Top 20)</h3>
    <table border="1" style="border-collapse: collapse; width: 100%; font-size: 12px;">
        <tr style="background-color: #f2f2f2;">
            <th>代码</th>
            <th>AI分</th>
            <th>信号</th>
            <th>归因 (Top3)</th>
        </tr>
    """
    
    for item in top_picks:
        row = f"""
        <tr>
            <td>{item['symbol']}</td>
            <td>{item['score']:.5f}</td>
            <td><b style='color:{item['color']}'>{item['signal']}</b></td>
            <td style='font-size:10px'>{item['reason']}</td>
        </tr>
        """
        html += row
        
    html += "</table>"
    html += f"<p>共扫描 {len(report_list)} 只标的。</p>"
    
    return html

if __name__ == "__main__":
    print(run_batch_inference())