import sys
import os
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

PRED_DIR = os.path.join(project_root, "data", "predictions")
RESULTS_DIR = os.path.join(project_root, "backtest", "results")

class MLBacktester:
    def __init__(self, symbol, initial_capital=100000.0, transaction_cost=0.0003):
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.cost = transaction_cost
        self.df = self.load_predictions()
        
    def load_predictions(self):
        path = os.path.join(PRED_DIR, f"{self.symbol}_pred.parquet")
        if not os.path.exists(path):
            logger.error(f"预测文件不存在: {path}，请先运行 ml_train.py")
            return None
        return pd.read_parquet(path, engine='fastparquet')

    def run_backtest(self, threshold=0.0, reverse=False):
        """
        :param threshold: 开仓阈值 (绝对值 > threshold 才交易)
        :param reverse: 是否反向交易
        """
        if self.df is None: return

        data = self.df.copy()
        
        # --- 核心修改：增加阈值过滤 ---
        # 只有当预测信号足够强时，才产生信号
        
        if not reverse:
            # 正向：预测值 > 阈值 才买
            data['signal'] = np.where(data['pred'] > threshold, 1, 0)
        else:
            # 反向：预测值 < -阈值 才买 (因为预测跌其实是涨)
            # 只有当模型非常确信会跌(负得很多)时，我们才反向买入
            data['signal'] = np.where(data['pred'] < -threshold, 1, 0)

        # ---------------------------

        # 2. 持仓
        data['position'] = data['signal']
        
        # 3. 收益
        data['strategy_ret'] = data['position'] * data['real']
        
        # 4. 扣费
        data['trade'] = data['position'].diff().abs().fillna(0)
        transaction_costs = data['trade'] * self.cost
        data['strategy_ret'] = data['strategy_ret'] - transaction_costs
        
        # 5. 统计
        data['cuml_ret'] = data['strategy_ret'].cumsum()
        data['equity'] = self.initial_capital * np.exp(data['cuml_ret'])
        data['benchmark'] = self.initial_capital * np.exp(data['real'].cumsum())
        
        # --- 打印诊断信息 ---
        total_days = len(data)
        trade_count = data['trade'].sum()
        total_fees = transaction_costs.sum() * self.initial_capital # 估算总手续费金额
        
        logger.info(f"--- 回测诊断 (Threshold={threshold}) ---")
        logger.info(f"交易天数: {total_days}")
        logger.info(f"交易次数: {int(trade_count)} (平均每 {total_days/trade_count:.1f} 天交易一次)")
        logger.info(f"手续费损耗: ¥{total_fees:.2f}")
        
        self.results = data
        return data

    def plot_results(self, title_suffix=""):
        if self.results is None: return
        
        data = self.results
        total_ret = (data['equity'].iloc[-1] / self.initial_capital) - 1
        
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data['equity'], label='AI Strategy', color='red', linewidth=2)
        plt.plot(data.index, data['benchmark'], label='Benchmark (Buy&Hold)', color='gray', alpha=0.5, linestyle='--')
        
        plt.title(f"AI Backtest: {self.symbol} {title_suffix}\nTotal Return: {total_ret*100:.2f}%")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(RESULTS_DIR, f"{self.symbol}_ml_backtest.png")
        plt.savefig(save_path)
        logger.success(f"回测图表已保存: {save_path}")
        # plt.show() # 远程环境不显示

if __name__ == "__main__":
    # --- 1. 指定回测目标 ---
    # 🚨 修正：手动指定你要回测的代码
    target = "sz159915" 
    
    # 🚨 注释掉下面这几行“霸道”的自动覆盖代码
    # files = os.listdir(PRED_DIR)
    # if files:
    #     target = files[0].replace('_pred.parquet', '')
    
    # --- 2. 检查数据是否存在 ---
    # 在运行回测前，必须确保你已经运行过 ml_train.py 训练了这个标的
    pred_path = os.path.join(PRED_DIR, f"{target}_pred.parquet")
    if not os.path.exists(pred_path):
        logger.error(f"找不到 {target} 的预测数据！")
        logger.error(f"请先运行: python src/strategies/ml_train.py (确保里面指定了 {target})")
        sys.exit()
    
    # --- 3. 初始化与运行 ---
    bt = MLBacktester(target)
    
    # IC 为负时，开启反向交易
    IS_NEGATIVE_IC = True 
    
    # 设置阈值 (例如 0.002)
    params_threshold = 0
    
    logger.info(f"开始回测 {target} (反向: {IS_NEGATIVE_IC}, 阈值: {params_threshold})...")
    bt.run_backtest(threshold=params_threshold, reverse=IS_NEGATIVE_IC)
    bt.plot_results(title_suffix=f"(Thresh={params_threshold})")