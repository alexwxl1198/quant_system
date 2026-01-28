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

# 数据路径
READY_DIR = os.path.join(project_root, "data", "ready")
RESULTS_DIR = os.path.join(project_root, "backtest", "results")

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

class VectorBacktester:
    def __init__(self, symbol, initial_capital=100000.0, commission=0.0003):
        """
        :param symbol: 标的代码 (如 sz159915)
        :param initial_capital: 初始资金
        :param commission: 手续费率 (默认万三)
        """
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.commission = commission
        self.df = self.load_data()
        
    def load_data(self):
        path = os.path.join(READY_DIR, f"{self.symbol}.parquet")
        if not os.path.exists(path):
            logger.error(f"数据文件不存在: {path}")
            return None
        
        df = pd.read_parquet(path, engine='fastparquet')
        return df

    def run_strategy(self):
        """
        这里定义策略逻辑
        示例：双均线策略 (Golden Cross)
        当 MA_5 > MA_20 时持有，否则空仓
        """
        if self.df is None: return

        data = self.df.copy()
        
        # 1. 生成信号 (Signal)
        # 1 = 持有, 0 = 空仓
        # shift(1) 是为了避免未来函数：今天的决策只能基于昨天的收盘数据
        # (实际交易中，可以用今天实时的 MA 做决策，这里简化为收盘后决策第二天操作)
        data['signal'] = np.where(data['ma_5'] > data['ma_20'], 1, 0)
        
        # 2. 计算持仓 (Position)
        # 将信号往后移一天，代表“看到信号后的第二天实际持有”
        data['position'] = data['signal'].shift(1)
        
        # 3. 计算策略收益 (Strategy Returns)
        # 策略收益 = 持仓状态 * 标的涨跌幅
        # log_ret 是我们在阶段2算好的对数收益率
        data['strategy_ret'] = data['position'] * data['log_ret']
        
        # 4. 扣除手续费 (Transaction Costs)
        # 当 position 发生变化时 (从0变1，或从1变0)，产生交易
        data['trade'] = data['position'].diff().abs()
        # 手续费近似计算：每次交易扣除费率
        data['strategy_ret'] = data['strategy_ret'] - (data['trade'] * self.commission)
        
        # 5. 计算累计收益 (Cumulative Returns)
        data['cuml_ret'] = data['strategy_ret'].cumsum()
        data['equity'] = self.initial_capital * np.exp(data['cuml_ret'])
        
        self.results = data
        return data

    def calculate_metrics(self):
        """计算绩效指标"""
        if self.results is None: return
        
        # 1. 使用 copy() 创建独立副本，彻底解决 SettingWithCopyWarning
        data = self.results.dropna().copy()
        
        # --- 核心指标计算 ---
        # 总回报率
        total_return = (data['equity'].iloc[-1] / self.initial_capital) - 1
        
        # 年化收益率 (假设一年252个交易日)
        days = len(data)
        annual_return = (1 + total_return) ** (252 / days) - 1
        
        # 波动率 (年化)
        volatility = data['strategy_ret'].std() * np.sqrt(252)
        
        # 夏普比率 (Sharpe Ratio) - 假设无风险利率为 2%
        rf = 0.02
        sharpe = (annual_return - rf) / volatility if volatility != 0 else 0
        
        # --- 回撤计算 (关键修复) ---
        # 在副本上计算
        data['cummax'] = data['equity'].cummax()
        data['drawdown'] = (data['equity'] - data['cummax']) / data['cummax']
        max_drawdown = data['drawdown'].min()
        
        # 🚨 关键一步：将计算好的 drawdown 列更新回主数据 self.results
        # 这样 plot_equity_curve 就能找到了
        self.results['drawdown'] = data['drawdown']
        
        logger.info(f"--- 回测报告: {self.symbol} ---")
        logger.info(f"回测周期: {data.index[0].date()} ~ {data.index[-1].date()} ({days} 天)")
        logger.info(f"初始资金: {self.initial_capital:,.2f}")
        logger.info(f"最终资金: {data['equity'].iloc[-1]:,.2f}")
        logger.info(f"总收益率: {total_return*100:.2f}%")
        logger.info(f"年化收益: {annual_return*100:.2f}%")
        logger.info(f"夏普比率: {sharpe:.2f}")
        logger.info(f"最大回撤: {max_drawdown*100:.2f}%")
        
        return {
            "Total Return": total_return,
            "Annual Return": annual_return,
            "Sharpe": sharpe,
            "Max Drawdown": max_drawdown
        }

    def plot_equity_curve(self):
        """画图"""
        if self.results is None: return
        
        plt.figure(figsize=(12, 8))
        
        # 上图：净值曲线
        plt.subplot(2, 1, 1)
        plt.plot(self.results.index, self.results['equity'], label='Strategy Equity')
        # 画出基准（买入持有）
        benchmark_equity = self.initial_capital * np.exp(self.results['log_ret'].cumsum())
        plt.plot(self.results.index, benchmark_equity, label='Benchmark (Buy & Hold)', alpha=0.6, linestyle='--')
        plt.title(f"Equity Curve: {self.symbol}")
        plt.legend()
        plt.grid()
        
        # 下图：回撤
        plt.subplot(2, 1, 2)
        plt.fill_between(self.results.index, self.results['drawdown'], 0, color='red', alpha=0.3)
        plt.title("Drawdown")
        plt.grid()
        
        # 保存
        save_path = os.path.join(RESULTS_DIR, f"{self.symbol}_backtest.png")
        plt.savefig(save_path)
        logger.success(f"回测图表已保存: {save_path}")
        plt.close()

if __name__ == "__main__":
    # 找一个有数据的 ETF 进行测试
    # 比如: 创业板ETF(sz159915) 或 沪深300ETF(sh510300)
    target_symbol = "sz159915" # 你可以换成你 data/ready/ 下存在的任意文件名
    
    # 检查文件是否存在，如果 sz159915 不在，就自动找第一个
    ready_files = os.listdir(READY_DIR)
    if f"{target_symbol}.parquet" not in ready_files:
        if ready_files:
            target_symbol = ready_files[0].replace('.parquet', '')
        else:
            logger.error("Ready 目录下没有数据！请先完成阶段2。")
            sys.exit()
    
    bt = VectorBacktester(target_symbol)
    bt.run_strategy()
    bt.calculate_metrics()
    bt.plot_equity_curve()