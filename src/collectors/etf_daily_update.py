import sys
import os
import time
import pandas as pd
import akshare as ak
from datetime import datetime, time as dtime
from tqdm import tqdm
from loguru import logger
import requests

# =======================================================
# 🛡️ 核心修复：网络环境“越狱”补丁
# (必须保留，否则在你的全局 VPN 下会报错)
# =======================================================
# 1. 清除 Python 内部代理设置，防止读取系统环境变量
for key in list(os.environ.keys()):
    if "proxy" in key.lower():
        os.environ.pop(key)

# 2. 注入伪装头 (新浪接口必需)
_orig_init = requests.Session.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self.trust_env = False # 禁止读取系统代理
    self.proxies = {}      # 强制直连
    self.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Connection": "keep-alive"
    })
requests.Session.__init__ = _patched_init
# =======================================================

# --- 1. 基础配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 数据存储路径
PARQUET_DIR = os.path.join(project_root, "data", "parquet", "etf_daily")
if not os.path.exists(PARQUET_DIR):
    os.makedirs(PARQUET_DIR)

# --- 2. 核心功能函数 ---

def is_market_closed():
    """判断当前是否已经收盘 (用于盘中保护)"""
    return datetime.now().time() >= dtime(15, 30)

def update_single_etf(symbol):
    """更新单只 ETF 数据 (新浪引擎版)"""
    file_path = os.path.join(PARQUET_DIR, f"{symbol}.parquet")
    
    # ----------------------------------------
    # 🚀 优化一：本地预检 (Smart Skip)
    # ----------------------------------------
    if os.path.exists(file_path):
        try:
            df_existing = pd.read_parquet(file_path, engine='fastparquet')
            if not df_existing.empty:
                # 兼容各种索引格式
                if isinstance(df_existing.index, pd.DatetimeIndex):
                    last_ts = df_existing.index[-1]
                elif 'date' in df_existing.columns:
                    last_ts = pd.to_datetime(df_existing['date'].iloc[-1])
                else:
                    last_ts = None

                if last_ts:
                    today_date = datetime.now().date()
                    # 1. 如果已经是今天的数据，跳过
                    if last_ts.date() == today_date:
                        return "skipped_already_latest"
                    # 2. 盘中保护：如果本地是昨天，且现在没收盘，跳过
                    if not is_market_closed() and last_ts.date() >= pd.Timestamp(today_date) - pd.Timedelta(days=1):
                        return "skipped_intraday_protect"
        except Exception:
            pass

    # ----------------------------------------
    # 📡 网络请求 (切换至新浪接口)
    # ----------------------------------------
    try:
        # 新浪接口：不接受 start_date，返回全量数据，速度很快
        df_new = ak.fund_etf_hist_sina(symbol=symbol)
        
        if df_new is None or df_new.empty:
            return "empty_remote"

        # 统一列名 (新浪列名通常是中文)
        rename_map = {"日期":"date", "开盘":"open", "最高":"high", "最低":"low", "收盘":"close", "成交量":"volume"}
        df_new.rename(columns=rename_map, inplace=True)
        
        # 格式转换
        if 'date' in df_new.columns:
            df_new['date'] = pd.to_datetime(df_new['date'])
            df_new.set_index('date', inplace=True)
        
        # 强制转数值 (防呆)
        for c in ['open','high','low','close','volume']:
            if c in df_new.columns:
                df_new[c] = pd.to_numeric(df_new[c], errors='coerce')

        # ----------------------------------------
        # 🛡️ 优化二：盘中熔断保护
        # ----------------------------------------
        today_str = datetime.now().strftime('%Y-%m-%d')
        if not is_market_closed():
            df_new = df_new[df_new.index < pd.Timestamp(today_str)]
            if df_new.empty:
                return "skipped_intraday_protect"

        # ----------------------------------------
        # 💾 数据合并与存储
        # ----------------------------------------
        if os.path.exists(file_path):
            try:
                df_old = pd.read_parquet(file_path, engine='fastparquet')
                # 确保旧数据索引正确
                if not isinstance(df_old.index, pd.DatetimeIndex) and 'date' in df_old.columns:
                    df_old['date'] = pd.to_datetime(df_old['date'])
                    df_old.set_index('date', inplace=True)
                
                # 合并
                df_combined = pd.concat([df_old, df_new])
                df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
                df_combined.sort_index(inplace=True)
            except:
                df_combined = df_new
        else:
            df_combined = df_new

        df_combined.to_parquet(file_path, engine='fastparquet', compression='snappy')
        return "updated"

    except Exception as e:
        # logger.error(f"{symbol} error: {e}") 
        return "error"

def run_daily_update():
    """主入口"""
    logger.info("启动每日增量更新任务 (新浪引擎版)...")
    
    # 1. 获取任务列表
    if not os.path.exists(PARQUET_DIR):
        logger.warning("数据目录为空，建议先拉取列表")
        return

    files = [f for f in os.listdir(PARQUET_DIR) if f.endswith('.parquet')]
    symbols = [f.replace('.parquet', '') for f in files]
    
    if not symbols:
        logger.warning("本地无历史文件，请先初始化")
        return

    logger.info(f"目标更新数量: {len(symbols)}")
    stats = {"updated": 0, "skipped": 0, "intraday": 0, "error": 0, "empty": 0}
    
    for symbol in tqdm(symbols, desc="Sina Updating"):
        status = update_single_etf(symbol)
        
        if status == "updated":
            stats["updated"] += 1
            time.sleep(0.1) # 新浪限制较少，稍微睡一下即可
        elif "skipped" in status:
            stats["skipped"] += 1
        elif status == "skipped_intraday_protect":
            stats["intraday"] += 1
        elif status == "error":
            stats["error"] += 1
        else:
            stats["empty"] += 1
            
    logger.success(f"更新完成! 统计: {stats}")

if __name__ == "__main__":
    run_daily_update()