import sys
import os
import time
import random
import yaml
import akshare as ak
import pandas as pd
from loguru import logger
from datetime import datetime

# --- 环境与配置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取配置
config_path = os.path.join(project_root, 'config', 'settings.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

# 日志
log_file = os.path.join(project_root, cfg['paths']['logs'], 'macro_collection.log')
logger.add(log_file, rotation="5 MB", encoding="utf-8")

# 存储路径
MACRO_DIR = os.path.join(project_root, cfg['paths']['parquet'], 'macro')
MARKET_DIR = os.path.join(project_root, cfg['paths']['parquet'], 'market')

def safe_save(df, filename, sub_dir):
    """通用保存函数：智能处理日期，转换失败则保留原始字符串"""
    if df is None or df.empty:
        logger.warning(f"[{filename}] 数据为空，跳过保存")
        return
    
    save_path = os.path.join(sub_dir, f"{filename}.parquet")
    try:
        # 1. 强制清理列名
        df.columns = [str(c).strip() for c in df.columns]
        
        # 2. 智能日期转换
        if 'date' in df.columns:
            # 尝试转换
            temp_date = pd.to_datetime(df['date'], errors='coerce')
            
            # 检查：如果转换后导致超过 50% 的数据变成 NaT，说明格式不对
            if temp_date.isna().sum() > len(df) * 0.5:
                logger.warning(f"[{filename}] 日期格式特殊，保留原始字符串，留待阶段2清洗")
                # 强制转为字符串，防止 Parquet 报错
                df['date'] = df['date'].astype(str)
            else:
                # 转换成功，应用转换并去除无效行
                df['date'] = temp_date
                df = df.dropna(subset=['date'])
            
        # 3. 保存
        # object_encoding='utf8' 确保字符串能被正确处理
        df.to_parquet(save_path, engine='fastparquet', compression='snappy') #, object_encoding='utf8')
        logger.success(f"[{filename}] 保存成功: {len(df)} 条记录")
        
    except Exception as e:
        logger.error(f"[{filename}] 保存失败: {e}")

def get_cpi():
    """1. 居民消费价格指数 (CPI) - 月频"""
    logger.info("正在抓取 CPI 数据...")
    df = ak.macro_china_cpi() # 字段: 月份, 全国, 城市, 农村...
    # 简单的列重命名映射（为了统一）
    df.rename(columns={'月份': 'date', '全国': 'cpi_nation'}, inplace=True)
    return df

def get_ppi():
    """2. 工业品出厂价格指数 (PPI) - 月频"""
    logger.info("正在抓取 PPI 数据...")
    df = ak.macro_china_ppi()
    df.rename(columns={'月份': 'date', '当月': 'ppi_yoy'}, inplace=True)
    return df

def get_m2():
    """3. 货币供应量 (M2) - 月频"""
    logger.info("正在抓取 M2 货币供应量...")
    df = ak.macro_china_money_supply()
    df.rename(columns={'月份': 'date', '货币和准货币(M2)-数量(亿元)': 'm2_value', '货币和准货币(M2)-同比增长': 'm2_yoy'}, inplace=True)
    return df

def get_gdp():
    """4. 国内生产总值 (GDP) - 季频"""
    logger.info("正在抓取 GDP 数据...")
    df = ak.macro_china_gdp()
    df.rename(columns={'季度': 'date', '国内生产总值-绝对值(亿元)': 'gdp_value'}, inplace=True)
    return df

def get_bond_yield():
    """5. 十年期国债收益率 (无风险利率锚) - 日频"""
    logger.info("正在抓取 中国十年期国债收益率...")
    try:
        df = ak.bond_zh_us_rate()
        
        # 修正：直接根据日志里的正确列名获取
        # 现在的列名是 '中国国债收益率10年'
        target_col = '中国国债收益率10年'
        
        if target_col not in df.columns:
            logger.error(f"未找到 '{target_col}'，现有列名: {df.columns.tolist()}")
            return None
            
        df = df[['日期', target_col]].copy()
        df.rename(columns={'日期': 'date', target_col: 'cn_10y_bond'}, inplace=True)
        return df
    except Exception as e:
        logger.error(f"国债数据抓取异常: {e}")
        return None

def get_northbound_funds():
    """6. 北向资金 (沪股通 + 深股通) - 日频"""
    logger.info("正在抓取 北向资金流向 (沪股通 + 深股通 合并计算)...")
    
    def _extract_flow(symbol, col_alias):
        """内部辅助函数：智能查找净买入列"""
        try:
            df = ak.stock_hsgt_hist_em(symbol=symbol)
            
            # 🚨 关键修复：更智能的模糊匹配
            # 必须同时包含 "当日" 和 "净买"，避免匹配到 "历史累计净买额"
            target_col = None
            for col in df.columns:
                if "当日" in col and "净买" in col:
                    target_col = col
                    break
            
            if target_col is None:
                logger.error(f"[{symbol}] 未找到目标列，现有列名: {df.columns.tolist()}")
                return None
                
            # 重命名
            df.rename(columns={'日期': 'date', target_col: col_alias}, inplace=True)
            return df[['date', col_alias]]
        except Exception as e:
            logger.error(f"[{symbol}] 抓取子任务失败: {e}")
            return None

    try:
        # 1. 抓取沪股通
        df_sh = _extract_flow("沪股通", "sh_flow")
        if df_sh is None: return None
        
        # 2. 抓取深股通
        df_sz = _extract_flow("深股通", "sz_flow")
        if df_sz is None: return None
        
        # 3. 合并数据
        df_sh['date'] = pd.to_datetime(df_sh['date'])
        df_sz['date'] = pd.to_datetime(df_sz['date'])
        
        df_total = pd.merge(df_sh, df_sz, on='date', how='outer').fillna(0)
        
        # 4. 计算总和
        df_total['net_inflow'] = df_total['sh_flow'] + df_total['sz_flow']
        
        # 按日期排序
        return df_total[['date', 'net_inflow']].sort_values('date')
        
    except Exception as e:
        logger.error(f"北向资金抓取异常: {e}")
        return None


def run_macro_market_task():
    """调度器：执行所有宏观数据抓取任务"""
    
    # 任务列表： (函数名, 保存文件名, 存储目录)
    tasks = [
        (get_cpi, "china_cpi", MACRO_DIR),
        (get_ppi, "china_ppi", MACRO_DIR),
        (get_m2,  "china_m2",  MACRO_DIR),
        (get_gdp, "china_gdp", MACRO_DIR),
        (get_bond_yield, "china_10y_bond", MACRO_DIR),
        (get_northbound_funds, "northbound_money", MARKET_DIR)
    ]
    
    logger.info(f"开始执行宏观/市场数据采集，共 {len(tasks)} 个任务")
    
    for func, filename, target_dir in tasks:
        try:
            # 执行抓取
            df = func()
            
            # 保存
            safe_save(df, filename, target_dir)
            
            # 稳健休眠：宏观数据接口虽然不严，但为了礼貌和安全，每抓一个休眠 5-8 秒
            sleep_time = random.uniform(5, 8)
            logger.info(f"休眠 {sleep_time:.1f} 秒...")
            time.sleep(sleep_time)
            
        except Exception as e:
            logger.error(f"任务 [{filename}] 执行出错: {e}")
            time.sleep(10) # 出错多睡会儿

    logger.success("所有宏观与市场数据采集完成！")

if __name__ == "__main__":
    run_macro_market_task()