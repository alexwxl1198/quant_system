import sys
import os
import re
import yaml
import pandas as pd
from loguru import logger
from datetime import datetime, timedelta

# --- 环境适配 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

# 读取配置与路径
try:
    config_path = os.path.join(project_root, 'config', 'settings.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    RAW_MACRO_DIR = os.path.join(project_root, cfg['paths']['parquet'], 'macro')
    PROCESSED_MACRO_DIR = os.path.join(project_root, cfg['paths']['processed'], 'macro')
except:
    RAW_MACRO_DIR = os.path.join(project_root, "data", "parquet", "macro")
    PROCESSED_MACRO_DIR = os.path.join(project_root, "data", "processed", "macro")

if not os.path.exists(PROCESSED_MACRO_DIR):
    os.makedirs(PROCESSED_MACRO_DIR)

def parse_date(date_str):
    """
    万能日期清洗函数
    目标：将各种奇葩字符串转换为该周期的 '月末' 日期 (Timestamp)
    """
    date_str = str(date_str).strip()
    
    # 模式1: 纯月份格式 "2023.12" 或 "2023.1"
    match_dot = re.match(r'(\d{4})\.(\d{1,2})', date_str)
    if match_dot:
        year, month = int(match_dot.group(1)), int(match_dot.group(2))
        return get_month_end(year, month)
        
    # 模式2: 中文月份 "2023年12月"
    match_cn = re.match(r'(\d{4})年(\d{1,2})月', date_str)
    if match_cn:
        year, month = int(match_cn.group(1)), int(match_cn.group(2))
        return get_month_end(year, month)
        
    # 模式3: 标准日期 "2023-12-01" (国债数据已经是这个格式)
    try:
        dt = pd.to_datetime(date_str)
        return dt
    except:
        pass

    # 模式4: 季度 "2023年第1季度" (针对 GDP)
    match_q = re.match(r'(\d{4})年第(\d)季度', date_str)
    if match_q:
        year, quarter = int(match_q.group(1)), int(match_q.group(2))
        # 1季度->3月, 2季度->6月...
        month = quarter * 3
        return get_month_end(year, month)

    return None

def get_month_end(year, month):
    """获取指定年月的最后一天"""
    # 逻辑：下个月第1天 减去 1天
    if month == 12:
        next_month = datetime(year + 1, 1, 1)
    else:
        next_month = datetime(year, month + 1, 1)
    return next_month - timedelta(days=1)

def clean_file(filename):
    """读取Raw -> 清洗日期 -> 保存Processed"""
    raw_path = os.path.join(RAW_MACRO_DIR, filename)
    if not os.path.exists(raw_path):
        return
    
    try:
        df = pd.read_parquet(raw_path, engine='fastparquet')
        
        # 1. 只有带 date 列的文件才需要特殊清洗
        if 'date' in df.columns:
            # 应用清洗函数
            df['clean_date'] = df['date'].apply(parse_date)
            
            # 检查清洗效果
            failed_count = df['clean_date'].isna().sum()
            if failed_count > 0:
                logger.warning(f"[{filename}] 有 {failed_count} 条日期无法解析，已丢弃")
                
            # 去除无效行
            df = df.dropna(subset=['clean_date'])
            
            # 替换原 date 列
            df['date'] = df['clean_date']
            df.drop(columns=['clean_date'], inplace=True)
            
            # 设为索引并排序
            df.set_index('date', inplace=True)
            df.sort_index(inplace=True)
            
        else:
            logger.warning(f"[{filename}] 没有 date 列，跳过")
            return

        # 3. 保存到 processed
        save_path = os.path.join(PROCESSED_MACRO_DIR, filename)
        df.to_parquet(save_path, engine='fastparquet')
        logger.success(f"[{filename}] 清洗完成 -> {len(df)} 行")
        
    except Exception as e:
        logger.error(f"[{filename}] 清洗失败: {e}")

def main():
    """主程序入口 (标准化为 main)"""
    logger.info("开始执行宏观数据清洗...")
    
    if not os.path.exists(RAW_MACRO_DIR):
        logger.warning(f"宏观原始数据目录不存在: {RAW_MACRO_DIR}")
        return

    # 扫描 raw/macro 下的所有文件
    files = [f for f in os.listdir(RAW_MACRO_DIR) if f.endswith('.parquet')]
    
    if not files:
        logger.warning("没有找到待清洗的宏观数据文件")
        return

    for file in files:
        clean_file(file)
        
    logger.success("所有清洗任务完成")

if __name__ == "__main__":
    main()