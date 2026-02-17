"""
数据加载与预处理模块
从OKX BTC-USDT-SWAP CSV文件加载多时间周期K线数据
"""

import os
import glob
import pandas as pd
import numpy as np


def load_single_csv(filepath: str) -> pd.DataFrame:
    """加载单个CSV文件并做基本预处理"""
    df = pd.read_csv(filepath)
    # open_time 为毫秒时间戳
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    numeric_cols = ["open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.sort_values("open_time").reset_index(drop=True)
    return df


def load_timeframe(data_dir: str, timeframe: str) -> pd.DataFrame:
    """
    加载某个时间周期的全部CSV并拼接

    Parameters
    ----------
    data_dir : str
        数据根目录, 如 'data/okx/BTC-USDT-SWAP'
    timeframe : str
        时间周期, 如 '1m', '15m', '1H', '4H', '1D'

    Returns
    -------
    pd.DataFrame
        按open_time排序、去重后的K线数据
    """
    tf_dir = os.path.join(data_dir, timeframe)
    if not os.path.isdir(tf_dir):
        raise FileNotFoundError(f"时间周期目录不存在: {tf_dir}")

    csv_files = sorted(glob.glob(os.path.join(tf_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"未找到CSV文件: {tf_dir}")

    dfs = [load_single_csv(f) for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    return df


def resample_to_timeframe(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    从1分钟数据重采样到指定时间周期

    Parameters
    ----------
    df_1m : pd.DataFrame
        1分钟K线数据
    rule : str
        重采样规则, 如 '15min', '1h', '4h', '1D'
    """
    df = df_1m.set_index("open_time")
    resampled = df.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "vol": "sum",
        "vol_ccy": "sum",
        "vol_quote": "sum",
    }).dropna()
    resampled = resampled.reset_index()
    return resampled


def load_all_timeframes(data_dir: str, use_resample: bool = False) -> dict:
    """
    加载所有需要的时间周期数据

    Parameters
    ----------
    data_dir : str
        数据根目录
    use_resample : bool
        True: 从1m数据重采样; False: 直接从对应目录读取

    Returns
    -------
    dict
        {'15m': df, '1H': df, '4H': df, '1D': df}
    """
    if use_resample:
        df_1m = load_timeframe(data_dir, "1m")
        return {
            "15m": resample_to_timeframe(df_1m, "15min"),
            "1H": resample_to_timeframe(df_1m, "1h"),
            "4H": resample_to_timeframe(df_1m, "4h"),
            "1D": resample_to_timeframe(df_1m, "1D"),
        }
    else:
        result = {}
        for tf in ["15m", "1H", "4H", "1D"]:
            try:
                result[tf] = load_timeframe(data_dir, tf)
            except FileNotFoundError:
                print(f"[WARN] 时间周期 {tf} 数据不存在, 跳过")
        return result
