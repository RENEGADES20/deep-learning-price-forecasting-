"""
数据加载与清洗模块
从OKX BTC-USDT-SWAP CSV文件加载多时间周期K线数据, 并执行数据清洗
"""

import os
import glob
import pandas as pd
import numpy as np


# ============================================================
# 数据加载
# ============================================================

def load_single_csv(filepath: str) -> pd.DataFrame:
    """加载单个CSV文件"""
    df = pd.read_csv(filepath)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    numeric_cols = ["open", "high", "low", "close", "vol", "vol_ccy", "vol_quote"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if "confirm" in df.columns:
        df["confirm"] = pd.to_numeric(df["confirm"], errors="coerce")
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


# ============================================================
# 数据清洗
# ============================================================

def clean_ohlcv(df: pd.DataFrame, timeframe: str = "") -> pd.DataFrame:
    """
    OHLCV 数据清洗

    清洗步骤:
    1. 过滤未确认K线 (confirm != 1)
    2. 去除 open_time 重复行
    3. 去除价格/成交量为 NaN、0、负数的行
    4. 修正 OHLC 关系异常 (high < low 等)
    5. 检测并去除价格跳变异常 (单根K线涨跌幅 > 50%)
    6. 打印清洗报告

    Parameters
    ----------
    df : pd.DataFrame
        原始K线数据
    timeframe : str
        时间周期标识, 仅用于日志

    Returns
    -------
    pd.DataFrame
        清洗后的K线数据
    """
    n_before = len(df)
    tag = f"[{timeframe}] " if timeframe else ""

    # --- Step 1: 过滤未确认K线 ---
    if "confirm" in df.columns:
        n_unconfirmed = (df["confirm"] != 1).sum()
        if n_unconfirmed > 0:
            df = df[df["confirm"] == 1].copy()
            print(f"  {tag}移除未确认K线: {n_unconfirmed}")

    # --- Step 2: 去除 open_time 重复 ---
    n_dup = df.duplicated(subset=["open_time"]).sum()
    if n_dup > 0:
        df = df.drop_duplicates(subset=["open_time"], keep="last")
        print(f"  {tag}移除重复时间戳: {n_dup}")

    # --- Step 3: 去除价格/成交量异常 ---
    price_cols = ["open", "high", "low", "close"]
    vol_cols = ["vol"]

    # NaN
    n_nan = df[price_cols + vol_cols].isna().any(axis=1).sum()
    if n_nan > 0:
        df = df.dropna(subset=price_cols + vol_cols)
        print(f"  {tag}移除含NaN行: {n_nan}")

    # 价格 <= 0
    n_neg_price = (df[price_cols] <= 0).any(axis=1).sum()
    if n_neg_price > 0:
        df = df[(df[price_cols] > 0).all(axis=1)]
        print(f"  {tag}移除价格<=0行: {n_neg_price}")

    # 成交量 < 0
    n_neg_vol = (df["vol"] < 0).sum()
    if n_neg_vol > 0:
        df = df[df["vol"] >= 0]
        print(f"  {tag}移除成交量<0行: {n_neg_vol}")

    # --- Step 4: 修正 OHLC 关系 ---
    # high 应 >= max(open, close), low 应 <= min(open, close)
    row_max = df[["open", "close"]].max(axis=1)
    row_min = df[["open", "close"]].min(axis=1)

    bad_high = df["high"] < row_max
    bad_low = df["low"] > row_min
    bad_hl = df["high"] < df["low"]

    n_ohlc_fix = (bad_high | bad_low | bad_hl).sum()
    if n_ohlc_fix > 0:
        df.loc[bad_high, "high"] = row_max[bad_high]
        df.loc[bad_low, "low"] = row_min[bad_low]
        # high < low: 取均值替换
        hl_bad_mask = df["high"] < df["low"]
        if hl_bad_mask.any():
            mid = (df.loc[hl_bad_mask, "high"] + df.loc[hl_bad_mask, "low"]) / 2
            df.loc[hl_bad_mask, "high"] = mid
            df.loc[hl_bad_mask, "low"] = mid
        print(f"  {tag}修正OHLC关系异常: {n_ohlc_fix}")

    # --- Step 5: 去除价格跳变异常 ---
    pct = df["close"].pct_change().abs()
    n_spike = (pct > 0.5).sum()  # 单根K线涨跌 > 50%
    if n_spike > 0:
        df = df[~(pct > 0.5)]
        print(f"  {tag}移除价格跳变异常(>50%): {n_spike}")

    df = df.sort_values("open_time").reset_index(drop=True)

    n_after = len(df)
    n_removed = n_before - n_after
    print(f"  {tag}清洗完成: {n_before} -> {n_after} 行 (移除 {n_removed}, "
          f"{n_removed / max(n_before, 1) * 100:.2f}%)")

    return df


def check_time_continuity(df: pd.DataFrame, timeframe: str = "") -> pd.DataFrame:
    """
    检查时间连续性, 报告缺失的K线数量

    Parameters
    ----------
    df : pd.DataFrame
        已清洗的K线数据
    timeframe : str
        时间周期, 如 '15m', '1H', '4H', '1D'
    """
    tag = f"[{timeframe}] " if timeframe else ""

    freq_map = {
        "1m": "1min", "5m": "5min", "15m": "15min",
        "1H": "1h", "4H": "4h", "1D": "1D",
    }
    freq = freq_map.get(timeframe)
    if freq is None:
        return df

    expected = pd.date_range(
        start=df["open_time"].min(),
        end=df["open_time"].max(),
        freq=freq,
    )
    actual = set(df["open_time"])
    missing = sorted(set(expected) - actual)

    if missing:
        print(f"  {tag}缺失K线数量: {len(missing)} / {len(expected)} "
              f"({len(missing) / len(expected) * 100:.2f}%)")
    else:
        print(f"  {tag}时间连续性检查: 无缺失")

    return df


# ============================================================
# 重采样
# ============================================================

def resample_to_timeframe(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    """从1分钟数据重采样到指定时间周期"""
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


# ============================================================
# 主入口
# ============================================================

def load_and_clean(data_dir: str, timeframe: str) -> pd.DataFrame:
    """加载并清洗单个时间周期数据"""
    df = load_timeframe(data_dir, timeframe)
    df = clean_ohlcv(df, timeframe)
    check_time_continuity(df, timeframe)
    return df


def load_all_timeframes(data_dir: str, use_resample: bool = False) -> dict:
    """
    加载并清洗所有时间周期数据

    Returns
    -------
    dict
        {'15m': df, '1H': df, '4H': df, '1D': df}
    """
    if use_resample:
        print("  从1m数据重采样...")
        df_1m = load_timeframe(data_dir, "1m")
        df_1m = clean_ohlcv(df_1m, "1m")
        result = {
            "15m": resample_to_timeframe(df_1m, "15min"),
            "1H": resample_to_timeframe(df_1m, "1h"),
            "4H": resample_to_timeframe(df_1m, "4h"),
            "1D": resample_to_timeframe(df_1m, "1D"),
        }
    else:
        result = {}
        for tf in ["15m", "1H", "4H", "1D"]:
            try:
                result[tf] = load_and_clean(data_dir, tf)
            except FileNotFoundError:
                print(f"  [WARN] 时间周期 {tf} 数据不存在, 跳过")

    return result
