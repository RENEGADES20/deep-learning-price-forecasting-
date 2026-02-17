"""
特征工程模块
为每个时间周期的K线数据计算技术指标, 并生成多时间周期聚合特征
"""

import numpy as np
import pandas as pd


# ============================================================
# 技术指标计算 (手动实现, 避免对ta库的强依赖)
# ============================================================

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def bollinger_bands(series: pd.Series, period: int = 20, std_dev: float = 2.0):
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def stochastic_k(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lowest = low.rolling(window=period, min_periods=period).min()
    highest = high.rolling(window=period, min_periods=period).max()
    return 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)


# ============================================================
# 单时间周期特征提取
# ============================================================

def compute_features_for_timeframe(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    为单个时间周期计算全部技术指标特征

    Parameters
    ----------
    df : pd.DataFrame
        包含 open, high, low, close, vol 列的K线数据
    prefix : str
        特征名前缀, 如 '15m', '1H', '4H'

    Returns
    -------
    pd.DataFrame
        带有 open_time 和所有特征列的 DataFrame
    """
    feat = pd.DataFrame()
    feat["open_time"] = df["open_time"]

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["vol"]

    # 收益率
    feat[f"{prefix}_ret_1"] = c.pct_change(1)
    feat[f"{prefix}_ret_3"] = c.pct_change(3)
    feat[f"{prefix}_ret_5"] = c.pct_change(5)

    # 均线
    for p in [5, 10, 20, 50]:
        ma = sma(c, p)
        feat[f"{prefix}_sma_{p}"] = (c - ma) / ma  # 价格相对均线的偏离率

    # EMA
    for p in [5, 10, 20]:
        e = ema(c, p)
        feat[f"{prefix}_ema_{p}"] = (c - e) / e

    # RSI
    feat[f"{prefix}_rsi_14"] = rsi(c, 14)
    feat[f"{prefix}_rsi_7"] = rsi(c, 7)

    # MACD
    macd_line, signal_line, hist = macd(c)
    feat[f"{prefix}_macd"] = macd_line
    feat[f"{prefix}_macd_signal"] = signal_line
    feat[f"{prefix}_macd_hist"] = hist

    # 布林带
    bb_upper, bb_mid, bb_lower = bollinger_bands(c)
    feat[f"{prefix}_bb_width"] = (bb_upper - bb_lower) / bb_mid
    feat[f"{prefix}_bb_pos"] = (c - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    # ATR
    atr_val = atr(h, l, c, 14)
    feat[f"{prefix}_atr"] = atr_val / c  # 归一化ATR

    # 随机指标
    feat[f"{prefix}_stoch_k"] = stochastic_k(h, l, c, 14)

    # K线形态特征
    feat[f"{prefix}_body"] = (c - o) / o
    feat[f"{prefix}_upper_shadow"] = (h - pd.concat([c, o], axis=1).max(axis=1)) / c
    feat[f"{prefix}_lower_shadow"] = (pd.concat([c, o], axis=1).min(axis=1) - l) / c

    # 成交量特征
    feat[f"{prefix}_vol_sma5_ratio"] = v / sma(v, 5).replace(0, np.nan)
    feat[f"{prefix}_vol_sma20_ratio"] = v / sma(v, 20).replace(0, np.nan)

    # 波动率
    feat[f"{prefix}_volatility_5"] = c.pct_change().rolling(5).std()
    feat[f"{prefix}_volatility_20"] = c.pct_change().rolling(20).std()

    return feat


# ============================================================
# 多时间周期特征聚合到日线
# ============================================================

def aggregate_intraday_features_to_daily(feat_df: pd.DataFrame, prefix: str,
                                          lookback: int = 1) -> pd.DataFrame:
    """
    将日内特征按日聚合 (取每日最后lookback根K线的统计量)

    Parameters
    ----------
    feat_df : pd.DataFrame
        特征DataFrame, 必须包含 open_time 列
    prefix : str
        时间周期前缀
    lookback : int
        每日取最后几根K线的特征

    Returns
    -------
    pd.DataFrame
        按date索引的日级特征
    """
    df = feat_df.copy()
    df["date"] = df["open_time"].dt.date

    feature_cols = [c for c in df.columns if c.startswith(prefix)]

    if lookback == 1:
        # 取每日最后一根K线的特征值
        daily = df.groupby("date")[feature_cols].last()
    else:
        # 取每日最后 lookback 根K线的均值和标准差
        def tail_stats(group):
            tail = group.tail(lookback)
            means = tail[feature_cols].mean()
            means.index = [f"{c}_mean" for c in means.index]
            stds = tail[feature_cols].std()
            stds.index = [f"{c}_std" for c in stds.index]
            last_vals = tail[feature_cols].iloc[-1]
            last_vals.index = [f"{c}_last" for c in last_vals.index]
            return pd.concat([means, stds, last_vals])

        daily = df.groupby("date").apply(tail_stats)

    daily = daily.reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


def build_feature_matrix(timeframe_data: dict, lookback_map: dict = None) -> pd.DataFrame:
    """
    构建多时间周期特征矩阵

    Parameters
    ----------
    timeframe_data : dict
        {'15m': df, '1H': df, '4H': df} 各时间周期K线数据
    lookback_map : dict
        每个时间周期聚合时取最后几根K线, 默认 {'15m': 1, '1H': 1, '4H': 1}

    Returns
    -------
    pd.DataFrame
        以date为索引, 合并所有时间周期特征的DataFrame
    """
    if lookback_map is None:
        lookback_map = {"15m": 1, "1H": 1, "4H": 1}

    daily_features = []

    for tf, df in timeframe_data.items():
        if tf == "1D":
            continue  # 日线数据用于生成标签, 不作为输入特征
        prefix = tf.replace("m", "m").replace("H", "H")
        feat = compute_features_for_timeframe(df, prefix)
        lb = lookback_map.get(tf, 1)
        daily_feat = aggregate_intraday_features_to_daily(feat, prefix, lookback=lb)
        daily_features.append(daily_feat)

    if not daily_features:
        raise ValueError("没有可用的时间周期特征数据")

    # 按日期合并所有时间周期特征
    merged = daily_features[0]
    for df in daily_features[1:]:
        merged = merged.merge(df, on="date", how="inner")

    merged = merged.sort_values("date").reset_index(drop=True)
    return merged
