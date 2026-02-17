"""
标签生成模块
根据日线数据生成 涨(1) / 跌(0) / 不确定(2) 三分类标签
"""

import pandas as pd
import numpy as np


def make_daily_labels(df_daily: pd.DataFrame,
                      threshold: float = 0.002) -> pd.DataFrame:
    """
    根据日线收盘价生成三分类标签

    分类规则:
        - 涨 (UP=1):      next_day_return > +threshold
        - 跌 (DOWN=0):     next_day_return < -threshold
        - 不确定 (FLAT=2): |next_day_return| <= threshold

    Parameters
    ----------
    df_daily : pd.DataFrame
        日线K线数据, 需要包含 open_time, close 列
    threshold : float
        涨跌判定阈值, 默认 0.2%

    Returns
    -------
    pd.DataFrame
        包含 date, daily_return, label 列
    """
    df = df_daily.copy()
    df["date"] = df["open_time"].dt.date
    df["date"] = pd.to_datetime(df["date"])

    # 次日收益率 = (次日收盘 - 当日收盘) / 当日收盘
    df["daily_return"] = df["close"].pct_change().shift(-1)

    # 三分类标签
    conditions = [
        df["daily_return"] > threshold,
        df["daily_return"] < -threshold,
    ]
    choices = [1, 0]  # 1=涨, 0=跌
    df["label"] = np.select(conditions, choices, default=2)  # 2=不确定

    # 去掉最后一行(无法计算次日收益)
    df = df.dropna(subset=["daily_return"])

    return df[["date", "close", "daily_return", "label"]].reset_index(drop=True)


def print_label_distribution(labels: pd.Series):
    """打印标签分布"""
    label_map = {1: "涨(UP)", 0: "跌(DOWN)", 2: "不确定(FLAT)"}
    counts = labels.value_counts().sort_index()
    total = len(labels)
    print("=" * 40)
    print("标签分布:")
    for idx, cnt in counts.items():
        name = label_map.get(idx, str(idx))
        print(f"  {name}: {cnt} ({cnt / total * 100:.1f}%)")
    print(f"  总计: {total}")
    print("=" * 40)
