"""
标签生成模块
根据日线数据生成 涨(1) / 跌(0) / 不确定(2) 三分类标签

涨跌定义: 当日 close 相对前一日 close 的变化
    - 涨 (UP=1):      close[t] / close[t-1] - 1 > +threshold
    - 跌 (DOWN=0):     close[t] / close[t-1] - 1 < -threshold
    - 不确定 (FLAT=2): 其余
"""

import pandas as pd
import numpy as np


def make_daily_labels(df_daily: pd.DataFrame,
                      threshold: float = 0.002) -> pd.DataFrame:
    """
    根据日线收盘价生成三分类标签

    标签含义: 该日收盘价相对前一日收盘价的涨跌
    在 main.py 中, 会将 label 向前移一天对齐特征,
    即用 day t 的特征预测 day t+1 的标签。

    Parameters
    ----------
    df_daily : pd.DataFrame
        日线K线数据, 需要包含 open_time, close 列
    threshold : float
        涨跌判定阈值, 默认 0.2%

    Returns
    -------
    pd.DataFrame
        包含 date, close, daily_return, label 列
        - daily_return: close[t] / close[t-1] - 1
        - label: 1=涨, 0=跌, 2=不确定
    """
    df = df_daily.copy()
    df["date"] = df["open_time"].dt.date
    df["date"] = pd.to_datetime(df["date"])

    # 当日收益率 = (当日收盘 - 前日收盘) / 前日收盘
    df["daily_return"] = df["close"].pct_change()

    # 三分类标签
    conditions = [
        df["daily_return"] > threshold,
        df["daily_return"] < -threshold,
    ]
    choices = [1, 0]  # 1=涨, 0=跌
    df["label"] = np.select(conditions, choices, default=2)  # 2=不确定

    # 去掉第一行 (pct_change 产生的 NaN)
    df = df.dropna(subset=["daily_return"])

    return df[["date", "close", "daily_return", "label"]].reset_index(drop=True)


def align_features_and_labels(feature_df: pd.DataFrame,
                              label_df: pd.DataFrame) -> pd.DataFrame:
    """
    将特征与标签对齐: 用 day t 的特征预测 day t+1 的标签

    Parameters
    ----------
    feature_df : pd.DataFrame
        特征矩阵, 包含 date 列
    label_df : pd.DataFrame
        标签数据, 包含 date, label 列

    Returns
    -------
    pd.DataFrame
        合并后的DataFrame, 每行: date=t 的特征 + date=t+1 的标签
    """
    # 将标签的日期向前移一天, 这样 label_shifted 的 date=t 对应的是
    # 原始 day t+1 的标签 → 与 day t 的特征匹配
    label_shifted = label_df[["date", "label", "daily_return"]].copy()
    label_shifted["date"] = label_shifted["date"] - pd.Timedelta(days=1)

    merged = feature_df.merge(label_shifted, on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged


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
