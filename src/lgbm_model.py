"""
LightGBM Baseline 模型
多分类: 涨(1) / 跌(0) / 不确定(2)
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, accuracy_score


def get_default_params() -> dict:
    return {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
    }


def train_lgbm(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray, y_val: np.ndarray,
               feature_names: list = None,
               params: dict = None,
               num_boost_round: int = 500,
               early_stopping_rounds: int = 50) -> lgb.Booster:
    """
    训练LightGBM模型

    Returns
    -------
    lgb.Booster
    """
    if params is None:
        params = get_default_params()

    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_names, reference=dtrain)

    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dtrain, dval],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )
    return model


def predict_lgbm(model: lgb.Booster, X: np.ndarray) -> np.ndarray:
    """预测类别"""
    probs = model.predict(X)
    return np.argmax(probs, axis=1)


def evaluate_lgbm(model: lgb.Booster, X: np.ndarray, y: np.ndarray,
                  set_name: str = "Test"):
    """评估并打印结果"""
    y_pred = predict_lgbm(model, X)
    acc = accuracy_score(y, y_pred)
    print(f"\n{'=' * 50}")
    print(f"LightGBM {set_name} Results")
    print(f"{'=' * 50}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(
        y, y_pred,
        target_names=["DOWN", "UP", "FLAT"],
        digits=4,
    ))
    return y_pred


def get_feature_importance(model: lgb.Booster, feature_names: list,
                           top_n: int = 20) -> pd.DataFrame:
    """获取特征重要度"""
    importance = model.feature_importance(importance_type="gain")
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importance,
    }).sort_values("importance", ascending=False)
    return fi.head(top_n)
