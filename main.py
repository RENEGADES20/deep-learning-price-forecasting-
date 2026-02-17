"""
BTC 日线方向预测 主流程
使用 15m / 1H / 4H 多时间周期特征, 预测日线 涨 / 跌 / 不确定

模型:
    1. LightGBM (baseline)
    2. TCN (Temporal Convolutional Network, TensorFlow)
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_all_timeframes
from src.feature_engine import build_feature_matrix
from src.label_maker import make_daily_labels, print_label_distribution
from src.lgbm_model import train_lgbm, evaluate_lgbm, get_feature_importance
from src.tcn_model import build_tcn_model, create_sequences, get_callbacks
from src.evaluate import (
    compute_metrics,
    print_comparison,
    plot_confusion_matrices,
    plot_training_history,
    plot_feature_importance,
)

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="BTC Price Direction Prediction")
    parser.add_argument("--data_dir", type=str,
                        default="data/okx/BTC-USDT-SWAP",
                        help="数据根目录")
    parser.add_argument("--resample", action="store_true",
                        help="是否从1m数据重采样 (默认直接读取各时间周期)")
    parser.add_argument("--threshold", type=float, default=0.002,
                        help="涨跌判定阈值 (默认0.2%%)")
    parser.add_argument("--seq_len", type=int, default=30,
                        help="TCN序列长度 (回看天数)")
    parser.add_argument("--train_ratio", type=float, default=0.7,
                        help="训练集比例")
    parser.add_argument("--val_ratio", type=float, default=0.15,
                        help="验证集比例")
    parser.add_argument("--epochs", type=int, default=100,
                        help="TCN训练轮数")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="TCN batch size")
    parser.add_argument("--no_plot", action="store_true",
                        help="不显示图表")
    parser.add_argument("--output_dir", type=str, default="output",
                        help="输出目录")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ============================================================
    # 1. 加载数据
    # ============================================================
    print("\n[1/6] 加载多时间周期数据...")
    tf_data = load_all_timeframes(args.data_dir, use_resample=args.resample)
    for tf, df in tf_data.items():
        print(f"  {tf}: {len(df)} 根K线, "
              f"时间范围 {df['open_time'].min()} ~ {df['open_time'].max()}")

    # ============================================================
    # 2. 特征工程
    # ============================================================
    print("\n[2/6] 计算多时间周期技术指标特征...")
    feature_matrix = build_feature_matrix(tf_data)
    print(f"  特征矩阵: {feature_matrix.shape[0]} 天 x {feature_matrix.shape[1] - 1} 个特征")

    # ============================================================
    # 3. 生成标签
    # ============================================================
    print("\n[3/6] 生成日线方向标签...")
    if "1D" in tf_data:
        label_df = make_daily_labels(tf_data["1D"], threshold=args.threshold)
    else:
        # 如果没有日线数据, 从最高时间周期推导
        highest_tf = list(tf_data.keys())[-1]
        print(f"  [INFO] 无日线数据, 使用 {highest_tf} 推导日线标签")
        label_df = make_daily_labels(tf_data[highest_tf], threshold=args.threshold)

    print_label_distribution(label_df["label"])

    # ============================================================
    # 4. 合并特征与标签, 划分数据集
    # ============================================================
    print("\n[4/6] 合并特征与标签, 划分数据集...")
    merged = feature_matrix.merge(label_df[["date", "label"]], on="date", how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    print(f"  有效样本数: {len(merged)}")

    feature_cols = [c for c in merged.columns if c not in ["date", "label"]]
    X = merged[feature_cols].values
    y = merged["label"].values

    # 处理NaN/Inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 时间序列划分 (不打乱顺序)
    n = len(X)
    train_end = int(n * args.train_ratio)
    val_end = int(n * (args.train_ratio + args.val_ratio))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"  训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # ============================================================
    # 5. 训练 LightGBM
    # ============================================================
    print("\n[5/6] 训练 LightGBM baseline...")
    lgbm_model = train_lgbm(
        X_train_scaled, y_train,
        X_val_scaled, y_val,
        feature_names=feature_cols,
    )
    lgbm_pred = evaluate_lgbm(lgbm_model, X_test_scaled, y_test, "Test")
    lgbm_metrics = compute_metrics(y_test, lgbm_pred)

    fi = get_feature_importance(lgbm_model, feature_cols, top_n=20)
    print("\nTop 20 特征重要度:")
    print(fi.to_string(index=False))

    # ============================================================
    # 6. 训练 TCN
    # ============================================================
    print("\n[6/6] 训练 TCN 模型...")

    # 构建序列数据
    X_all_scaled = scaler.transform(X)
    X_seq, y_seq = create_sequences(X_all_scaled, y, seq_len=args.seq_len)

    # 重新按比例划分序列数据
    n_seq = len(X_seq)
    seq_train_end = int(n_seq * args.train_ratio)
    seq_val_end = int(n_seq * (args.train_ratio + args.val_ratio))

    X_seq_train = X_seq[:seq_train_end]
    y_seq_train = y_seq[:seq_train_end]
    X_seq_val = X_seq[seq_train_end:seq_val_end]
    y_seq_val = y_seq[seq_train_end:seq_val_end]
    X_seq_test = X_seq[seq_val_end:]
    y_seq_test = y_seq[seq_val_end:]

    print(f"  序列数据 - 训练: {len(X_seq_train)}, 验证: {len(X_seq_val)}, 测试: {len(X_seq_test)}")

    # 构建模型
    input_shape = (args.seq_len, X_seq_train.shape[2])
    tcn_model = build_tcn_model(
        input_shape=input_shape,
        num_classes=3,
        num_filters=64,
        kernel_size=3,
        num_blocks=4,
        dropout_rate=0.2,
        learning_rate=1e-3,
    )
    tcn_model.summary()

    # 计算类别权重 (处理不平衡)
    unique, counts = np.unique(y_seq_train, return_counts=True)
    total = len(y_seq_train)
    class_weight = {int(c): total / (len(unique) * cnt) for c, cnt in zip(unique, counts)}
    print(f"  类别权重: {class_weight}")

    # 训练
    history = tcn_model.fit(
        X_seq_train, y_seq_train,
        validation_data=(X_seq_val, y_seq_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=get_callbacks(patience=15),
        class_weight=class_weight,
        verbose=1,
    )

    # 评估TCN
    tcn_probs = tcn_model.predict(X_seq_test)
    tcn_pred = np.argmax(tcn_probs, axis=1)

    from sklearn.metrics import classification_report, accuracy_score
    print(f"\n{'=' * 50}")
    print("TCN Test Results")
    print(f"{'=' * 50}")
    print(f"Accuracy: {accuracy_score(y_seq_test, tcn_pred):.4f}")
    print(classification_report(
        y_seq_test, tcn_pred,
        target_names=["DOWN", "UP", "FLAT"],
        digits=4,
    ))
    tcn_metrics = compute_metrics(y_seq_test, tcn_pred)

    # ============================================================
    # 模型对比
    # ============================================================
    print_comparison(lgbm_metrics, tcn_metrics)

    # ============================================================
    # 可视化
    # ============================================================
    if not args.no_plot:
        plot_confusion_matrices(
            y_seq_test, lgbm_pred[-len(y_seq_test):], tcn_pred,
            save_path=os.path.join(args.output_dir, "confusion_matrices.png"),
        )
        plot_training_history(
            history,
            save_path=os.path.join(args.output_dir, "tcn_training_history.png"),
        )
        plot_feature_importance(
            fi, top_n=20,
            save_path=os.path.join(args.output_dir, "feature_importance.png"),
        )

    # 保存模型
    tcn_model.save(os.path.join(args.output_dir, "tcn_model.keras"))
    lgbm_model.save_model(os.path.join(args.output_dir, "lgbm_model.txt"))
    print(f"\n模型已保存至 {args.output_dir}/")
    print("Done!")


if __name__ == "__main__":
    main()
