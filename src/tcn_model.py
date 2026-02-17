"""
TCN (Temporal Convolutional Network) 模型
使用 TensorFlow/Keras 实现
用于 BTC 日线方向三分类预测
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class CausalConv1D(layers.Layer):
    """因果卷积层: 确保不使用未来信息"""

    def __init__(self, filters, kernel_size, dilation_rate=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.padding_size = (kernel_size - 1) * dilation_rate

    def build(self, input_shape):
        self.conv = layers.Conv1D(
            filters=self.filters,
            kernel_size=self.kernel_size,
            dilation_rate=self.dilation_rate,
            padding="causal",
            kernel_initializer="he_normal",
        )
        super().build(input_shape)

    def call(self, inputs):
        return self.conv(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "dilation_rate": self.dilation_rate,
        })
        return config


class TCNResidualBlock(layers.Layer):
    """
    TCN残差块
    包含两层因果膨胀卷积 + BatchNorm + ReLU + Dropout + 残差连接
    """

    def __init__(self, filters, kernel_size, dilation_rate, dropout_rate=0.2, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.dilation_rate = dilation_rate
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        self.conv1 = layers.Conv1D(
            self.filters, self.kernel_size,
            dilation_rate=self.dilation_rate,
            padding="causal",
            kernel_initializer="he_normal",
        )
        self.bn1 = layers.BatchNormalization()
        self.dropout1 = layers.Dropout(self.dropout_rate)

        self.conv2 = layers.Conv1D(
            self.filters, self.kernel_size,
            dilation_rate=self.dilation_rate,
            padding="causal",
            kernel_initializer="he_normal",
        )
        self.bn2 = layers.BatchNormalization()
        self.dropout2 = layers.Dropout(self.dropout_rate)

        # 残差连接: 如果输入通道数与输出不同, 用1x1卷积调整
        if input_shape[-1] != self.filters:
            self.residual_conv = layers.Conv1D(self.filters, 1, padding="same")
        else:
            self.residual_conv = None

        self.activation = layers.Activation("relu")
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.activation(x)
        x = self.dropout1(x, training=training)

        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.activation(x)
        x = self.dropout2(x, training=training)

        # 残差连接
        if self.residual_conv is not None:
            residual = self.residual_conv(inputs)
        else:
            residual = inputs

        return self.activation(x + residual)

    def get_config(self):
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "dilation_rate": self.dilation_rate,
            "dropout_rate": self.dropout_rate,
        })
        return config


def build_tcn_model(input_shape: tuple,
                    num_classes: int = 3,
                    num_filters: int = 64,
                    kernel_size: int = 3,
                    num_blocks: int = 4,
                    dropout_rate: float = 0.2,
                    learning_rate: float = 1e-3) -> keras.Model:
    """
    构建TCN分类模型

    Parameters
    ----------
    input_shape : tuple
        输入形状 (sequence_length, num_features)
    num_classes : int
        分类数量, 默认3
    num_filters : int
        每个TCN块的卷积核数量
    kernel_size : int
        卷积核大小
    num_blocks : int
        TCN残差块数量 (膨胀率依次为 1, 2, 4, 8, ...)
    dropout_rate : float
        Dropout比率
    learning_rate : float
        学习率

    Returns
    -------
    keras.Model
    """
    inputs = keras.Input(shape=input_shape)

    x = inputs
    for i in range(num_blocks):
        dilation_rate = 2 ** i
        x = TCNResidualBlock(
            filters=num_filters,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            dropout_rate=dropout_rate,
            name=f"tcn_block_{i}",
        )(x)

    # 取序列最后一个时间步的输出
    x = layers.Lambda(lambda t: t[:, -1, :])(x)

    # 全连接分类头
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="TCN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def create_sequences(X: np.ndarray, y: np.ndarray,
                     seq_len: int = 30) -> tuple:
    """
    将特征矩阵转为时间序列样本

    Parameters
    ----------
    X : np.ndarray
        形状 (num_days, num_features)
    y : np.ndarray
        形状 (num_days,)
    seq_len : int
        序列长度 (回看天数)

    Returns
    -------
    (X_seq, y_seq)
        X_seq: (num_samples, seq_len, num_features)
        y_seq: (num_samples,)
    """
    X_seq, y_seq = [], []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i - seq_len:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def get_callbacks(patience: int = 15):
    """获取训练回调"""
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
