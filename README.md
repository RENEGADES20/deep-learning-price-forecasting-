# BTC 日线方向预测 (Deep Learning Price Forecasting)

基于多时间周期K线数据 (15m / 1H / 4H), 使用 LightGBM 和 TCN 预测 BTC-USDT-SWAP 日线涨跌方向。

## 项目结构

```
├── data/
│   └── okx/
│       └── BTC-USDT-SWAP/
│           ├── 1m/          # 1分钟K线 (可选, 用于重采样)
│           ├── 15m/         # 15分钟K线
│           ├── 1H/          # 1小时K线
│           ├── 4H/          # 4小时K线
│           └── 1D/          # 日线 (用于生成标签)
├── src/
│   ├── data_loader.py       # 数据加载与预处理
│   ├── feature_engine.py    # 多时间周期技术指标特征工程
│   ├── label_maker.py       # 日线方向标签生成 (涨/跌/不确定)
│   ├── lgbm_model.py        # LightGBM baseline
│   ├── tcn_model.py         # TCN 深度学习模型 (TensorFlow)
│   └── evaluate.py          # 评估与可视化
├── main.py                  # 主流程脚本
├── requirements.txt
└── README.md
```

## 数据格式

CSV文件, 列: `instrument_name, open, high, low, close, vol, vol_ccy, vol_quote, open_time, confirm`

- `open_time`: 毫秒时间戳
- OHLCV: 标准K线字段

## 方法

### 标签定义 (三分类)

| 标签 | 条件 | 编码 |
|------|------|------|
| 涨 (UP) | 次日收益率 > +0.2% | 1 |
| 跌 (DOWN) | 次日收益率 < -0.2% | 0 |
| 不确定 (FLAT) | \|次日收益率\| <= 0.2% | 2 |

### 特征工程

从 15m / 1H / 4H 三个时间周期分别计算:
- 收益率 (1/3/5 周期)
- SMA / EMA 偏离率
- RSI (7, 14)
- MACD (线, 信号线, 柱状)
- 布林带 (宽度, 位置)
- ATR (归一化)
- 随机指标 (Stochastic K)
- K线形态 (实体, 上下影线)
- 成交量比率
- 波动率

日内特征按日聚合后合并为特征矩阵。

### 模型

1. **LightGBM** (baseline): 多分类 GBDT, 输入为日级特征向量
2. **TCN**: 时间卷积网络, 因果膨胀卷积 + 残差连接, 输入为过去30天特征序列

## 使用方法

```bash
# 安装依赖
pip install -r requirements.txt

# 运行 (直接读取各时间周期目录)
python main.py --data_dir data/okx/BTC-USDT-SWAP

# 从1分钟数据重采样
python main.py --data_dir data/okx/BTC-USDT-SWAP --resample

# 自定义参数
python main.py --threshold 0.003 --seq_len 20 --epochs 200
```

## 依赖

- Python 3.8+
- TensorFlow 2.12+
- LightGBM 3.3+
- pandas, numpy, scikit-learn, matplotlib
