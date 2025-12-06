# 信用卡欺诈检测（相较于Baseline改进）

题目（Kaggle）：https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### 1. **MLP**
- 使用MLP替代逻辑回归
- BatchNormalization 和 Dropout
- 使用Adam和学习率衰减
- 网络结构如下：

```python
输入层 (30+1 特征)
  ↓
Dense(128) + BatchNorm + Dropout(0.3)
  ↓
Dense(64) + BatchNorm + Dropout(0.3)
  ↓
Dense(32) + BatchNorm + Dropout(0.2)
  ↓
Dense(16) + Dropout(0.2)
  ↓
输出层 (1, sigmoid)
```

### 2. **AutoEncoder 预训练**
- 使用无监督的AutoEncoder学习正常交易的表示
- 将重构误差作为异常检测特征
- 增强模型的异常检测能力

### 3. **高级特征工程**
- 统计特征：基于PCA特征的统计量
- 交互特征：重要特征之间的乘积
- 异常检测特征：Isolation Forest 分数
- 特征变换：对数变换、平方根变换

### 4. **特征选择**
- 使用SelectKBest选择最重要的30个特征
- 减少维度，提高模型效率

### 5. **改进的数据预处理**
- 使用RobustScaler
- SMOTEENN处理不平衡

### 6. **集成学习**
- 神经网络+随机森林的加权集成
- 神经网络权重70%，随机森林权重30%

### 7. **阈值优化**
- 自动寻找最佳分类阈值

