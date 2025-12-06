import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

'''
数据加载与分析
'''
df = pd.read_csv('./datasets/creditcard.csv')

# # 可视化欺诈与正常交易的金额分布
# plt.figure(figsize=(12, 6))
# sns.kdeplot(df[df['Class'] == 0]['scaled_amount'], label='Not Fraud')
# sns.kdeplot(df[df['Class'] == 1]['scaled_amount'], label='Fraud')
# plt.title('Distribution of Transaction Amount by Class')
# plt.xlabel('Scaled Amount')
# plt.legend()
# plt.show()
# plt.savefig('./datasets/amount_distribution.png')

# # 可视化欺诈与正常交易的时间分布
# plt.figure(figsize=(12, 6))
# sns.kdeplot(df[df['Class'] == 0]['scaled_time'], label='Not Fraud')
# sns.kdeplot(df[df['Class'] == 1]['scaled_time'], label='Fraud')
# plt.title('Distribution of Transaction Time by Class')
# plt.xlabel('Scaled Time')
# plt.legend()
# plt.show()
# plt.savefig('./datasets/time_distribution.png')


'''
数据预处理
'''
scaler = StandardScaler()
df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
df['scaled_time'] = scaler.fit_transform(df['Time'].values.reshape(-1, 1))
df = df.drop(['Time', 'Amount'], axis=1)

X = df.drop('Class', axis=1)
y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 应用smote
bsmote = BorderlineSMOTE(sampling_strategy='auto', random_state=42)
X_train_resampled, y_train_resampled = bsmote.fit_resample(X_train, y_train)


'''
模型定义与训练（逻辑回归）
'''
# 训练逻辑回归模型
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_resampled, y_train_resampled)


'''
模型评测与可视化（逻辑回归）
'''
# 在原始数据集上进行预测
y_pred = lr_model.predict(X_test)
y_pred_proba = lr_model.predict_proba(X_test)[:, 1]
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Fraud', 'Fraud']))

# 计算并打印 AUPRC (PR-AUC)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
print(f"Area Under the Precision-Recall Curve (AUPRC): {pr_auc:.4f}")

# 可视化
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, marker='.', label=f'Logistic Regression (AUPRC = {pr_auc:.4f})')
plt.title('Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.show()
plt.savefig('./datasets/pr_curve.png')


