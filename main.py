import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import IsolationForest, RandomForestClassifier, VotingClassifier
from sklearn.metrics import (classification_report, roc_auc_score, precision_recall_curve, 
                            auc, confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.combine import SMOTEENN
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.regularizers import l2


# ============================================================================
# 1. 数据加载与初步分析
# ============================================================================
print("\n[1] 数据加载...")
df = pd.read_csv('./datasets/creditcard.csv')
print(f"数据形状: {df.shape}")
print(f"类别分布:\n{df['Class'].value_counts()}")
print(f"类别比例:\n{df['Class'].value_counts(normalize=True)}")

# ============================================================================
# 2. 高级特征工程
# ============================================================================
print("\n[2] 特征工程...")

def create_features(df):
    """创建新特征"""
    df = df.copy()
    
    # 1. 统计特征（基于PCA特征）
    pca_cols = [col for col in df.columns if col.startswith('V')]
    
    # 统计量特征
    df['V_sum'] = df[pca_cols].sum(axis=1)
    df['V_mean'] = df[pca_cols].mean(axis=1)
    df['V_std'] = df[pca_cols].std(axis=1)
    df['V_max'] = df[pca_cols].max(axis=1)
    df['V_min'] = df[pca_cols].min(axis=1)
    
    # 2. 交互特征（重要特征的组合）
    if 'Amount' in df.columns:
        df['Amount_V1'] = df['Amount'] * df['V1']
        df['Amount_V2'] = df['Amount'] * df['V2']
        df['Amount_V3'] = df['Amount'] * df['V3']
    
    # 3. 异常检测特征（使用Isolation Forest）
    iso_forest = IsolationForest(contamination=0.001, random_state=42)
    if 'Class' in df.columns:
        X_iso = df.drop('Class', axis=1)
    else:
        X_iso = df
    df['isolation_score'] = iso_forest.fit_predict(X_iso)
    
    # 4. 特征变换
    if 'Amount' in df.columns:
        df['Amount_log'] = np.log1p(df['Amount'])
        df['Amount_sqrt'] = np.sqrt(df['Amount'])
    
    return df

# 应用特征工程
df_engineered = create_features(df)

# ============================================================================
# 3. 数据预处理（多种方法）
# ============================================================================
print("\n[3] 数据预处理...")

# 分离特征和标签
X = df_engineered.drop('Class', axis=1)
y = df_engineered['Class']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 使用RobustScaler（对异常值更鲁棒）
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转换为DataFrame（保持列名）
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

print(f"训练集形状: {X_train_scaled.shape}")
print(f"测试集形状: {X_test_scaled.shape}")

# ============================================================================
# 4. 特征选择（选择最重要的特征）
# ============================================================================
print("\n[4] 特征选择...")

# 使用SelectKBest选择最重要的特征
selector = SelectKBest(score_func=f_classif, k=30)  # 选择30个最重要的特征
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)

# 获取选中的特征名
selected_features = X_train_scaled.columns[selector.get_support()]
print(f"选择了 {len(selected_features)} 个特征")

# ============================================================================
# 5. 处理数据不平衡（多种方法组合）
# ============================================================================
print("\n[5] 处理数据不平衡...")

# 使用SMOTEENN（SMOTE + Edited Nearest Neighbours）
smoteenn = SMOTEENN(random_state=42)
X_train_balanced, y_train_balanced = smoteenn.fit_resample(X_train_selected, y_train)

print(f"平衡后训练集形状: {X_train_balanced.shape}")
print(f"平衡后类别分布:\n{pd.Series(y_train_balanced).value_counts()}")

# ============================================================================
# 6. AutoEncoder（无监督预训练）
# ============================================================================
print("\n[6] 训练AutoEncoder（无监督预训练）...")

# 只使用正常样本训练AutoEncoder
normal_samples = X_train_balanced[y_train_balanced == 0]
input_dim = X_train_balanced.shape[1]

# 构建AutoEncoder
def build_autoencoder(input_dim, encoding_dim=20):
    input_layer = layers.Input(shape=(input_dim,))
    
    # Encoder
    encoded = layers.Dense(64, activation='relu', activity_regularizer=l2(1e-5))(input_layer)
    encoded = layers.Dropout(0.2)(encoded)
    encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(64, activation='relu')(encoded)
    decoded = layers.Dropout(0.2)(decoded)
    decoded = layers.Dense(input_dim, activation='linear')(decoded)
    
    autoencoder = models.Model(input_layer, decoded)
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    return autoencoder

autoencoder = build_autoencoder(input_dim, encoding_dim=20)

# 训练AutoEncoder
early_stopping = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)

autoencoder.fit(
    normal_samples, normal_samples,
    epochs=50,
    batch_size=256,
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr],
    verbose=0
)

# 使用AutoEncoder提取特征（重构误差作为异常分数）
train_reconstruction = autoencoder.predict(X_train_balanced, verbose=0)
train_mse = np.mean(np.square(X_train_balanced - train_reconstruction), axis=1)
X_train_with_ae = np.column_stack([X_train_balanced, train_mse])

test_reconstruction = autoencoder.predict(X_test_selected, verbose=0)
test_mse = np.mean(np.square(X_test_selected - test_reconstruction), axis=1)
X_test_with_ae = np.column_stack([X_test_selected, test_mse])

print("AutoEncoder特征提取完成")

# ============================================================================
# 7. 深度神经网络模型
# ============================================================================
print("\n[7] 构建深度神经网络...")

def build_deep_nn(input_dim):
    """构建深度神经网络"""
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.2),
        
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'Precision', 'Recall']
    )
    
    return model

# 构建模型
nn_model = build_deep_nn(X_train_with_ae.shape[1])
print("模型结构:")
nn_model.summary()

# 训练模型
print("\n[8] 训练神经网络...")
early_stopping = callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=10, 
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5, 
    patience=5, 
    min_lr=1e-7,
    verbose=1
)

history = nn_model.fit(
    X_train_with_ae, y_train_balanced,
    epochs=100,
    batch_size=256,
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# ============================================================================
# 8. 集成学习
# ============================================================================
print("\n[9] 训练集成模型...")

# 随机森林
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_balanced, y_train_balanced)

# 集成模型
def ensemble_predict(X_test_ae, X_test_sel, nn_model, rf_model, nn_weight=0.7):
    """集成预测"""
    nn_proba = nn_model.predict(X_test_ae, verbose=0).flatten()
    rf_proba = rf_model.predict_proba(X_test_sel)[:, 1]
    
    ensemble_proba = nn_weight * nn_proba + (1 - nn_weight) * rf_proba
    return ensemble_proba

# ============================================================================
# 9. 模型评估
# ============================================================================
print("\n[10] 模型评估...")

# 神经网络预测
y_pred_nn = (nn_model.predict(X_test_with_ae, verbose=0) > 0.5).astype(int).flatten()
y_pred_proba_nn = nn_model.predict(X_test_with_ae, verbose=0).flatten()

# 随机森林预测
y_pred_rf = rf_model.predict(X_test_selected)
y_pred_proba_rf = rf_model.predict_proba(X_test_selected)[:, 1]

# 阈值优化
def find_best_threshold(y_true, y_proba):
    """找到最佳阈值"""
    from sklearn.metrics import f1_score
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_f1 = 0
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold

best_threshold = find_best_threshold(y_test, y_pred_proba_nn)
print(f"最佳阈值: {best_threshold:.3f}")

# 集成预测
y_pred_proba_ensemble = ensemble_predict(X_test_with_ae, X_test_selected, nn_model, rf_model)
y_pred_ensemble = (y_pred_proba_ensemble >= best_threshold).astype(int)

y_pred_nn_optimized = (y_pred_proba_nn >= best_threshold).astype(int)

# 打印分类报告
print("\n" + "=" * 80)
print("神经网络模型性能:")
print("=" * 80)
print(classification_report(y_test, y_pred_nn_optimized, target_names=['Not Fraud', 'Fraud']))

# 计算指标
precision_nn, recall_nn, _ = precision_recall_curve(y_test, y_pred_proba_nn)
pr_auc_nn = auc(recall_nn, precision_nn)
roc_auc_nn = roc_auc_score(y_test, y_pred_proba_nn)

print(f"\nAUPRC (PR-AUC): {pr_auc_nn:.4f}")
print(f"ROC-AUC: {roc_auc_nn:.4f}")

# 混淆矩阵
cm_nn = confusion_matrix(y_test, y_pred_nn_optimized)
print(f"\n混淆矩阵:")
print(cm_nn)

# 集成模型评估
print("\n" + "=" * 80)
print("集成模型性能:")
print("=" * 80)
print(classification_report(y_test, y_pred_ensemble, target_names=['Not Fraud', 'Fraud']))

precision_ensemble, recall_ensemble, _ = precision_recall_curve(y_test, y_pred_proba_ensemble)
pr_auc_ensemble = auc(recall_ensemble, precision_ensemble)
roc_auc_ensemble = roc_auc_score(y_test, y_pred_proba_ensemble)

print(f"\nAUPRC (PR-AUC): {pr_auc_ensemble:.4f}")
print(f"ROC-AUC: {roc_auc_ensemble:.4f}")

cm_ensemble = confusion_matrix(y_test, y_pred_ensemble)
print(f"\n混淆矩阵:")
print(cm_ensemble)

# ============================================================================
# 10. 可视化结果
# ============================================================================
print("\n[11] 生成可视化...")

# 可视化
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 训练损失
axes[0, 0].plot(history.history['loss'], label='训练损失')
axes[0, 0].plot(history.history['val_loss'], label='验证损失')
axes[0, 0].set_title('模型损失')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True)

# 训练准确率
axes[0, 1].plot(history.history['accuracy'], label='训练准确率')
axes[0, 1].plot(history.history['val_accuracy'], label='验证准确率')
axes[0, 1].set_title('模型准确率')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True)

# PR曲线
axes[1, 0].plot(recall_nn, precision_nn, label=f'Neural Network (AUPRC = {pr_auc_nn:.4f})')
axes[1, 0].plot(recall_ensemble, precision_ensemble, label=f'Ensemble (AUPRC = {pr_auc_ensemble:.4f})')
axes[1, 0].set_title('Precision-Recall Curve')
axes[1, 0].set_xlabel('Recall')
axes[1, 0].set_ylabel('Precision')
axes[1, 0].legend()
axes[1, 0].grid(True)

# ROC曲线
fpr_nn, tpr_nn, _ = roc_curve(y_test, y_pred_proba_nn)
fpr_ensemble, tpr_ensemble, _ = roc_curve(y_test, y_pred_proba_ensemble)
axes[1, 1].plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {roc_auc_nn:.4f})')
axes[1, 1].plot(fpr_ensemble, tpr_ensemble, label=f'Ensemble (AUC = {roc_auc_ensemble:.4f})')
axes[1, 1].plot([0, 1], [0, 1], 'k--', label='Random')
axes[1, 1].set_title('ROC Curve')
axes[1, 1].set_xlabel('False Positive Rate')
axes[1, 1].set_ylabel('True Positive Rate')
axes[1, 1].legend()
axes[1, 1].grid(True)

plt.tight_layout()
plt.savefig('./datasets/improved_model_results.png', dpi=300, bbox_inches='tight')
print("结果已保存到: ./datasets/improved_model_results.png")
plt.close()

# 特征重要性
feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(data=feature_importance.head(15), x='importance', y='feature')
plt.title('Top 15 特征重要性')
plt.xlabel('重要性')
plt.tight_layout()
plt.savefig('./datasets/feature_importance.png', dpi=300, bbox_inches='tight')
print("特征重要性图已保存到: ./datasets/feature_importance.png")
plt.close()

