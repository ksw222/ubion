# TensorBoard 대신 matplotlib로 모든 것을 시각화하는 버전

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, History
import tensorflow as tf
import numpy as np

# 사용자 정의 히스토리 콜백
class DetailedHistory(tf.keras.callbacks.Callback):
    def __init__(self):
        self.epoch_data = []
        
    def on_epoch_end(self, epoch, logs=None):
        self.epoch_data.append({
            'epoch': epoch,
            'loss': logs.get('loss'),
            'accuracy': logs.get('accuracy'),
            'val_loss': logs.get('val_loss'),
            'val_accuracy': logs.get('val_accuracy')
        })

# 데이터 준비
breast_cancer = load_breast_cancer()
X, y = breast_cancer.data, breast_cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 모델 구축
model = Sequential([
    Dense(64, input_dim=30, activation='relu'),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 콜백 설정
history_callback = DetailedHistory()
early_stopping = EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

# 모델 훈련
print("모델 훈련 중...")
history = model.fit(
    X_train_scaled, y_train,
    batch_size=32,
    epochs=100,
    validation_data=(X_test_scaled, y_test),
    callbacks=[history_callback, early_stopping, reduce_lr],
    verbose=1
)

# 예측
y_pred = model.predict(X_test_scaled)
y_pred_classes = (y_pred > 0.5).astype(int).flatten()

# 시각화
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(16, 12))

# 1. 훈련 히스토리 - 정확도
plt.subplot(2, 3, 1)
plt.plot(history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
plt.title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. 훈련 히스토리 - 손실
plt.subplot(2, 3, 2)
plt.plot(history.history['loss'], 'b-', label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
plt.title('Model Loss Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# 3. 혼동 행렬
plt.subplot(2, 3, 3)
cm = confusion_matrix(y_test, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'],
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# 4. 예측 확률 분포
plt.subplot(2, 3, 4)
plt.hist(y_pred[y_test == 0], bins=30, alpha=0.7, label='Malignant', color='red')
plt.hist(y_pred[y_test == 1], bins=30, alpha=0.7, label='Benign', color='blue')
plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
plt.title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. 특성 중요도 (가중치 크기 기준)
plt.subplot(2, 3, 5)
weights = model.layers[0].get_weights()[0]
feature_importance = np.mean(np.abs(weights), axis=1)
top_features_idx = np.argsort(feature_importance)[-10:]
top_features = [breast_cancer.feature_names[i] for i in top_features_idx]
top_importance = feature_importance[top_features_idx]

plt.barh(range(len(top_features)), top_importance, color='skyblue')
plt.yticks(range(len(top_features)), top_features)
plt.title('Top 10 Feature Importance\n(Based on Weight Magnitude)', fontsize=14, fontweight='bold')
plt.xlabel('Average Absolute Weight')
plt.grid(True, alpha=0.3)

# 6. 모델 성능 메트릭
plt.subplot(2, 3, 6)
from sklearn.metrics import precision_score, recall_score, f1_score

metrics = {
    'Accuracy': history.history['val_accuracy'][-1],
    'Precision': precision_score(y_test, y_pred_classes),
    'Recall': recall_score(y_test, y_pred_classes),
    'F1-Score': f1_score(y_test, y_pred_classes)
}

bars = plt.bar(metrics.keys(), metrics.values(), 
               color=['lightcoral', 'lightblue', 'lightgreen', 'gold'])
plt.title('Final Model Performance Metrics', fontsize=14, fontweight='bold')
plt.ylabel('Score')
plt.ylim(0, 1)

# 막대 위에 값 표시
for bar, value in zip(bars, metrics.values()):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('breast_cancer_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 상세 결과 출력
print("\n" + "="*60)
print("최종 모델 성능 보고서")
print("="*60)
print(f"테스트 정확도: {metrics['Accuracy']:.4f}")
print(f"정밀도: {metrics['Precision']:.4f}")
print(f"재현율: {metrics['Recall']:.4f}")
print(f"F1 점수: {metrics['F1-Score']:.4f}")
print("\n분류 보고서:")
print(classification_report(y_test, y_pred_classes, target_names=['Malignant', 'Benign']))
print("\n그래프가 'breast_cancer_analysis.png' 파일로 저장되었습니다.")