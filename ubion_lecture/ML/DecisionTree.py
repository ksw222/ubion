import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report,recall_score, precision_score, f1_score, roc_auc_score

# ====== 옵션 ======
USE_PIPELINE = False         # 파이프라인 사용 여부
USE_GRIDSEARCH = True       # 그리드서치 사용 여부
USE_CV = True               # 교차검증 사용 여부
CV_FOLDS = 5                # 교차검증 폴드 수

# ====== 데이터 로드 및 분할 ======
data = load_iris()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ====== 모델/파이프라인 정의 ======
if USE_PIPELINE:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("dt", DecisionTreeClassifier(random_state=42)),
    ])
    estimator = pipe
    param_grid = {
        "dt__max_depth": [None, 2, 4, 6],
        "dt__min_samples_split": [2, 4, 8],
        "dt__criterion": ["gini", "entropy"],
    }
else:
    estimator = DecisionTreeClassifier(random_state=42)
    param_grid = {
        "max_depth": [None, 2, 4, 6],
        "min_samples_split": [2, 4, 8],
        "criterion": ["gini", "entropy"],
    }

# ====== 그리드서치 적용 ======
if USE_GRIDSEARCH:
    search = GridSearchCV(estimator, param_grid, cv=CV_FOLDS, n_jobs=-1)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print("[GridSearch] Best Params:", search.best_params_)
else:
    estimator.fit(X_train, y_train)
    best_model = estimator

# ====== 교차검증 적용 ======
if USE_CV:
    if USE_GRIDSEARCH:
        model_for_cv = search.best_estimator_
    else:
        model_for_cv = estimator
    cv_scores = cross_val_score(model_for_cv, X_train, y_train, cv=CV_FOLDS)
    print(f"[CV] 평균 정확도: {cv_scores.mean():.4f} (std: {cv_scores.std():.4f})")

# ====== 테스트셋 평가 ======
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
recall = recall_score(y_test, y_pred,average='macro')
precision = precision_score(y_test, y_pred,average='macro')
f1score = f1_score(y_test, y_pred,average='macro')
# rac = roc_auc_score(y_test, y_pred,average='macro',multi_class='ovo')
print(f"\n[테스트셋 정확도]: {acc:.4f}")
print(recall)
print(precision)
print(f1score)
# print(rac)

print("\n[분류 리포트]\n", classification_report(y_test, y_pred, target_names=data.target_names))

# ====== 주요 옵션/설정 출력 ======
print("\n--- 옵션/설정 요약 ---")
print(f"파이프라인 사용: {USE_PIPELINE}")
print(f"그리드서치 사용: {USE_GRIDSEARCH}")
print(f"교차검증 사용: {USE_CV}") 
print(model_for_cv.feature_importances_)
print(data.feature_names)

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
# ====== 의사결정나무 시각화 ======
print("\n[의사결정나무 시각화]")
if USE_PIPELINE:
    dt_model = best_model.named_steps["dt"]
else:
    dt_model = best_model

plt.figure(figsize=(12, 8))
plot_tree(
    dt_model,
    feature_names=data.feature_names,
    class_names=data.target_names,
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree Visualization")
plt.show()