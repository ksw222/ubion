import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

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
        ("rf", RandomForestClassifier(random_state=42)),
    ])
    estimator = pipe
    param_grid = {
        "rf__n_estimators": [50, 100],
        "rf__max_depth": [None, 2, 4, 6],
        "rf__min_samples_split": [2, 4, 8],
        "rf__criterion": ["gini", "entropy"],
    }
else:
    estimator = RandomForestClassifier(random_state=42)
    dt_estimator = DecisionTreeClassifier(random_state=42)
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [None, 2, 4, 6],
        "min_samples_split": [2, 4, 8],
        "criterion": ["gini", "entropy"],
    }

    dt_param_grid={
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

    dt_search = GridSearchCV(dt_estimator, dt_param_grid, cv=CV_FOLDS, n_jobs=-1)
    dt_search.fit(X_train, y_train)
    dt_best_model = dt_search.best_estimator_
    print("[GridSearch] Best Params:", search.best_params_)


else:
    estimator.fit(X_train, y_train)
    best_model = estimator

# ====== 교차검증 적용 ======
if USE_CV:
    if USE_GRIDSEARCH:
        model_for_cv = search.best_estimator_
        dt_model_for_cv = dt_search.best_estimator_
    else:
        model_for_cv = estimator
    cv_scores = cross_val_score(model_for_cv, X_train, y_train, cv=CV_FOLDS)
    dt_cv_scores = cross_val_score(dt_model_for_cv, X_train, y_train, cv=CV_FOLDS)
    print(f"[CV] 평균 정확도: {cv_scores.mean():.4f} (std: {cv_scores.std():.4f})")
    print(f"[dt_CV] 평균 정확도: {dt_cv_scores.mean():.4f} (std: {dt_cv_scores.std():.4f})")
    
# ====== 테스트셋 평가 ======
y_pred = best_model.predict(X_test)
dt_y_pred = dt_best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
dt_acc = accuracy_score(y_test, dt_y_pred)
print(f"\n[테스트셋 정확도]: {acc:.4f}")
print(f"\n[dt_테스트셋 정확도]: {dt_acc:.4f}")
print("\n[분류 리포트]\n", classification_report(y_test, y_pred, target_names=data.target_names))
print("\n[dt_분류 리포트]\n", classification_report(y_test, dt_y_pred, target_names=data.target_names))

# ====== 주요 옵션/설정 출력 ======
print("\n--- 옵션/설정 요약 ---")
print(f"파이프라인 사용: {USE_PIPELINE}")
print(f"그리드서치 사용: {USE_GRIDSEARCH}")
print(f"교차검증 사용: {USE_CV}") 
print(f"랜덤포레스트 피쳐중요도:{model_for_cv.feature_importances_}")
print(f"의사결정나무 피쳐중요도:{dt_model_for_cv.feature_importances_}")