import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# ====== 옵션 ======
USE_PIPELINE = True         # 파이프라인 사용 여부
USE_GRIDSEARCH = True       # 그리드서치 사용 여부
USE_CV = True               # 교차검증 사용 여부
CV_FOLDS = 5                # 교차검증 폴드 수

df = pd.read_csv("data/Iris.csv", encoding="utf-8")
# print(df.head())

# X = df[["SepalLengthCm" , "SepalWidthCm" , "PetalLengthCm", "PetalWidthCm"]]
X = df.drop(["Id", "Species"] , axis=1)
# print(X)
y = df['Species']

# 학습/테스트 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 랜덤으로 뽑은걸 고정, 그대로 유지시켜주는게 random_state

# print(y_train.value_counts())

# lr = LogisticRegression()
# model = lr.fit(X_train, y_train)
# print(model.coef_)

# ====== 모델/파이프라인 정의 ======
# if USE_PIPELINE:
#     pipe = Pipeline([
#         ("scaler", StandardScaler()),
#         ("clf", LogisticRegression(max_iter=200, multi_class="auto", solver="lbfgs")),
#     ])
#     estimator = pipe
#     param_grid = {
#         "clf__C": [0.01, 0.1, 1, 10],
#         "clf__penalty": ["l2"],
#     }
# else:
#     estimator = LogisticRegression(max_iter=200, multi_class="auto", solver="lbfgs")
#     param_grid = {
#         "C": [0.01, 0.1, 1, 10],
#         "penalty": ["l2"],
#     }

# # ====== 그리드서치 적용 ======
# if USE_GRIDSEARCH:
#     search = GridSearchCV(estimator, param_grid, cv=CV_FOLDS, n_jobs=-1)
#     search.fit(X_train, y_train)
#     best_model = search.best_estimator_
#     print("[GridSearch] Best Params:", search.best_params_)
# else:
#     estimator.fit(X_train, y_train)
#     best_model = estimator

# # ====== 교차검증 적용 ======
# if USE_CV:
#     if USE_GRIDSEARCH:
#         model_for_cv = search.best_estimator_
#     else:
#         model_for_cv = estimator
#     cv_scores = cross_val_score(model_for_cv, X_train, y_train, cv=5)
#     print(f"[CV] 평균 정확도: {cv_scores.mean():.4f} (std: {cv_scores.std():.4f})")



lr = LogisticRegression(solver="liblinear")
# cv_scores = cross_val_score(lr, X_train, y_train, cv=5) # 모델, 피쳐, 레이블, 폴드 수
# print(cv_scores.mean())

param_grid = {
        "C": [0.01, 0.1, 1, 10], #C 대문자로 적어야됨
        "penalty": ["l2"],
    }
search = GridSearchCV(lr, param_grid, cv=5, n_jobs=-1)
# print(search)
search.fit(X_train, y_train)
best_params = search.best_params_
print(best_params)
best_model = search.best_estimator_
# GridSearchCV : 그리드서치하는데 교차검증함 CV --> cross validation

# ====== 테스트셋 평가 ======
y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n[테스트셋 정확도]: {acc:.4f}")
print("\n[분류 리포트]\n", classification_report(y_test, y_pred, target_names=["Iris-setosa", "Iris-versicolor","Iris-virginica"]))

# ====== 주요 옵션/설정 출력 ======
print("\n--- 옵션/설정 요약 ---")
print(f"파이프라인 사용: {USE_PIPELINE}")
print(f"그리드서치 사용: {USE_GRIDSEARCH}")
print(f"교차검증 사용: {USE_CV}") 