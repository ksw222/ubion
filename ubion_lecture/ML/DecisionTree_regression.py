import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ====== 옵션 ======
USE_PIPELINE = True         # 파이프라인 사용 여부
USE_GRIDSEARCH = True       # 그리드서치 사용 여부
USE_CV = True               # 교차검증 사용 여부
CV_FOLDS = 5                # 교차검증 폴드 수

# ====== 데이터 로드 및 분할 ======
data = fetch_california_housing()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

param_grid = {
        "max_depth": [None, 2, 4, 6],
        "min_samples_split": [2, 4, 8]
    }

from sklearn.tree import DecisionTreeRegressor
estimator = DecisionTreeRegressor()
search = GridSearchCV(estimator, param_grid, cv=CV_FOLDS, n_jobs=-1)
search.fit(X_train, y_train)
best_model = search.best_estimator_
print("[GridSearch] Best Params:", search.best_params_)
print(best_model.feature_importances_)
print(data.feature_names)

import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
# ====== 의사결정나무 시각화 ======
print("\n[의사결정나무 시각화]")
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