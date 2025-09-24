import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import fetch_california_housing

# 1) 데이터 준비
data = fetch_california_housing()
X = data.data
y = data.target

# 2) 모델 학습
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 3) SHAP explainer 생성 (TreeExplainer)
explainer = shap.TreeExplainer(model)

# 4) SHAP 값 계산
shap_values = explainer.shap_values(X)

# 5) 시각화
# 요약 플롯: 전체 데이터에서 각 특성의 중요도와 방향성 확인
shap.summary_plot(shap_values, X, feature_names=feature_names)

# 한 개 인스턴스의 특성별 기여도 확인
shap.force_plot(explainer.expected_value, shap_values[0], X[0], feature_names=feature_names)