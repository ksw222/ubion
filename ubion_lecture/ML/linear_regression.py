import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.datasets import load_diabetes
from statsmodels.stats.outliers_influence import variance_inflation_factor


# 사이킷런에서하는건 다 똑같음
# 선언 -> 모델핏선정

# 1. 데이터 로드 및 전처리

diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target
# print(diabetes)

# 학습/테스트 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 모델 정의 및 학습
models = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0), # 알파 => 하이퍼파라미터 : 옵션같은거
    'Lasso': Lasso(alpha=0.1)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    results[name] = {
        'model': model,
        'r2': r2,
        'mse': mse,
        'coef': model.coef_,
        'intercept': model.intercept_,
        'y_pred': y_pred
    }
    print(f"[{name}] R^2: {r2:.4f}, MSE: {mse:.2f}")
    print(f"  Coef: {model.coef_}")
    print(f"  Intercept: {model.intercept_:.2f}\n")


# 3. 예측 결과 시각화
plt.figure(figsize=(10, 6))
plt.plot(y_test, label='True', marker='o', linestyle='')
for name in models.keys():
    plt.plot(results[name]['y_pred'], label=f'{name} Pred', alpha=0.7)
plt.title('Comparison of Diabetes Progress Prediction Results')
plt.xlabel('Sample Index')
plt.ylabel('Disease Progression')
plt.legend()
plt.tight_layout()
plt.show()

# 4. 계수 비교 시각화
coefs = np.vstack([results[name]['coef'] for name in models.keys()])
labels = X.columns
x = np.arange(len(labels))
width = 0.25

plt.figure(figsize=(10, 5))
for i, name in enumerate(models.keys()):
    plt.bar(x + i*width, coefs[i], width, label=name)
plt.xticks(x + width, labels, rotation=45)
plt.ylabel('Coefficient')
plt.title('Compare Coefficient Between Models')
plt.legend()
plt.tight_layout()
plt.show()

# 5. 요약
print('--- 모델별 성능 요약 ---')
for name in models.keys():
    print(f"{name}: R^2={results[name]['r2']:.4f}, MSE={results[name]['mse']:.2f}")


# 6. 다중공선성(VIF) 분석
print('\n--- 다중공선성(VIF) 분석 ---')
vif_data = pd.DataFrame()
vif_data['feature'] = X.columns
vif_data['VIF'] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
print(vif_data)

print("\nVIF 해석:")
print("- VIF > 10: 심각한 다중공선성 의심")
print("- VIF > 5: 다중공선성 주의 필요")
print("- VIF < 5: 일반적으로 문제 없음")
