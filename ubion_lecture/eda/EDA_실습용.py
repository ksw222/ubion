import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform 
import seaborn as sns

from sklearn.preprocessing import LabelEncoder



# 한글 폰트 설정 (필요시)
if platform.system() == 'Windows':
    font_path = 'C:/Windows/Fonts/malgun.ttf'
    fontprop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.family'] = fontprop.get_name()
elif platform.system() == 'Darwin':  # Mac OS
    plt.rcParams['font.family'] = 'AppleGothic'
    fontprop = fm.FontProperties(fname='/System/Library/Fonts/AppleGothic.ttf')
else:  # Linux 등
    plt.rcParams['font.family'] = 'NanumGothic'  # 설치 필요할 수 있음
    fontprop = fm.FontProperties(fname='/usr/share/fonts/truetype/nanum/NanumGothic.ttf')


def load_sample_data():
    """샘플 타이타닉 데이터 생성 (실제 환경에서는 csv 파일 로드)"""
    np.random.seed(42)
    
    # 실제 타이타닉 데이터 패턴을 모방한 샘플 데이터 생성
    n_passengers = 891
    
    sibsp_probs = np.array([0.68, 0.23, 0.07, 0.016, 0.018, 0.005, 0.001])
    sibsp_probs = sibsp_probs / sibsp_probs.sum()
    parch_probs = np.array([0.76, 0.13, 0.08, 0.005, 0.004, 0.005, 0.001])
    parch_probs = parch_probs / parch_probs.sum()

    data = {
        'passenger_id': range(1, n_passengers + 1),
        'survived': np.random.choice([0, 1], size=n_passengers, p=[0.62, 0.38]),
        'pclass': np.random.choice([1, 2, 3], size=n_passengers, p=[0.24, 0.21, 0.55]),
        'sex': np.random.choice(['male', 'female'], size=n_passengers, p=[0.65, 0.35]),
        'age': np.random.normal(29.7, 14.5, n_passengers).clip(0, 80),
        'sibsp': np.random.choice([0, 1, 2, 3, 4, 5, 8], size=n_passengers, p=sibsp_probs),
        'parch': np.random.choice([0, 1, 2, 3, 4, 5, 6], size=n_passengers, p=parch_probs),
        'fare': np.random.gamma(2, 15, n_passengers).clip(0, 500),
        'embarked': np.random.choice(['C', 'Q', 'S'], size=n_passengers, p=[0.19, 0.09, 0.72])
    }
    
    df = pd.DataFrame(data)

    le = LabelEncoder()
    le.fit(df['sex'])
    df['numeric_sex'] = le.transform(df['sex'])

    
    # 결측치 추가 (실제 데이터 패턴 모방)
    age_missing_idx = np.random.choice(df.index, size=int(0.2 * len(df)), replace=False)
    df.loc[age_missing_idx, 'age'] = np.nan
    
    embarked_missing_idx = np.random.choice(df.index, size=2, replace=False)
    df.loc[embarked_missing_idx, 'embarked'] = np.nan
    
    # 생존율을 더 현실적으로 조정
    # 여성, 1등급, 어린이의 생존율을 높게 조정
    for idx in df.index:
        survival_prob = 0.38  # 기본 생존율
        
        if df.loc[idx, 'sex'] == 'female':
            survival_prob += 0.35
        if df.loc[idx, 'pclass'] == 1:
            survival_prob += 0.25
        elif df.loc[idx, 'pclass'] == 2:
            survival_prob += 0.1
        if not pd.isna(df.loc[idx, 'age']) and df.loc[idx, 'age'] < 16:
            survival_prob += 0.2
            
        df.loc[idx, 'survived'] = np.random.choice([0, 1], p=[1-min(survival_prob, 0.95), 
                                                              min(survival_prob, 0.95)])
    
    return df



def basic_data_overview(df):
    """1단계: 데이터 기본 정보 확인"""
    print("="*60)
    print("1단계: 데이터 기본 정보 확인")
    print("="*60)
    
    print(f"데이터 형태: {df.shape}")
    print(f"전체 행 수: {df.shape[0]}, 전체 열 수: {df.shape[1]}")
    
    print("\n=== 데이터 미리보기 ===")
    print(df.head())
    
    print("\n=== 데이터 타입 정보 ===")
    print(df.dtypes)
    
    print(f"\n메모리 사용량: {df.memory_usage(deep=True).sum() / 1024:.2f} KB")
    
    print("\n=== 상세 정보 ===")
    print(df.info())
    
    print("\n=== 수치형 변수 기술통계량 ===")
    print(df.describe())
    
    print("\n=== 범주형 변수 기술통계량 ===")
    print(df.describe(include=['object']))


def data_quality_check(df):
    """2단계: 데이터 품질 점검"""
    print("\n" + "="*60)
    print("2단계: 데이터 품질 점검")
    print("="*60)
    
    # 결측치 분석
    print("=== 결측치 현황 ===")
    missing_data = df.isnull().sum()
    missing_percent = 100 * missing_data / len(df)
    missing_table = pd.DataFrame({
        '결측치 개수': missing_data,
        '결측치 비율(%)': missing_percent
    })
    missing_summary = missing_table[missing_table['결측치 개수'] > 0].sort_values('결측치 개수', ascending=False)
    if len(missing_summary) > 0:
        print(missing_summary)
    else:
        print("결측치가 없습니다.")
    
    # 중복값 확인
    duplicates = df.duplicated().sum()
    print(f"\n중복 행 개수: {duplicates}")
    
    # 고유값 확인
    print("\n=== 변수별 고유값 개수 ===")
    for col in df.columns:
        unique_count = df[col].nunique()
        print(f"{col}: {unique_count}개")
        
        if unique_count <= 10 and df[col].dtype in ['object', 'int64'] and col != 'passenger_id':
            print(f"  고유값: {sorted(df[col].dropna().unique())}")
    
    # 결측치 시각화
    missing_data_viz = df.isnull().sum()
    missing_data_viz = missing_data_viz[missing_data_viz > 0]
    if len(missing_data_viz) > 0:
        plt.figure(figsize=(10, 6))
        plt.bar(missing_data_viz.index, missing_data_viz.values, color='coral')
        plt.title('변수별 결측치 개수', fontsize=14, fontproperties=fontprop)
        plt.xlabel('변수명', fontproperties=fontprop)
        plt.ylabel('결측치 개수', fontproperties=fontprop)
        plt.xticks(rotation=45)
        # 한글 폰트 적용
        for label in plt.gca().get_xticklabels():
            label.set_fontproperties(fontprop)
        plt.tight_layout()
        plt.show()


def target_variable_analysis(df):
    """3단계: 타겟 변수 분석"""
    print("\n" + "="*60)
    print("3단계: 타겟 변수 (생존 여부) 분석")
    print("="*60)
    
    survival_counts = df['survived'].value_counts()
    survival_props = df['survived'].value_counts(normalize=True)
    # print(survival_counts)
    # print(survival_props)
    
    print("생존 여부 분포:")
    print(f"사망 (0): {survival_counts[0]}명 ({survival_props[0]:.2%})")
    print(f"생존 (1): {survival_counts[1]}명 ({survival_props[1]:.1%})")
    
    # 타겟 변수 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 막대 그래프
    survival_counts.plot(kind='bar', ax=axes[0], color=['lightcoral', 'lightblue'])
    axes[0].set_title('생존 여부 분포', fontsize=14, fontproperties=fontprop)
    axes[0].set_xlabel('생존 여부', fontproperties=fontprop)
    axes[0].set_ylabel('인원 수', fontproperties=fontprop)
    axes[0].set_xticklabels(['사망', '생존'], rotation=0)
    # 한글 폰트 적용
    for label in axes[0].get_xticklabels():
        label.set_fontproperties(fontprop)
    
    # 파이 차트
    axes[1].pie(survival_counts.values, labels=['사망', '생존'], autopct='%1.1f%%',
                colors=['lightcoral', 'lightblue'])
    axes[1].set_title('생존 여부 비율', fontsize=14, fontproperties=fontprop)
    
    plt.tight_layout()
    plt.show()


def univariate_analysis(df):
    """4단계: 단변량 분석"""
    print("\n" + "="*60)
    print("4단계: 단변량 분석")
    print("="*60)
    
    # 수치형 변수들
    numeric_cols = ['age', 'fare', 'sibsp', 'parch']
    
    print("=== 수치형 변수 분석 ===")
    # 분포 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, col in enumerate(numeric_cols):
        # 히스토그램
        df[col].hist(bins=30, alpha=0.7, ax=axes[i], color='skyblue', edgecolor='black')
        axes[i].set_title(f'{col.title()} 분포', fontsize=12, fontproperties=fontprop)
        axes[i].set_xlabel(col, fontproperties=fontprop)
        axes[i].set_ylabel('빈도', fontproperties=fontprop)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 기술통계량 상세 분석
    print("\n=== 수치형 변수 상세 통계 ===")
    for col in numeric_cols:
        print(f"\n{col.upper()} 통계:")
        data = df[col].dropna()
        print(f"  평균: {data.mean():.2f}")
        print(f"  중앙값: {data.median():.2f}")
        print(f"  표준편차: {data.std():.2f}")
        print(f"  최솟값: {data.min():.2f}")
        print(f"  최댓값: {data.max():.2f}")
        print(f"  25% 분위수: {data.quantile(0.25):.2f}")
        print(f"  75% 분위수: {data.quantile(0.75):.2f}")
    
    # 범주형 변수들
    categorical_cols = ['pclass', 'sex', 'embarked']
    
    print("\n=== 범주형 변수 분석 ===")
    # 각 범주형 변수의 분포
    for col in categorical_cols:
        print(f"\n{col.upper()} 분포:")
        value_counts = df[col].value_counts()
        value_props = df[col].value_counts(normalize=True)
        
        for idx, count in value_counts.items():
            print(f"  {idx}: {count}명 ({value_props[idx]:.1%})")
    
    # 범주형 변수 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, col in enumerate(categorical_cols):
        df[col].value_counts().plot(kind='bar', ax=axes[i], color='lightgreen')
        axes[i].set_title(f'{col.title()} 분포', fontsize=12, fontproperties=fontprop)
        axes[i].set_xlabel(col, fontproperties=fontprop)
        axes[i].set_ylabel('인원 수', fontproperties=fontprop)
        axes[i].tick_params(axis='x', rotation=45)
        # 한글 폰트 적용
        for label in axes[i].get_xticklabels():
            label.set_fontproperties(fontprop)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def bivariate_analysis(df):
    """5단계: 이변량 분석"""
    print("\n" + "="*60)
    print("5단계: 이변량 분석")
    print("="*60)
    
    categorical_cols = ['pclass', 'sex', 'embarked']
    numeric_cols = ['age', 'fare', 'sibsp', 'parch']
    
    # 타겟 변수와 범주형 변수 관계
    print("=== 범주별 생존율 분석 ===")
    
    for col in categorical_cols:
        print(f"\n{col.upper()}별 생존율:")
        survival_by_cat = df.groupby(col)['survived'].agg(['count', 'sum', 'mean'])
        survival_by_cat.columns = ['총 인원', '생존자 수', '생존율']
        survival_by_cat['생존율'] = survival_by_cat['생존율'].apply(lambda x: f"{x:.1%}")
        print(survival_by_cat)
    
    # 범주형 변수별 생존율 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, col in enumerate(categorical_cols):
        survival_rate = df.groupby(col)['survived'].mean()
        bars = survival_rate.plot(kind='bar', ax=axes[i], color='orange')
        axes[i].set_title(f'{col.title()}별 생존율', fontsize=12, fontproperties=fontprop)
        axes[i].set_xlabel(col, fontproperties=fontprop)
        axes[i].set_ylabel('생존율', fontproperties=fontprop)
        axes[i].tick_params(axis='x', rotation=45)
        # 한글 폰트 적용
        for label in axes[i].get_xticklabels():
            label.set_fontproperties(fontprop)
        axes[i].set_ylim(0, 1)
        axes[i].grid(True, alpha=0.3)
        
        # 생존율 수치 표시
        for j, v in enumerate(survival_rate.values):
            axes[i].text(j, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # 타겟 변수와 수치형 변수 관계
    print("\n=== 생존 여부별 수치형 변수 분석 ===")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, col in enumerate(numeric_cols):
        # 생존자와 사망자의 분포 비교
        survived = df[df['survived'] == 1][col].dropna()
        died = df[df['survived'] == 0][col].dropna()
        
        axes[i].hist(died, alpha=0.7, label='사망', bins=20, color='lightcoral')
        axes[i].hist(survived, alpha=0.7, label='생존', bins=20, color='lightblue')
        axes[i].set_title(f'생존 여부별 {col.title()} 분포', fontsize=12, fontproperties=fontprop)
        axes[i].set_xlabel(col, fontproperties=fontprop)
        axes[i].set_ylabel('빈도', fontproperties=fontprop)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 통계적 차이 확인
    print("\n=== 생존 여부별 수치형 변수 통계 ===")
    for col in numeric_cols:
        print(f"\n{col.upper()}:")
        survived_data = df[df['survived'] == 1][col].dropna()
        died_data = df[df['survived'] == 0][col].dropna()
        
        if len(survived_data) > 0 and len(died_data) > 0:
            print(f"  생존자 평균: {survived_data.mean():.2f}")
            print(f"  사망자 평균: {died_data.mean():.2f}")
            print(f"  차이: {survived_data.mean() - died_data.mean():.2f}")


def correlation_analysis(df):
    """6단계: 상관관계 분석"""
    print("\n" + "="*60)
    print("6단계: 상관관계 분석")
    print("="*60)
    
    numeric_cols = ['age', 'fare', 'sibsp', 'parch','numeric_sex', 'survived']
    
    # 수치형 변수들 간의 상관관계
    correlation_matrix = df[numeric_cols].corr()
    
    print("=== 상관관계 행렬 ===")
    print(correlation_matrix.round(3))
    
    # 상관관계 히트맵
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.3f', linewidths=0.5)
    plt.title('변수 간 상관관계', fontsize=14, fontproperties=fontprop)
    plt.tight_layout()
    plt.show()
    
    # 타겟 변수와의 상관관계 정렬
    target_corr = correlation_matrix['survived'].abs().sort_values(ascending=False)
    print(f"\n=== 생존 여부와의 상관관계 (절댓값 기준) ===")
    for var, corr in target_corr[1:].items():  # 자기 자신 제외
        print(f"{var}: {corr:.3f}")


def multivariate_analysis(df):
    """7단계: 다변량 분석"""
    print("\n" + "="*60)
    print("7단계: 다변량 분석")
    print("="*60)
    
    # 성별과 객실 등급에 따른 생존율
    print("=== 성별 × 객실 등급별 생존율 ===")
    survival_by_sex_class = df.groupby(['sex', 'pclass'])['survived'].agg(['count', 'mean'])
    survival_by_sex_class.columns = ['인원 수', '생존율']
    survival_by_sex_class['생존율'] = survival_by_sex_class['생존율'].apply(lambda x: f"{x:.1%}")
    print(survival_by_sex_class)
    
    # 피벗 테이블로 시각화
    pivot_table = df.pivot_table(values='survived', index='sex', columns='pclass', aggfunc='mean')
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot_table, annot=True, cmap='RdYlBu_r', fmt='.3f', 
                linewidths=0.5, cbar_kws={'label': '생존율'})
    plt.title('성별 × 객실 등급별 생존율', fontsize=14, fontproperties=fontprop)
    plt.xlabel('객실 등급', fontproperties=fontprop)
    plt.ylabel('성별', fontproperties=fontprop)
    plt.tight_layout()
    plt.show()
    
    # 나이 그룹 분석
    df['age_group'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], 
                            labels=['어린이(0-12)', '청소년(13-18)', '청년(19-35)', 
                                   '중년(36-60)', '노년(61+)'])
    
    print("\n=== 연령대별 생존율 ===")
    age_survival = df.groupby('age_group')['survived'].agg(['count', 'mean'])
    age_survival.columns = ['인원 수', '생존율']
    age_survival['생존율'] = age_survival['생존율'].apply(lambda x: f"{x:.1%}")
    print(age_survival)
    
    # 연령대별 생존율 시각화
    plt.figure(figsize=(10, 6))
    survival_by_age = df.groupby('age_group')['survived'].mean()
    bars = survival_by_age.plot(kind='bar', color='purple', alpha=0.7)
    plt.title('연령대별 생존율', fontsize=14, fontproperties=fontprop)
    plt.xlabel('연령대', fontproperties=fontprop)
    plt.ylabel('생존율', fontproperties=fontprop)
    plt.xticks(rotation=45)
    # 한글 폰트 적용
    for label in bars.get_xticklabels():
        label.set_fontproperties(fontprop)
    plt.grid(True, alpha=0.3)
    
    # 수치 표시
    for i, v in enumerate(survival_by_age.values):
        plt.text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def outlier_detection(df):
    """8단계: 이상치 탐지"""
    print("\n" + "="*60)
    print("8단계: 이상치 탐지")
    print("="*60)
    
    numeric_cols = ['age', 'fare', 'sibsp', 'parch']
    
    # 박스플롯을 이용한 이상치 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, col in enumerate(numeric_cols):
        df.boxplot(column=col, ax=axes[i])
        axes[i].set_title(f'{col.title()} 박스플롯', fontsize=12, fontproperties=fontprop)
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # IQR 방법으로 이상치 탐지
    print("=== IQR 방법을 이용한 이상치 탐지 ===")
    
    for col in numeric_cols:
        data = df[col].dropna()
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        
        print(f"\n{col.upper()}:")
        print(f"  하한: {lower_bound:.2f}, 상한: {upper_bound:.2f}")
        print(f"  이상치 개수: {len(outliers)}개")
        if len(outliers) > 0:
            print(f"  이상치 비율: {len(outliers)/len(data)*100:.1f}%")
            print(f"  이상치 범위: {outliers.min():.2f} ~ {outliers.max():.2f}")


def family_size_survival_analysis(df):
    """가족 규모별 생존율 분석 (SibSp + Parch + 1)"""
    print("\n" + "="*60)
    print("가족 규모별 생존율 분석")
    print("="*60)
    df['family_size'] = df['sibsp'] + df['parch'] + 1
    survival_by_family = df.groupby('family_size')['survived'].agg(['count', 'mean'])
    survival_by_family.columns = ['인원 수', '생존율']
    survival_by_family['생존율'] = survival_by_family['생존율'].apply(lambda x: f"{x:.1%}")
    print(survival_by_family)

    # 시각화
    plt.figure(figsize=(10, 6))
    survival_rate = df.groupby('family_size')['survived'].mean()
    bars = survival_rate.plot(kind='bar', color='teal', alpha=0.7)
    plt.title('가족 규모별 생존율', fontsize=14, fontproperties=fontprop)
    plt.xlabel('가족 규모', fontproperties=fontprop)
    plt.ylabel('생존율', fontproperties=fontprop)
    plt.xticks(rotation=0)
    for label in bars.get_xticklabels():
        label.set_fontproperties(fontprop)
    for i, v in enumerate(survival_rate.values):
        plt.text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.show()

def fare_quantile_survival_analysis(df, n=4):
    """요금 구간별 생존율 분석 (n분위로 나누어)"""
    print("\n" + "="*60)
    print(f"요금 {n}분위 구간별 생존율 분석")
    print("="*60)
    df[f'fare_q{n}'] = pd.qcut(df['fare'], n, labels=[f'Q{i+1}' for i in range(n)])
    survival_by_fare = df.groupby(f'fare_q{n}')['survived'].agg(['count', 'mean'])
    survival_by_fare.columns = ['인원 수', '생존율']
    survival_by_fare['생존율'] = survival_by_fare['생존율'].apply(lambda x: f"{x:.1%}")
    print(survival_by_fare)
    
    # 시각화
    plt.figure(figsize=(8, 6))
    survival_rate = df.groupby(f'fare_q{n}')['survived'].mean()
    bars = survival_rate.plot(kind='bar', color='navy', alpha=0.7)
    plt.title(f'요금 {n}분위 구간별 생존율', fontsize=14, fontproperties=fontprop)
    plt.xlabel('요금 분위', fontproperties=fontprop)
    plt.ylabel('생존율', fontproperties=fontprop)
    plt.xticks(rotation=0)
    for label in bars.get_xticklabels():
        label.set_fontproperties(fontprop)
    for i, v in enumerate(survival_rate.values):
        plt.text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.show()


def embarked_pclass_distribution(df):
    """탑승항구별 객실등급 분포 분석"""
    print("\n" + "="*60)
    print("탑승항구별 객실등급 분포 분석")
    print("="*60)
    embarked_pclass = pd.crosstab(df['embarked'], df['pclass'], normalize='index')
    print(embarked_pclass.applymap(lambda x: f"{x:.1%}"))

    # 시각화
    embarked_pclass.plot(kind='bar', stacked=True, figsize=(8, 6), colormap='Set2')
    plt.title('탑승항구별 객실등급 구성비', fontsize=14, fontproperties=fontprop)
    plt.xlabel('탑승항구', fontproperties=fontprop)
    plt.ylabel('비율', fontproperties=fontprop)
    plt.legend(title='객실등급', loc='best', prop=fontprop)
    plt.tight_layout()
    plt.show()



def generate_insights(df):
    """9단계: 인사이트 도출"""
    print("\n" + "="*60)
    print("9단계: EDA 결과 종합 및 인사이트")
    print("="*60)
    
    print("🔍 주요 발견사항:")
    print()
    
    # 1. 데이터 품질
    missing_summary = df.isnull().sum()
    missing_vars = missing_summary[missing_summary > 0]
    
    print("📊 데이터 품질:")
    if len(missing_vars) > 0:
        for var, count in missing_vars.items():
            percentage = count / len(df) * 100
            print(f"   - {var}: {count}개 결측치 ({percentage:.1f}%)")
    else:
        print("   - 결측치 없음")
    
    print(f"   - 중복값: {df.duplicated().sum()}개")
    print()
    
    # 2. 타겟 변수 특성
    survival_rate = df['survived'].mean()
    print(f"📈 타겟 변수 특성:")
    print(f"   - 전체 생존율: {survival_rate:.1%}")
    
    balance_ratio = min(df['survived'].value_counts()) / max(df['survived'].value_counts())
    if balance_ratio < 0.3:
        print("   - 클래스 불균형 심각")
    elif balance_ratio < 0.7:
        print("   - 클래스 불균형 존재하나 관리 가능")
    else:
        print("   - 클래스 균형 양호")
    print()
    
    # 3. 주요 패턴
    print("🎯 주요 패턴:")
    
    # 성별별 생존율
    sex_survival = df.groupby('sex')['survived'].mean()
    print(f"   - 성별: 여성 {sex_survival['female']:.1%} vs 남성 {sex_survival['male']:.1%}")
    
    # 객실 등급별 생존율
    class_survival = df.groupby('pclass')['survived'].mean()
    print(f"   - 객실등급: 1등급 {class_survival[1]:.1%}, 2등급 {class_survival[2]:.1%}, 3등급 {class_survival[3]:.1%}")
    
    # 연령대별 생존율 (이미 생성된 age_group 활용)
    if 'age_group' in df.columns:
        age_survival = df.groupby('age_group')['survived'].mean()
        max_survival_age = age_survival.idxmax()
        min_survival_age = age_survival.idxmin()
        print(f"   - 연령대: {max_survival_age} 최고({age_survival.max():.1%}), {min_survival_age} 최저({age_survival.min():.1%})")
    
    print()
    
    # 4. 모델링 시사점
    print("🚀 모델링을 위한 시사점:")
    print("   📋 전처리 필요사항:")
    if len(missing_vars) > 0:
        print("     - 결측치 처리 전략 수립")
    print("     - 범주형 변수 인코딩")
    
    # 이상치 확인
    numeric_cols = ['age', 'fare', 'sibsp', 'parch']
    outlier_vars = []
    for col in numeric_cols:
        data = df[col].dropna()
        Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
        IQR = Q3 - Q1
        outliers = data[(data < Q1 - 1.5*IQR) | (data > Q3 + 1.5*IQR)]
        if len(outliers) > 0:
            outlier_vars.append(col)
    
    if outlier_vars:
        print(f"     - 이상치 처리 ({', '.join(outlier_vars)})")
    
    print("     - 수치형 변수 정규화/표준화 고려")
    print()
    
    print("   🎯 특성 엔지니어링 아이디어:")
    print("     - 가족 크기 = SibSp + Parch + 1")
    print("     - 연령대 구간화")
    print("     - 요금 구간화")
    print("     - 호칭 추출 (Name에서)")
    print()
    
    print("   🔧 모델 선택 가이드:")
    print("     - 분류 문제로 접근")
    print("     - 트리 기반 모델 (범주형 변수 多)")
    print("     - 층화추출 교차검증 사용")
    print("     - 앙상블 방법 고려")

def run_complete_eda():
    """전체 EDA 프로세스 실행"""
    print("🎓 머신러닝을 위한 탐색적 데이터 분석 실습")
    print("=" * 80)
    
    # 데이터 로드
    df = load_sample_data()
    
    # 단계별 EDA 수행
    basic_data_overview(df)
    data_quality_check(df)
    target_variable_analysis(df)
    univariate_analysis(df)
    bivariate_analysis(df)
    correlation_analysis(df)
    multivariate_analysis(df)
    outlier_detection(df)
    
    # 추가 분석
    family_size_survival_analysis(df)
    fare_quantile_survival_analysis(df, n=4)  # 4분위
    fare_quantile_survival_analysis(df, n=5)  # 5분위
    embarked_pclass_distribution(df)
    
    generate_insights(df)
    
    print("\n" + "="*80)
    print("✅ EDA 완료! 이제 모델링 단계로 진행할 준비가 되었습니다.")
    print("="*80)
    
    return df



if __name__ == "__main__":
    df = load_sample_data()
    # print(df["survived"].head())
    # basic_data_overview(df)
    # data_quality_check(df)
    # target_variable_analysis(df)
    # univariate_analysis(df)
    # bivariate_analysis(df)
    # correlation_analysis(df)
    # multivariate_analysis(df)
    # outlier_detection(df)
    # family_size_survival_analysis(df)
    # fare_quantile_survival_analysis(df)
    # embarked_pclass_distribution(df)
    titanic_df = run_complete_eda()

