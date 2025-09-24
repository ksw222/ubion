"""
금융 시계열 데이터를 위한 탐색적 데이터 분석(EDA) 실습 코드

Features:
- 주식, 원자재, 채권, 환율 등 다양한 금융 자산 분석
- 수익률, 변동성, 상관관계 등 금융 특화 지표
- GARCH 모델링, 구조적 변화 탐지
- 포트폴리오 최적화를 위한 인사이트

Author: ML Professor with 20+ years experience  
Date: 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta
import yfinance as yf
import matplotlib
import matplotlib.font_manager as fm

# 시계열 전용 라이브러리
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
from scipy.signal import correlate

warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_palette("husl")

font_path = 'C:/Windows/Fonts/malgun.ttf'
fontprop = fm.FontProperties(fname=font_path)
plt.rcParams['font.family'] = fontprop.get_name()
plt.rcParams['axes.unicode_minus'] = False

class FinancialTimeSeriesEDA:
    """금융 시계열 데이터 전용 EDA 클래스"""
    
    def __init__(self):
        self.data = {}
        self.tickers = {}
        self.analysis_results = {}
        
    def download_data(self, tickers_dict, period='5y'):
        """
        금융 데이터 다운로드
        
        Parameters:
        tickers_dict: dict, 티커와 이름의 딕셔너리
        period: str, 데이터 기간 ('1y', '2y', '5y', '10y', 'max')
        """
        print("🚀 금융 데이터 다운로드 시작...")
        print("=" * 60)
        
        self.tickers = tickers_dict
        successful_downloads = 0
        
        for ticker, name in tickers_dict.items():
            try:
                stock_data = yf.download(ticker, period=period, progress=False)
                if not stock_data.empty:
                    self.data[ticker] = stock_data
                    print(f"✅ {name} ({ticker}): {len(stock_data)}일 데이터 로드 완료")
                    successful_downloads += 1
                else:
                    print(f"❌ {name} ({ticker}): 데이터 없음")
            except Exception as e:
                print(f"❌ {name} ({ticker}): 오류 - {str(e)}")
        
        print(f"\n📊 총 {successful_downloads}/{len(tickers_dict)}개 자산 다운로드 완료")
        return self.data
    
    def basic_info_analysis(self, ticker):
        """기본 정보 분석"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        # MultiIndex 컬럼 처리
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # 'Low', 'High'가 DataFrame이면 첫 번째 컬럼만 사용
        for col in ['Low', 'High']:
            if isinstance(df[col], pd.DataFrame):
                df[col] = df[col].iloc[:, 0]
        name = self.tickers.get(ticker, ticker)
        
        print(f"📊 {name} ({ticker}) 기본 정보")
        print("=" * 60)
        
        # 기본 통계
        print(f"데이터 기간: {df.index.min().strftime('%Y-%m-%d')} ~ {df.index.max().strftime('%Y-%m-%d')}")
        print(f"총 관측치: {len(df):,}일")
        print(f"데이터 빈도: {self._infer_frequency(df.index)}")
        
        # 가격 정보
        start_price = float(df['Close'].iloc[0])
        end_price = float(df['Close'].iloc[-1])
        total_return = (end_price / start_price - 1) * 100
        
        print(f"\n💰 가격 정보:")
        print(f"  시작가: ${start_price:.2f}")
        print(f"  종료가: ${end_price:.2f}")
        print(f"  최고가: ${float(df['High'].max()):.2f}")
        print(f"  최저가: ${float(df['Low'].min()):.2f}")
        print(f"  총 수익률: {total_return:+.2f}%")
        
        # 거래량 정보
        avg_volume = df['Volume'].mean()
        print(f"\n📈 거래량 정보:")
        print(f"  평균 거래량: {avg_volume:,.0f}")
        print(f"  최대 거래량: {float(df['Volume'].max()):,.0f}")
        
        # 결측치 확인
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            print(f"\n⚠️ 결측치:")
            for col, count in missing_data[missing_data > 0].items():
                print(f"  {col}: {count}개 ({count/len(df)*100:.1f}%)")
        else:
            print(f"\n✅ 결측치 없음")
            
    def _infer_frequency(self, datetime_index):
        """데이터 빈도 추정"""
        if len(datetime_index) < 2:
            return "알 수 없음"
        
        diff = datetime_index[1] - datetime_index[0]
        if diff.days == 1:
            return "일별"
        elif diff.days == 7:
            return "주별"
        elif 28 <= diff.days <= 31:
            return "월별"
        else:
            return f"불규칙 (평균 {diff.days}일)"
    
    def price_analysis(self, ticker):
        """가격 및 수익률 분석"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        # MultiIndex 컬럼 처리
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # 'Low', 'High'가 DataFrame이면 첫 번째 컬럼만 사용
        for col in ['Low', 'High']:
            if isinstance(df[col], pd.DataFrame):
                df[col] = df[col].iloc[:, 0]
        name = self.tickers.get(ticker, ticker)
        
        # 수익률 계산
        returns = df['Close'].pct_change().dropna()
        log_returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(20, 12), constrained_layout=True)
        
        # 1. 가격 추이
        axes[0,0].plot(df.index, df['Close'], linewidth=1.5, label='종가')
        axes[0,0].fill_between(df.index, df['Low'].values, df['High'].values, alpha=0.3, label='고가-저가')
        axes[0,0].set_title(f'{name} 가격 추이', fontsize=14)
        axes[0,0].set_ylabel('가격 ($)')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. 거래량
        volume_ma = df['Volume'].rolling(20).mean()
        axes[0,1].bar(df.index, df['Volume'], alpha=0.7, width=1, label='거래량')
        axes[0,1].plot(df.index, volume_ma, color='red', linewidth=2, label='20일 평균')
        axes[0,1].set_title(f'{name} 거래량', fontsize=14)
        axes[0,1].set_ylabel('거래량')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 일간 수익률
        axes[1,0].plot(returns.index, returns*100, linewidth=0.8, alpha=0.7)
        axes[1,0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        axes[1,0].set_title(f'{name} 일간 수익률', fontsize=14)
        axes[1,0].set_ylabel('수익률 (%)')
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. 누적 수익률
        cumulative_returns = (1 + returns).cumprod()
        axes[1,1].plot(cumulative_returns.index, cumulative_returns, linewidth=1.5, color='green')
        axes[1,1].set_title(f'{name} 누적 수익률', fontsize=14)
        axes[1,1].set_ylabel('누적 수익률')
        axes[1,1].grid(True, alpha=0.3)
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        # 수익률 통계
        print(f"\n📈 {name} 수익률 통계:")
        print("=" * 50)
        print(f"평균 일간 수익률: {returns.mean()*100:.4f}%")
        print(f"수익률 표준편차: {returns.std()*100:.4f}%")
        print(f"연간 수익률: {returns.mean()*252*100:.2f}%")
        print(f"연간 변동성: {returns.std()*np.sqrt(252)*100:.2f}%")
        print(f"샤프 비율: {returns.mean()/returns.std()*np.sqrt(252):.3f}")
        
        # 분포 특성
        print(f"\n📊 분포 특성:")
        print(f"왜도 (Skewness): {returns.skew():.4f}")
        print(f"첨도 (Kurtosis): {returns.kurtosis():.4f}")
        
        # 극단값
        print(f"\n🎯 극단값:")
        print(f"최대 일간 수익률: {returns.max()*100:+.2f}%")
        print(f"최소 일간 수익률: {returns.min()*100:+.2f}%")
        print(f"VaR (95%): {np.percentile(returns*100, 5):.2f}%")
        print(f"VaR (99%): {np.percentile(returns*100, 1):.2f}%")
        
        return returns
    
    def stationarity_analysis(self, ticker):
        """정상성 분석"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        name = self.tickers.get(ticker, ticker)
        price_series = df['Close']
        returns = price_series.pct_change().dropna()
        
        print(f"\n🔍 {name} 정상성 검정:")
        print("=" * 50)
        
        # 가격 수준 ADF 검정
        adf_price = adfuller(price_series.dropna())
        print(f"\n📊 가격 수준 ADF 검정:")
        print(f"  ADF 통계량: {adf_price[0]:.4f}")
        print(f"  p-value: {adf_price[1]:.4f}")
        print(f"  결과: {'정상시계열' if adf_price[1] <= 0.05 else '비정상시계열'}")
        
        # 수익률 ADF 검정
        adf_returns = adfuller(returns)
        print(f"\n📊 수익률 ADF 검정:")
        print(f"  ADF 통계량: {adf_returns[0]:.4f}")
        print(f"  p-value: {adf_returns[1]:.4f}")
        print(f"  결과: {'정상시계열' if adf_returns[1] <= 0.05 else '비정상시계열'}")
        
        # KPSS 검정
        try:
            kpss_price = kpss(price_series.dropna(), regression='c')
            print(f"\n📊 가격 수준 KPSS 검정:")
            print(f"  KPSS 통계량: {kpss_price[0]:.4f}")
            print(f"  p-value: {kpss_price[1]:.4f}")
            print(f"  결과: {'정상시계열' if kpss_price[1] > 0.05 else '비정상시계열'}")
        except:
            print("\n⚠️ KPSS 검정 실행 불가")
        
        # 시각화
        fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
        
        # 원본 가격
        axes[0,0].plot(price_series.index, price_series)
        axes[0,0].set_title(f'{name} 가격 수준')
        axes[0,0].grid(True, alpha=0.3)
        
        # 수익률
        axes[0,1].plot(returns.index, returns*100)
        axes[0,1].set_title(f'{name} 수익률')
        axes[0,1].set_ylabel('수익률 (%)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 이동평균과 이동표준편차
        rolling_mean = price_series.rolling(60).mean()
        rolling_std = price_series.rolling(60).std()
        
        axes[1,0].plot(price_series.index, price_series, label='가격', alpha=0.7)
        axes[1,0].plot(rolling_mean.index, rolling_mean, label='60일 이동평균', color='red')
        axes[1,0].set_title('60일 이동평균')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        axes[1,1].plot(rolling_std.index, rolling_std, color='green')
        axes[1,1].set_title('60일 이동표준편차')
        axes[1,1].grid(True, alpha=0.3)
        
        # ACF/PACF
        if len(returns) > 50:
            plot_acf(returns, ax=axes[2,0], lags=min(40, len(returns)//4), alpha=0.05)
            axes[2,0].set_title('수익률 ACF')
            
            plot_pacf(returns, ax=axes[2,1], lags=min(20, len(returns)//8), alpha=0.05)
            axes[2,1].set_title('수익률 PACF')
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
    
    def volatility_analysis(self, ticker):
        """변동성 분석"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        name = self.tickers.get(ticker, ticker)
        returns = df['Close'].pct_change().dropna()
        
        print(f"\n🌊 {name} 변동성 분석:")
        print("=" * 50)
        
        # 다양한 기간 이동 변동성
        vol_30 = returns.rolling(30).std() * np.sqrt(252) * 100
        vol_60 = returns.rolling(60).std() * np.sqrt(252) * 100
        vol_90 = returns.rolling(90).std() * np.sqrt(252) * 100
        
        # 변동성 통계
        current_vol = vol_30.iloc[-1]
        avg_vol = vol_30.mean()
        vol_percentile = (vol_30 <= current_vol).mean() * 100
        
        print(f"현재 변동성 (30일): {current_vol:.2f}%")
        print(f"평균 변동성: {avg_vol:.2f}%")
        print(f"현재 변동성 백분위: {vol_percentile:.0f}%")
        
        # ARCH 효과 검정
        squared_returns = returns**2
        lb_test = acorr_ljungbox(squared_returns, lags=10, return_df=True)
        arch_effect = lb_test.iloc[-1]['lb_pvalue'] < 0.05
        
        print(f"\nARCH 효과 검정 (Ljung-Box):")
        print(f"  p-value: {lb_test.iloc[-1]['lb_pvalue']:.4f}")
        print(f"  ARCH 효과: {'존재' if arch_effect else '없음'}")
        
        # 시각화
        fig, axes = plt.subplots(3, 2, figsize=(18, 14), constrained_layout=True)
        
        # 수익률
        axes[0,0].plot(returns.index, returns*100, alpha=0.7, linewidth=0.8)
        axes[0,0].set_title(f'{name} 일간 수익률')
        axes[0,0].set_ylabel('수익률 (%)')
        axes[0,0].grid(True, alpha=0.3)
        
        # 절댓값 수익률
        axes[0,1].plot(returns.index, np.abs(returns)*100, alpha=0.7, color='red')
        axes[0,1].set_title('절댓값 수익률')
        axes[0,1].set_ylabel('|수익률| (%)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 이동 변동성
        axes[1,0].plot(vol_30.index, vol_30, label='30일', linewidth=1.5)
        axes[1,0].plot(vol_60.index, vol_60, label='60일', linewidth=1.5)
        axes[1,0].plot(vol_90.index, vol_90, label='90일', linewidth=1.5)
        axes[1,0].set_title('이동 변동성 (연환산)')
        axes[1,0].set_ylabel('변동성 (%)')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 제곱 수익률
        axes[1,1].plot(squared_returns.index, squared_returns, alpha=0.7, color='green')
        axes[1,1].set_title('제곱 수익률 (변동성 군집화)')
        axes[1,1].set_ylabel('수익률²')
        axes[1,1].grid(True, alpha=0.3)
        
        # 제곱수익률 ACF
        if len(squared_returns) > 20:
            plot_acf(squared_returns, ax=axes[2,0], lags=20, alpha=0.05)
            axes[2,0].set_title('제곱수익률 ACF')
        
        # 변동성 분포
        axes[2,1].hist(vol_30.dropna(), bins=30, alpha=0.7, color='purple', edgecolor='black')
        axes[2,1].axvline(current_vol, color='red', linestyle='--', linewidth=2, label=f'현재: {current_vol:.1f}%')
        axes[2,1].set_title('30일 이동 변동성 분포')
        axes[2,1].set_xlabel('변동성 (%)')
        axes[2,1].set_ylabel('빈도')
        axes[2,1].legend()
        axes[2,1].grid(True, alpha=0.3)
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        return vol_30
    
    def distribution_analysis(self, ticker):
        """수익률 분포 분석"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        name = self.tickers.get(ticker, ticker)
        returns = df['Close'].pct_change().dropna() * 100  # 백분율
        
        print(f"\n📊 {name} 수익률 분포 분석:")
        print("=" * 50)
        
        # 기본 통계
        print(f"평균: {returns.mean():.4f}%")
        print(f"표준편차: {returns.std():.4f}%")
        print(f"왜도: {returns.skew():.4f}")
        print(f"첨도: {returns.kurtosis():.4f}")
        
        # 정규성 검정
        jb_stat, jb_pvalue = stats.jarque_bera(returns)
        print(f"\nJarque-Bera 정규성 검정:")
        print(f"  통계량: {jb_stat:.4f}")
        print(f"  p-value: {jb_pvalue:.4f}")
        print(f"  결과: {'정규분포 아님' if jb_pvalue < 0.05 else '정규분포'}")
        
        # 백분위수
        percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
        pct_values = np.percentile(returns, percentiles)
        
        print(f"\n백분위수:")
        for p, v in zip(percentiles, pct_values):
            print(f"  {p:2d}%: {v:+6.2f}%")
        
        # 시각화
        fig, axes = plt.subplots(2, 3, figsize=(18, 12), constrained_layout=True)
        
        # 히스토그램과 정규분포
        axes[0,0].hist(returns, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='black')
        
        # 정규분포 곡선
        mu, sigma = returns.mean(), returns.std()
        x = np.linspace(returns.min(), returns.max(), 100)
        normal_curve = stats.norm.pdf(x, mu, sigma)
        axes[0,0].plot(x, normal_curve, 'r-', linewidth=2, label=f'정규분포 N({mu:.2f}, {sigma:.2f}²)')
        axes[0,0].set_title(f'{name} 수익률 분포')
        axes[0,0].set_xlabel('수익률 (%)')
        axes[0,0].set_ylabel('밀도')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Q-Q 플롯
        stats.probplot(returns, dist="norm", plot=axes[0,1])
        axes[0,1].set_title('Q-Q 플롯 (정규성)')
        axes[0,1].grid(True, alpha=0.3)
        
        # Box plot
        axes[0,2].boxplot(returns, vert=True)
        axes[0,2].set_title('Box Plot')
        axes[0,2].set_ylabel('수익률 (%)')
        axes[0,2].grid(True, alpha=0.3)
        
        # 연도별 분포
        returns_df = pd.DataFrame({'returns': returns, 'year': returns.index.year})
        unique_years = sorted(returns_df['year'].unique())
        recent_years = unique_years[-min(3, len(unique_years)):]  # 최근 3년
        
        for year in recent_years:
            year_returns = returns_df[returns_df['year'] == year]['returns']
            axes[1,0].hist(year_returns, bins=20, alpha=0.6, label=f'{year}', density=True)
        
        axes[1,0].set_title('연도별 수익률 분포')
        axes[1,0].set_xlabel('수익률 (%)')
        axes[1,0].set_ylabel('밀도')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 누적분포함수
        sorted_returns = np.sort(returns)
        cumulative_prob = np.arange(1, len(sorted_returns) + 1) / len(sorted_returns)
        axes[1,1].plot(sorted_returns, cumulative_prob, linewidth=2)
        axes[1,1].set_title('경험적 누적분포함수')
        axes[1,1].set_xlabel('수익률 (%)')
        axes[1,1].set_ylabel('누적확률')
        axes[1,1].grid(True, alpha=0.3)
        
        # 극단값 분석
        extreme_percentiles = [1, 5, 95, 99]
        extreme_values = np.percentile(returns, extreme_percentiles)
        colors = ['red', 'orange', 'orange', 'red']
        
        bars = axes[1,2].bar(range(len(extreme_percentiles)), extreme_values, color=colors, alpha=0.7)
        axes[1,2].set_title('극단 백분위수')
        axes[1,2].set_ylabel('수익률 (%)')
        axes[1,2].set_xticks(range(len(extreme_percentiles)))
        axes[1,2].set_xticklabels([f'{p}%' for p in extreme_percentiles])
        axes[1,2].grid(True, alpha=0.3)
        
        # 수치 표시
        for bar, value in zip(bars, extreme_values):
            height = bar.get_height()
            axes[1,2].text(bar.get_x() + bar.get_width()/2., height + (0.1 if height > 0 else -0.3),
                          f'{value:.2f}%', ha='center', va='bottom' if height > 0 else 'top')
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        return returns
    
    def outlier_detection(self, ticker):
        """이상치 탐지"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
            
        df = self.data[ticker]
        name = self.tickers.get(ticker, ticker)
        returns = df['Close'].pct_change().dropna() * 100
        
        print(f"\n🚨 {name} 이상치 탐지:")
        print("=" * 50)
        
        # 1. IQR 방법
        Q1, Q3 = returns.quantile(0.25), returns.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outliers_iqr = returns[(returns < lower_bound) | (returns > upper_bound)]
        
        # 2. Z-Score 방법 (3σ)
        mean_ret, std_ret = returns.mean(), returns.std()
        outliers_zscore = returns[np.abs(returns - mean_ret) > 3 * std_ret]
        
        # 3. Modified Z-Score
        median_ret = returns.median()
        mad = np.median(np.abs(returns - median_ret))
        modified_z_scores = 0.6745 * (returns - median_ret) / mad
        outliers_modified_z = returns[np.abs(modified_z_scores) > 3.5]
        
        print(f"이상치 탐지 결과:")
        print(f"  IQR 방법: {len(outliers_iqr)}개 ({len(outliers_iqr)/len(returns)*100:.2f}%)")
        print(f"  Z-Score (3σ): {len(outliers_zscore)}개 ({len(outliers_zscore)/len(returns)*100:.2f}%)")
        print(f"  Modified Z-Score: {len(outliers_modified_z)}개 ({len(outliers_modified_z)/len(returns)*100:.2f}%)")
        
        # 극단 이상치 (상위/하위 5개)
        if len(outliers_zscore) > 0:
            print(f"\n🔍 극단 이상치 (Z-Score 기준):")
            extreme_outliers = pd.concat([outliers_zscore.nlargest(5), outliers_zscore.nsmallest(5)])
            for date, value in extreme_outliers.sort_values().items():
                print(f"  {date.strftime('%Y-%m-%d')}: {value:+.2f}%")
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
        
        # 시계열 with 이상치
        axes[0,0].plot(returns.index, returns, alpha=0.7, linewidth=0.8, label='수익률')
        axes[0,0].scatter(outliers_zscore.index, outliers_zscore.values, 
                         color='red', s=30, label=f'이상치 ({len(outliers_zscore)}개)', alpha=0.8)
        axes[0,0].set_title(f'{name} 수익률과 이상치')
        axes[0,0].set_ylabel('수익률 (%)')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Box plot
        axes[0,1].boxplot(returns, vert=True)
        axes[0,1].set_title('Box Plot')
        axes[0,1].set_ylabel('수익률 (%)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 히스토그램 with 이상치
        axes[1,0].hist(returns, bins=50, alpha=0.7, color='lightblue', edgecolor='black')
        for outlier in outliers_zscore:
            axes[1,0].axvline(x=outlier, color='red', linestyle='--', alpha=0.7)
        axes[1,0].set_title('수익률 분포와 이상치')
        axes[1,0].set_xlabel('수익률 (%)')
        axes[1,0].set_ylabel('빈도')
        axes[1,0].grid(True, alpha=0.3)
        
        # Modified Z-Score
        axes[1,1].plot(returns.index, np.abs(modified_z_scores), alpha=0.7)
        axes[1,1].axhline(y=3.5, color='red', linestyle='--', linewidth=2, label='임계값 (3.5)')
        axes[1,1].set_title('Modified Z-Score')
        axes[1,1].set_ylabel('|Modified Z-Score|')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        return outliers_zscore
    
    def correlation_analysis(self, tickers_list):
        """다중 자산 상관관계 분석"""
        available_tickers = [t for t in tickers_list if t in self.data]
        
        if len(available_tickers) < 2:
            print("❌ 상관관계 분석을 위해서는 최소 2개 자산이 필요합니다.")
            return
        
        print(f"\n🔗 다중 자산 상관관계 분석:")
        print("=" * 50)
        
        # 수익률 데이터프레임 구성
        returns_df = pd.DataFrame()
        for ticker in available_tickers:
            returns_df[ticker] = self.data[ticker]['Close'].pct_change()
        
        returns_df = returns_df.dropna()
        
        # 상관관계 행렬
        correlation_matrix = returns_df.corr()
        print("상관관계 행렬:")
        print(correlation_matrix.round(3))
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
        
        # 상관관계 히트맵
        sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0,
                   square=True, ax=axes[0,0], fmt='.3f', linewidths=0.5)
        axes[0,0].set_title('수익률 상관관계')
        
        # 동적 상관관계 (이동 상관관계)
        if len(available_tickers) >= 2:
            rolling_corr = returns_df[available_tickers[0]].rolling(60).corr(returns_df[available_tickers[1]])
            axes[0,1].plot(rolling_corr.index, rolling_corr, linewidth=1.5)
            axes[0,1].set_title(f'{available_tickers[0]} vs {available_tickers[1]} 60일 이동 상관관계')
            axes[0,1].set_ylabel('상관계수')
            axes[0,1].grid(True, alpha=0.3)
        
        # 산점도 매트릭스 (처음 4개 자산만)
        scatter_tickers = available_tickers[:min(4, len(available_tickers))]
        if len(scatter_tickers) >= 2:
            scatter_data = returns_df[scatter_tickers] * 100
            axes[1,0].scatter(scatter_data.iloc[:,0], scatter_data.iloc[:,1], alpha=0.6)
            axes[1,0].set_xlabel(f'{scatter_tickers[0]} 수익률 (%)')
            axes[1,0].set_ylabel(f'{scatter_tickers[1]} 수익률 (%)')
            axes[1,0].set_title('수익률 산점도')
            axes[1,0].grid(True, alpha=0.3)
        
        # 상관관계 분포
        corr_values = correlation_matrix.values
        corr_upper_triangle = corr_values[np.triu_indices_from(corr_values, k=1)]
        
        axes[1,1].hist(corr_upper_triangle, bins=20, alpha=0.7, color='green', edgecolor='black')
        axes[1,1].axvline(np.mean(corr_upper_triangle), color='red', linestyle='--', 
                         linewidth=2, label=f'평균: {np.mean(corr_upper_triangle):.3f}')
        axes[1,1].set_title('상관계수 분포')
        axes[1,1].set_xlabel('상관계수')
        axes[1,1].set_ylabel('빈도')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        # 최고/최저 상관관계
        print(f"\n📊 상관관계 요약:")
        print(f"평균 상관계수: {np.mean(corr_upper_triangle):.3f}")
        print(f"최고 상관계수: {np.max(corr_upper_triangle):.3f}")
        print(f"최저 상관계수: {np.min(corr_upper_triangle):.3f}")
        
        return correlation_matrix, returns_df
    
    def risk_return_analysis(self, tickers_list):
        """위험-수익률 분석"""
        available_tickers = [t for t in tickers_list if t in self.data]
        
        if not available_tickers:
            print("❌ 분석할 데이터가 없습니다.")
            return
        
        print(f"\n💼 위험-수익률 분석:")
        print("=" * 50)
        
        # 수익률 데이터프레임 구성
        returns_df = pd.DataFrame()
        for ticker in available_tickers:
            returns_df[ticker] = self.data[ticker]['Close'].pct_change()
        
        returns_df = returns_df.dropna()
        
        # 연간 지표 계산
        annual_returns = returns_df.mean() * 252 * 100
        annual_volatility = returns_df.std() * np.sqrt(252) * 100
        sharpe_ratio = annual_returns / annual_volatility
        
        # 최대 낙폭 계산
        max_drawdowns = {}
        for ticker in available_tickers:
            cumulative = (1 + returns_df[ticker]).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_drawdowns[ticker] = drawdown.min() * 100
        
        # 결과 테이블
        risk_return_df = pd.DataFrame({
            '연간수익률(%)': annual_returns,
            '연간변동성(%)': annual_volatility,
            '샤프비율': sharpe_ratio,
            '최대낙폭(%)': pd.Series(max_drawdowns)
        })
        
        print("위험-수익률 프로파일:")
        print(risk_return_df.round(3))
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
        
        # 위험-수익률 산점도
        scatter = axes[0,0].scatter(annual_volatility, annual_returns, s=100, alpha=0.7, c=sharpe_ratio, cmap='viridis')
        for i, ticker in enumerate(available_tickers):
            axes[0,0].annotate(ticker, (annual_volatility.iloc[i], annual_returns.iloc[i]),
                              xytext=(5, 5), textcoords='offset points', fontsize=9)
        
        axes[0,0].set_xlabel('연간 변동성 (%)')
        axes[0,0].set_ylabel('연간 수익률 (%)')
        axes[0,0].set_title('위험-수익률 프로파일')
        axes[0,0].grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=axes[0,0], label='샤프 비율')
        
        # 샤프 비율 비교
        sharpe_ratio.plot(kind='bar', ax=axes[0,1], color='skyblue', alpha=0.8)
        axes[0,1].set_title('샤프 비율 비교')
        axes[0,1].set_ylabel('샤프 비율')
        axes[0,1].tick_params(axis='x', rotation=45)
        axes[0,1].grid(True, alpha=0.3)
        
        # 최대 낙폭 비교
        mdd_series = pd.Series(max_drawdowns)
        mdd_series.plot(kind='bar', ax=axes[1,0], color='red', alpha=0.8)
        axes[1,0].set_title('최대 낙폭 비교')
        axes[1,0].set_ylabel('최대 낙폭 (%)')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].grid(True, alpha=0.3)
        
        # 변동성별 수익률
        axes[1,1].bar(range(len(available_tickers)), annual_returns, alpha=0.8, color='green')
        axes[1,1].set_title('연간 수익률 비교')
        axes[1,1].set_ylabel('연간 수익률 (%)')
        axes[1,1].set_xticks(range(len(available_tickers)))
        axes[1,1].set_xticklabels(available_tickers, rotation=45)
        axes[1,1].grid(True, alpha=0.3)
        
        for ax in axes.flat:
            for label in ax.get_xticklabels():
                label.set_rotation(45)
        
        plt.show()
        
        return risk_return_df
    
    def comprehensive_analysis(self, ticker):
        """종합 분석 및 투자 인사이트"""
        if ticker not in self.data:
            print(f"❌ {ticker} 데이터가 없습니다.")
            return
        
        df = self.data[ticker]
        name = self.tickers.get(ticker, ticker)
        price_series = df['Close']
        returns = price_series.pct_change().dropna()
        
        print(f"\n🎯 {name} 종합 투자 인사이트:")
        print("=" * 60)
        
        # 기본 지표
        total_return = (price_series.iloc[-1] / price_series.iloc[0] - 1) * 100
        annual_return = returns.mean() * 252 * 100
        annual_vol = returns.std() * np.sqrt(252) * 100
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        
        # 위험 지표
        var_95 = np.percentile(returns * 100, 5)
        var_99 = np.percentile(returns * 100, 1)
        
        # 최대 낙폭
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min() * 100
        
        print(f"📈 수익성 지표:")
        print(f"  총 수익률: {total_return:+.2f}%")
        print(f"  연간 수익률: {annual_return:+.2f}%")
        print(f"  샤프 비율: {sharpe:.3f}")
        
        print(f"\n⚠️ 위험 지표:")
        print(f"  연간 변동성: {annual_vol:.2f}%")
        print(f"  VaR (95%): {var_95:.2f}%")
        print(f"  VaR (99%): {var_99:.2f}%")
        print(f"  최대 낙폭: {max_drawdown:.2f}%")
        
        # 기술적 분석
        ma_50 = price_series.rolling(50).mean()
        ma_200 = price_series.rolling(200).mean()
        
        current_price = price_series.iloc[-1]
        current_ma50 = ma_50.iloc[-1] if len(ma_50.dropna()) > 0 else current_price
        current_ma200 = ma_200.iloc[-1] if len(ma_200.dropna()) > 0 else current_price
        
        print(f"\n📊 기술적 분석:")
        print(f"  현재가: ${current_price:.2f}")
        print(f"  50일 이평: ${current_ma50:.2f}")
        print(f"  200일 이평: ${current_ma200:.2f}")
        
        if current_price > current_ma50 > current_ma200:
            trend = "강세 (상승 트렌드)"
        elif current_price < current_ma50 < current_ma200:
            trend = "약세 (하락 트렌드)"
        else:
            trend = "중립 (횡보)"
        
        print(f"  트렌드: {trend}")
        
        # 변동성 체제
        rolling_vol = returns.rolling(30).std() * np.sqrt(252) * 100
        current_vol = rolling_vol.iloc[-1] if len(rolling_vol.dropna()) > 0 else annual_vol
        vol_percentile = (rolling_vol <= current_vol).mean() * 100 if len(rolling_vol.dropna()) > 0 else 50
        
        print(f"\n🌊 변동성 분석:")
        print(f"  현재 변동성: {current_vol:.2f}%")
        print(f"  변동성 백분위: {vol_percentile:.0f}%")
        
        if vol_percentile > 80:
            vol_regime = "고변동성 (상위 20%)"
        elif vol_percentile > 60:
            vol_regime = "중고변동성"
        elif vol_percentile > 40:
            vol_regime = "중변동성"
        elif vol_percentile > 20:
            vol_regime = "중저변동성"
        else:
            vol_regime = "저변동성 (하위 20%)"
        
        print(f"  변동성 체제: {vol_regime}")
        
        # 투자 시사점
        print(f"\n💡 투자 시사점:")
        
        # 위험 등급
        if annual_vol < 15:
            risk_level = "저위험"
        elif annual_vol < 25:
            risk_level = "중위험"
        else:
            risk_level = "고위험"
        
        print(f"  위험 등급: {risk_level}")
        
        # 추천 투자 스타일
        if sharpe > 1.0 and max_drawdown > -20:
            style = "적극적 성장 투자"
        elif sharpe > 0.5:
            style = "균형 투자"
        else:
            style = "보수적 투자 또는 재검토 필요"
        
        print(f"  추천 스타일: {style}")
        
        # 포지션 사이징
        if annual_vol < 15:
            position_guide = "포트폴리오의 20-30%"
        elif annual_vol < 25:
            position_guide = "포트폴리오의 10-20%"
        else:
            position_guide = "포트폴리오의 5-10% (고위험)"
        
        print(f"  포지션 가이드: {position_guide}")
        
        # 주의사항
        print(f"\n⚠️ 주의사항:")
        warnings = []
        
        if max_drawdown < -30:
            warnings.append("과거 대폭락 경험 (30% 이상)")
        if annual_vol > 40:
            warnings.append("매우 높은 변동성")
        if sharpe < 0:
            warnings.append("음의 위험조정수익률")
        if len(rolling_vol.dropna()) > 30:
            recent_vol = rolling_vol.tail(30).mean()
            historical_vol = rolling_vol.mean()
            if recent_vol > historical_vol * 1.5:
                warnings.append("최근 변동성 급증")
        
        if warnings:
            for warning in warnings:
                print(f"  • {warning}")
        else:
            print("  • 특별한 주의사항 없음")
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'risk_level': risk_level,
            'trend': trend
        }

def run_sample_analysis():
    """샘플 분석 실행"""
    print("🎓 금융 시계열 데이터 EDA 실습")
    print("=" * 80)
    
    # EDA 객체 생성
    eda = FinancialTimeSeriesEDA()
    
    # 샘플 티커 정의
    sample_tickers = {
        'AAPL': 'Apple Inc.',
        'GOOGL': 'Alphabet Inc.',
        'MSFT': 'Microsoft Corp.',
        'TSLA': 'Tesla Inc.',
        '^GSPC': 'S&P 500',
        'GC=F': '금 선물',
        'CL=F': '원유 선물'
    }
    
    # 데이터 다운로드
    data = eda.download_data(sample_tickers, period='2y')
    
    if not data:
        print("❌ 데이터 다운로드에 실패했습니다.")
        return
    
    # 주요 분석 수행
    primary_ticker = 'AAPL'  # 주요 분석 대상
    
    if primary_ticker in data:
        print(f"\n🔍 {primary_ticker} 상세 분석 시작...")
        
        # 1. 기본 정보
        eda.basic_info_analysis(primary_ticker)
        
        # 2. 가격 및 수익률 분석
        returns = eda.price_analysis(primary_ticker)
        
        # 3. 정상성 분석
        eda.stationarity_analysis(primary_ticker)
        
        # 4. 변동성 분석
        volatility = eda.volatility_analysis(primary_ticker)
        
        # 5. 분포 분석
        distribution = eda.distribution_analysis(primary_ticker)
        
        # 6. 이상치 탐지
        outliers = eda.outlier_detection(primary_ticker)
        
        # 7. 종합 분석
        insights = eda.comprehensive_analysis(primary_ticker)
    
    # 다중 자산 분석
    available_tickers = list(data.keys())[:5]  # 처음 5개만
    
    if len(available_tickers) >= 2:
        print(f"\n🔗 다중 자산 분석...")
        
        # 상관관계 분석
        corr_matrix, returns_df = eda.correlation_analysis(available_tickers)
        
        # 위험-수익률 분석
        risk_return_stats = eda.risk_return_analysis(available_tickers)
    
    print(f"\n✅ 금융 시계열 EDA 완료!")
    print("=" * 80)
    
    return eda

def demo_crypto_analysis():
    """암호화폐 분석 데모"""
    print("\n🪙 암호화폐 시계열 분석 데모")
    print("=" * 60)
    
    crypto_tickers = {
        'BTC-USD': 'Bitcoin',
        'ETH-USD': 'Ethereum',
        'BNB-USD': 'Binance Coin',
        'ADA-USD': 'Cardano'
    }
    
    eda = FinancialTimeSeriesEDA()
    data = eda.download_data(crypto_tickers, period='1y')
    
    if 'BTC-USD' in data:
        eda.basic_info_analysis('BTC-USD')
        eda.volatility_analysis('BTC-USD')
        eda.comprehensive_analysis('BTC-USD')
    
    if len(data) >= 2:
        eda.correlation_analysis(list(data.keys()))
    
    return eda

def demo_commodity_analysis():
    """원자재 분석 데모"""
    print("\n🛢️ 원자재 시계열 분석 데모")
    print("=" * 60)
    
    commodity_tickers = {
        'GC=F': '금 선물',
        'SI=F': '은 선물', 
        'CL=F': '원유 선물',
        'NG=F': '천연가스 선물',
        'HG=F': '구리 선물'
    }
    
    eda = FinancialTimeSeriesEDA()
    data = eda.download_data(commodity_tickers, period='2y')
    
    if 'GC=F' in data:
        eda.basic_info_analysis('GC=F')
        eda.price_analysis('GC=F')
        eda.comprehensive_analysis('GC=F')
    
    if len(data) >= 2:
        eda.risk_return_analysis(list(data.keys()))
    
    return eda

def demo_forex_analysis():
    """외환 분석 데모"""
    print("\n💱 외환 시계열 분석 데모")
    print("=" * 60)
    
    forex_tickers = {
        'EURUSD=X': 'EUR/USD',
        'GBPUSD=X': 'GBP/USD',
        'USDJPY=X': 'USD/JPY',
        'USDKRW=X': 'USD/KRW'
    }
    
    eda = FinancialTimeSeriesEDA()
    data = eda.download_data(forex_tickers, period='1y')
    
    if 'EURUSD=X' in data:
        eda.basic_info_analysis('EURUSD=X')
        eda.distribution_analysis('EURUSD=X')
        eda.comprehensive_analysis('EURUSD=X')
    
    return eda

# 메인 실행 함수
if __name__ == "__main__":
    print("🚀 금융 시계열 EDA 실습 시작!")
    print("=" * 80)
    print("다음 중 선택하세요:")
    print("1. 기본 주식 분석 (run_sample_analysis)")
    print("2. 암호화폐 분석 (demo_crypto_analysis)")
    print("3. 원자재 분석 (demo_commodity_analysis)")
    print("4. 외환 분석 (demo_forex_analysis)")
    print("=" * 80)
    
    # 기본 분석 실행
    # eda_result = run_sample_analysis()
    
    print("\n📚 추가 분석을 원하시면 다음 함수들을 실행해보세요:")
    print("- demo_crypto_analysis()")
    # demo_crypto_analysis() # 추가 분석 하는거 이거 바꾸면 됨 
    print("- demo_commodity_analysis()") 
    demo_commodity_analysis()
    print("- demo_forex_analysis()")

# eda = FinancialTimeSeriesEDA()
# sample_tickers = {
#         'AAPL': 'Apple Inc.',
#         'GOOGL': 'Alphabet Inc.',
#         'MSFT': 'Microsoft Corp.',
#         'TSLA': 'Tesla Inc.',
#         '^GSPC': 'S&P 500',
#         'GC=F': '금 선물',
#         'CL=F': '원유 선물'
#     }
# data = eda.download_data(sample_tickers, period='5y')
# outliers = eda.outlier_detection('AAPL')

"""
사용 예제:

# 1. 기본 사용법
eda = FinancialTimeSeriesEDA()

tickers = {
    'AAPL': 'Apple Inc.',
    'MSFT': 'Microsoft Corp.',
    '^GSPC': 'S&P 500'
}

data = eda.download_data(tickers, period='5y')
eda.basic_info_analysis('AAPL')
eda.price_analysis('AAPL')
eda.volatility_analysis('AAPL')
eda.comprehensive_analysis('AAPL')

# 2. 다중 자산 비교
correlation_matrix, returns_df = eda.correlation_analysis(['AAPL', 'MSFT', '^GSPC'])
risk_return_stats = eda.risk_return_analysis(['AAPL', 'MSFT', '^GSPC'])

# 3. 특화 분석
outliers = eda.outlier_detection('AAPL')
distribution_stats = eda.distribution_analysis('AAPL')

# 4. 정상성 검정
eda.stationarity_analysis('AAPL')
"""