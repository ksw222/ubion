import asyncio
import pandas as pd
from langchain_community.document_loaders import WebBaseLoader
from datetime import datetime
import re
import warnings

# === 주식 기술적 분석 관련 사이트 URL 모음 ===
TECHNICAL_ANALYSIS_SITES = {
    "global": [
        "https://stockcharts.com/",
        "https://www.tradingview.com/",
        "https://www.investing.com/technical/",
        "https://www.prorealtime.com/en/",
        "https://zerodha.com/varsity/module/technical-analysis/",
        "https://www.cmcmarkets.com/en-gb/trading-guides/technical-indicators"
    ],
    "korean": [
        "https://kr.tradingview.com/",
        "https://kr.investing.com/technical/indices-indicators",
        "https://www.paxnet.co.kr/",
        "http://data.krx.co.kr/",
        "https://www.fnguide.com/"
    ],
    "blogs_and_guides": [
        "https://blog.naver.com/kihyun113/222898232520",  # RSI 지표 활용법
        "https://blog.naver.com/parkjongpir/222234341982",  # 보조지표 정리
        "https://contents.premium.naver.com/yonseident/ysdent/contents/241109181740264ic",  # S+R+M 조합
        "https://blog.okfngroup.com/content/how-to-read-the-rsi-indicator"  # RSI 지표 보는 법
    ]
}

# 1. 기술 분석 사이트 로딩
def load_technical_analysis_site(url, description=""):
    """기술적 분석 사이트를 안전하게 로드하는 함수"""
    try:
        loader = WebBaseLoader(url)
        loader.requests_kwargs = {
            'headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            },
            'timeout': 10,
            # WebBaseLoader의 verify_ssl 파라미터를 사용하거나
            # requests_kwargs에 verify 키를 직접 추가할 수 있습니다.
            'verify': True
        }
        docs = loader.load()
        print(f"✅ {description} ({url}): 로드 성공 - {len(docs)}개 문서, {len(docs[0].page_content)}자")
        return docs
    except Exception as e:
        print(f"❌ {description} ({url}): 로드 실패 - {str(e)}")
        return None

# --- 예제 실행 ---
# 'korean' 섹션의 사이트 두 개를 예시로 로드합니다.
# 딕셔너리에서 URL과 설명을 가져와서 함수에 전달합니다.
example_sites = [
    ("https://kr.investing.com/technical/indices-indicators", "인베스팅닷컴 기술 지표"),
    ("https://www.paxnet.co.kr/", "팍스넷")
]

print("--- 예제 사이트 로딩 시작 ---")
for url, description in example_sites:
    docs = load_technical_analysis_site(url, description)
    if docs:
        # 내용 미리보기
        print(f"  내용 미리보기: {docs[0].page_content[:100].strip()}...")
    print("-" * 20)
print("--- 예제 사이트 로딩 완료 ---")