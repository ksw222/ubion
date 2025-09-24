# 환경변수 로드
from dotenv import load_dotenv
load_dotenv()

# 필요한 라이브러리 임포트
from langchain_core.runnables import RunnableParallel, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser

import os

google_api_key = os.environ.get('GOOGLE_API_KEY')
# print(google_api_key)

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0.5)
# 답변 = llm.invoke("llm 모델이란??")
# print(답변.content)

keyword_template = ChatPromptTemplate.from_messages([
    ("system", "다음 텍스트에서 핵심 키워드 3-5개를 추출해주세요."),
    ("human", "{text}")
])

strparser = StrOutputParser()

keyword_chain = keyword_template | llm | strparser


# 감성 분석 체인
sentiment_prompt = ChatPromptTemplate.from_messages([
    ("system", "다음 텍스트의 감정을 분석하고 '긍정적', '부정적', '중립적' 중 하나로 분류해주세요. 분류 결과만 반환하세요."),
    ("human", "{text}")
])

sentiment_chain = sentiment_prompt | llm | strparser


# 요약 체인
summary_prompt = ChatPromptTemplate.from_messages([
    ("system",  "다음 텍스트를 2-3문장으로 요약해주세요."),
    ("human", "{text}")
])

summary_chain = summary_prompt | llm | strparser

# 키워드 추출함수
def extract_keyword(text):
    result = keyword_chain.invoke({"text":text})
    # print(result)
    keywords = [keyword.strip() for keyword in result.split(',')]
    # print(keywords)
    return keywords

# 감정 분석 함수  
def extract_sentiment(text):
    """텍스트의 감정을 분석하는 함수"""
    result = sentiment_chain.invoke({"text": text}).strip()
    print(result)
    return result

# 요약 함수
def extract_summary(text):
    """텍스트를 요약하는 함수"""
    result = summary_chain.invoke({"text": text})
    print(result)
    return result

keyword_runnable = RunnableLambda(extract_keyword)
sentiment_runnable = RunnableLambda(extract_sentiment)
summary_runnable = RunnableLambda(extract_summary)

parallel_chain = RunnableParallel({
    "keyword":keyword_runnable,
    "sentiment":sentiment_runnable,
    "summary":summary_runnable
})

extract_summary(
    '''
손흥민이 토트넘을 떠나기로 결정한 것에 대한 영국 현지에서의 관심도 이어지고 있다.
손흥민은 2일 서울 IFC 더포럼에서 열린 2025 쿠팡플레이시리즈 기자회견에서 "올 여름 팀을 떠나기로 결정했다"고 이야기했다. 손흥민은 지난 2015년부터 토트넘에서 활한 가운데 10년 만의 결별을 앞두고 있다.
손흥민은 "떠나겠다고 결정한 지는 좀 오래됐다. 축구를 하면서 가장 어려운 결정 중 하나였다"며 "유로파리그에서 우승하면서 이룰 수 있는 것과 할 수 있는 것을 다 했다고 생각한 것이 컸다. 새로운 환경이 필요하고 새로운 동기와 함께 다시 시작하려고 한다. 변화가 필요한 시점이었다. 작별에도 좋은 시기가 있다고 생각하는데 지금이 그때라고 생각했다"고 언급했다.
영국 어슬레틱은 3일 '토트넘 팬들은 주장 손흥민이 올 여름 팀을 떠난다는 소식에 충격을 받았다. 어쩌다 이런 일이 발생했나'라며 '프랭크 감독이 포스테코글루 감독의 후임 감독으로 토트넘을 맡은 후 손흥민을 포함해 핵심 선수들과 이야기를 나눴다. 손흥민은 프랭크 감독에게 떠나고 싶다는 의사를 전달했다. 다른 선수들은 떠나고 싶다는 의사를 나타내지 않았다'고 전했다.
이 매체는 '지난 12개월 동안 손흥민의 토트넘 활약이 끝날 조짐이 보였다. 손흥민은 지난 1월 토트넘이 계약 기간 1년 연장 옵션을 발동하기 전에 계약 기간이 6개월 밖에 남지 않았다. 토트넘의 계약 기간 1년 연장 옵션 발동은 손흥민의 미래에 대한 의문을 일시적으로 해소했을 뿐이었다. 토트넘이 장기 계약을 체결하지 않았기 때문에 손흥민이 팀을 떠날 가능성을 열어두게 됐다'는 뜻을 나타냈다.
영국 스퍼스웹은 3일 '토트넘의 프랭크 감독은 손흥민과 함께하고 싶어했지만 프랭크 감독은 손흥민의 결정을 지지했다. 프랭크 감독은 불과 며칠 전 손흥민이 클럽에 남기로 결정한다면 중요한 역할을 맡게 될 것이라고 언급했다'고 전했다.
프랭크 감독은 손흥민이 토트넘을 떠나리고 한 결정에 대해 "개인적으로 손흥민과 함께하고 싶다. 훌륭한 사람이자 훌륭한 선수다. 손흥민은 토트넘에서 10년을 보냈고 단순한 10년이 아니라 정말 놀라운 10년이었다. 모든 면에서 진정한 토트넘의 레전드다. 손흥민은 프리미어리그에서 윙어로 활약한 선수 중 최고 선수 중 한 명이라고 생각한다"는 뜻을 나타냈다.
'''
)

result = parallel_chain.invoke({"text":text})

print(result["keyword"])
print(result)