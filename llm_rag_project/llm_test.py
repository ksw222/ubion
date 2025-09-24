from langchain_google_genai import ChatGoogleGenerativeAI

# 모델 초기화 (API 키 포함)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key="AIzaSyCTJ9DA0QFO0v7GiQHvcAWPPjard0UPTYo"  # 실제 API 키로 교체
)

# 질문하기
# question = "파이썬이 뭐야?"
# answer = llm.invoke(question)
# print(answer.content)

# # 여러 질문 연속으로
# questions = [
#     "안녕하세요!",
#     "오늘 날씨 어때요?",
#     "파이썬 코딩 팁 알려주세요"
# ]

for q in questions:
    response = llm.invoke(q)
    print(f"Q: {q}")
    print(f"A: {response.content}\n")


messages = [
    ("system", "Translate the user sentence to French."),
    ("human", "I love programming."),
]

print(llm.invoke(messages).content)