from dotenv import load_dotenv
import os
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 문자열 템플릿 정의
system_template = """
당신은 창의적이고 재미있는 3행시 작성 전문가입니다. 
주어진 단어의 각 글자를 첫 글자로 하여  '{주제}' 주제의 3행시를 만들어주세요.

다음 규칙을 따라주세요:
1. 각 행은 주어진 단어의 각 글자로 시작해야 합니다.
2. 각 행이 의미있고 연결된 내용이 되도록 작성하세요.
3. 유머러스하고 창의적으로 작성하세요.
4. 한국어로 작성하고, 각 행 앞에 해당 글자를 표시하세요.

형식:
{단어}의 첫 글자: 메시지
{단어}의 둘째 글자: 메시지  
{단어}의 셋째 글자: 메시지

주어진 단어: {단어}
주어진 주제: {주제}
"""

human_template = """{단어}로 재미있는 3행시를 만들어주세요"""

# 템플릿 wrapping
system_prompt_template = PromptTemplate.from_template(system_template)
human_prompt_template = PromptTemplate.from_template(human_template)

# 프롬프트 템플릿 생성
system_message_prompt = SystemMessagePromptTemplate(prompt=system_prompt_template)
human_message_prompt = HumanMessagePromptTemplate(prompt=human_prompt_template)

# ChatPromptTemplate으로 묶기
prompt = ChatPromptTemplate.from_messages([
    system_message_prompt,
    human_message_prompt
])

# 체인 실행 함수
def run_chain(input_text, input_keyword):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.9)
    parser = StrOutputParser()
    chain = prompt | llm | parser
    return chain.invoke({
        "단어": input_text,
        "주제": input_keyword
    })

# 사용자 입력 루프
while True:
    input_text = input("3행시로 만들 단어 입력해주세요 (종료: q): ")
    if input_text.lower() == "q":
        print("3행시 종료")
        break
    input_keyword = input("3행시의 주제를 정해주세요: ")
    poem = run_chain(input_text, input_keyword)
    print("\n📜 생성된 3행시:\n", poem)
