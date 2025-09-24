import base64
from pathlib import Path
import mimetypes
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# 환경변수 로드 및 모델 초기화
load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# 한글 출력 시스템 프롬프트 + LCEL 체인
image_prompt = ChatPromptTemplate.from_messages([
    ("system", "당신은 이미지 기술적 차트 분석을 통해 20년이상 경력의 주식분석 전문가입니다. 투자의견에 대한 모든 응답은 반드시 한글로 작성해주세요."),
    ("human", [
        {"type": "text", "text": "{text}"},
        {"type": "image_url", "image_url": "{image_url}"}
    ])
])

# LCEL 체인 구성
image_chain = image_prompt | llm | StrOutputParser()

def analyze_url_image(url, text="이미지를 한글로 설명해주세요."):
    """URL 이미지 분석"""
    return image_chain.invoke({"text": text, "image_url": url})

def analyze_local_image(image_path, text="이미지를 한글로 설명해주세요."):
    """로컬 이미지 분석"""
    # 파일을 Base64로 인코딩
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    
    # MIME 타입 설정
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "application/octet-stream" # Fallback
    # 체인 실행
    return image_chain.invoke({
        "text": text,
        "image_url": f"data:{mime_type};base64,{encoded}"
    })

# answer = analyze_url_image(url="https://picsum.photos/400/300")
# print(answer)

answer = analyze_local_image("images/chart.png")
print(answer)