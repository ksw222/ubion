
from dotenv import load_dotenv
import os 
load_dotenv()
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Google API 키를 환경 변수에서 가져옵니다.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("환경 변수에 'GOOGLE_API_KEY'가 설정되어 있지 않습니다. .env 파일을 확인해 주세요.")

google_embedding = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=GOOGLE_API_KEY
)

INDEX_SAVE_PATH="faiss_hnsw_index_storage" 
# --- 3. RAG 체인 구성 ---
def run_rag_chain(question: str):
    """
    주어진 질문으로 FAISS에서 문맥을 검색하고, Gemini LLM을 통해 답변을 생성합니다.
    """
    # 3.1. 벡터 스토어에서 관련 문서 검색
    print(f"\n-> 질문에 대한 관련 문서 검색: '{question}'")
    loaded_vector_store = FAISS.load_local(
        INDEX_SAVE_PATH, 
        embeddings=google_embedding, 
        allow_dangerous_deserialization=True
    )
    print("-> 로드 완료.")
    retrieved_docs = loaded_vector_store.similarity_search(question, k=3)
    print(retrieved_docs)
    # 검색된 문서들의 내용을 하나의 문자열로 결합
    context_string = "\n\n".join([doc.page_content for doc in retrieved_docs])
    print(f"-> {len(retrieved_docs)}개의 문서에서 문맥 추출 완료.")

    # 3.2. Gemini 모델 및 프롬프트 설정
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    parser = StrOutputParser()

    # RAG를 위한 프롬프트 템플릿
    # 답변은 200자 이내로 간결하게 요약하도록 지시합니다.
    prompt = ChatPromptTemplate.from_messages([
        ("system","당신은 기술 문서를 요약하고 분석하는 전문가입니다. 아래 '문맥(Context)'의 정보를 활용하여 '질문'에 답변해 주세요. 답변은 논문 형식처럼 주요 개념을 설명하고, 관련된 수식이 있다면 LaTeX 형식으로 명확하게 제시해야 합니다. 답변은 반드시 200자 이내로 간결하고 요약된 내용이어야 합니다.\n\n문맥(Context):\n{context}"),
        ("human", "질문: {question}")
    ])
    
    # 3.3. RAG 체인 구성
    rag_chain = prompt | llm | parser

    # 3.4. RAG 체인 실행
    print("-> Gemini 모델을 호출하여 답변 생성 중...")
    answer = rag_chain.invoke({
        "context": context_string, 
        "question": question
    })
    
    return answer

answer = run_rag_chain("RSI")
print(answer)