# 완전한 FAISS HNSW 시스템 - 실제 PDF 데이터 활용 (HNSW 명시적 구현 + Gemini 임베딩)

import os
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import faiss
# uv add faiss-cpu 이 코드로 다운로드

# LangChain 관련 임포트
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from dotenv import load_dotenv
import os
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

google_embedding = GoogleGenerativeAIEmbeddings

loader = PyPDFLoader("documents/기술적차트분석이론및방법.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, #1000개 토큰
        chunk_overlap=200,
        length_function=len,
    )

chunks = text_splitter.split_documents(docs)
print(f"총 {len(chunks)} 개의 청크 생성됨")