from langchain_community.document_loaders import WebBaseLoader

#1. 기본사용법
loader = WebBaseLoader("https://python.langchain.com/docs/integrations/document_loaders/web_base/")
docs = loader.load()

print(f"문서 개수: {len(docs)}")
print(f"제목: {docs[0].metadata.get('title', 'N/A')}")
print(f"언어: {docs[0].metadata.get('language', 'N/A')}")
print(f"내용 (처음 200자): {docs[0].page_content[:200]}")
print()

# 2. SSL 검증 우회 설정
print("=== 2. SSL 검증 우회 설정 ===")
loader_ssl = WebBaseLoader("https://www.iana.org/domains/reserved")
loader_ssl.requests_kwargs = {'verify': False}
docs_ssl = loader_ssl.load()
print("SSL 검증 우회로 문서 로드 완료")
print()

# 3. 여러 웹페이지 동시 로드
print("=== 3. 여러 웹페이지 동시 로드 ===")
urls = [
    "https://www.example.com/",
    "https://httpbin.org/html"
]

loader_multiple = WebBaseLoader(urls)
loader_multiple.requests_per_second = 2  # 초당 최대 2개 요청

docs_multiple = loader_multiple.load()
print(f"로드된 문서 개수: {len(docs_multiple)}")
for i, doc in enumerate(docs_multiple):
    print(f"문서 {i+1}: {doc.metadata.get('source', 'N/A')}")
print()


import asyncio
# import nest_asyncio
from langchain_community.document_loaders import WebBaseLoader

# 5. XML 파서 사용
print("=== 5. XML 파서 사용 ===")
# XML 파일 로드 예제 (실제 XML URL 사용)
xml_loader = WebBaseLoader("https://httpbin.org/xml")
xml_loader.default_parser = "xml"
try:
    xml_docs = xml_loader.load()
    print(f"XML 문서 로드 완료: {len(xml_docs)}개")
    print(f"XML 내용 (처음 200자): {xml_docs[0].page_content[:200]}")
except Exception as e:
    print(f"XML 로드 중 오류: {e}")
print()

# 6. Lazy Loading (메모리 효율적)
print("=== 6. Lazy Loading ===")
loader_lazy = WebBaseLoader("https://www.example.com/")

pages = []
for doc in loader_lazy.lazy_load():
    pages.append(doc)
    print(f"Lazy load로 문서 로드: {doc.metadata.get('title', 'N/A')}")
print()

# 7. 비동기 Lazy Loading
async def async_lazy_load_example():
    print("=== 7. 비동기 Lazy Loading ===")
    loader_async_lazy = WebBaseLoader("https://www.example.com/")

    pages_async = []
    async for doc in loader_async_lazy.alazy_load():
        pages_async.append(doc)
        print(f"Async lazy load로 문서 로드: {doc.metadata.get('title', 'N/A')}")

    return pages_async

# 비동기 lazy loading 실행

pages_async = asyncio.run(async_lazy_load_example())
print()