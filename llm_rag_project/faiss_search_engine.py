"""
FAISS HNSW 검색 엔진 (개선된 버전)
저장된 FAISS 인덱스를 로드하여 유사도 검색을 수행하는 시스템
"""

import os
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

# FAISS 라이브러리
import faiss

# LangChain 관련 라이브러리
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from dotenv import load_dotenv
load_dotenv()

class FAISSSearchEngine:
    """
    FAISS HNSW 검색 엔진 클래스
    저장된 FAISS 인덱스를 로드하여 유사도 검색 수행
    """
    
    def __init__(self):
        """
        검색 엔진 초기화 (경량 HuggingFace 모델만 사용)
        """
        print("🔍 FAISS 검색 엔진 초기화 (경량 모델 사용)")
        
        # 파일 경로 설정 (현재 폴더 기준)
        self.index_dir = Path("./faiss_index")  # 인덱스 폴더
        self.models_dir = Path("./models")      # 모델 저장 폴더
        self.results_dir = Path("./search_results")  # 검색 결과 저장 폴더
        
        # 결과 폴더 생성
        self.results_dir.mkdir(exist_ok=True)
        
        # HNSW 설정
        self.hnsw_config = {
            'M': 16,
            'efConstruction': 100,
            'efSearch': 50,
            'metric': faiss.METRIC_INNER_PRODUCT
        }
        
        # 임베딩 모델 초기화
        self._initialize_embeddings()
        
        # FAISS 인덱스 초기화
        self.faiss_index = None
        self.metadata = None
        
        print("   ✅ 검색 엔진 초기화 완료")
    
    def _initialize_embeddings(self):
        """경량 HuggingFace 임베딩 모델 초기화"""
        print("   🔄 경량 HuggingFace 임베딩 모델 초기화 중...")
        
        # 인덱스 구축기와 동일한 모델 사용
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        model_cache_dir = self.models_dir / "embedding_model"
        
        try:
            print(f"   🔍 경량 모델 로드 중: {model_name}")
            
            # 로컬에 저장된 모델이 있는지 확인
            if model_cache_dir.exists():
                print(f"   📁 로컬 모델 발견: {model_cache_dir}")
            else:
                print(f"   📁 모델을 {model_cache_dir}에 다운로드합니다")
                model_cache_dir.mkdir(parents=True, exist_ok=True)
            
            # 모델 로드
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                cache_folder=str(model_cache_dir),  # 동일한 위치에서 모델 로드
                model_kwargs={
                    'device': 'cpu',
                    'trust_remote_code': False
                },
                encode_kwargs={
                    'normalize_embeddings': True,
                    'batch_size': 32
                }
            )
            
            # 간단한 테스트
            print("   🧪 모델 테스트 중...")
            test_embedding = self.embeddings.embed_query("테스트")
            if test_embedding and len(test_embedding) > 0:
                print(f"   ✅ 경량 임베딩 모델 로드 완료 (차원: {len(test_embedding)})")
            else:
                raise Exception("임베딩 테스트 실패")
                
        except Exception as e:
            print(f"   ❌ 경량 임베딩 모델 로드 실패: {str(e)}")
            print("   💡 먼저 인덱스 구축기를 실행해서 모델을 다운로드하세요.")
            raise
    
    def load_index(self) -> bool:
        """저장된 FAISS 인덱스 로드"""
        try:
            # 인덱스 파일 존재 확인
            index_file = self.index_dir / "index.faiss"
            if not index_file.exists():
                print(f"   ❌ FAISS 인덱스 파일을 찾을 수 없습니다: {index_file}")
                print("   💡 먼저 인덱스 구축기를 실행하여 인덱스를 구축해주세요:")
                print("      python faiss_builder.py")
                return False
            
            print("📂 FAISS HNSW 인덱스 로드 중...")
            print(f"   📁 인덱스 위치: {self.index_dir.absolute()}")
            
            # FAISS 인덱스 로드
            self.faiss_index = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True  # 로컬에서 생성한 파일이므로 안전
            )
            
            print("   ✅ FAISS 인덱스 로드 완료")
            
            # 메타데이터 로드
            self._load_metadata()
            
            # 인덱스 정보 출력
            self._print_index_info()
            
            return True
            
        except Exception as e:
            print(f"   ❌ 인덱스 로드 실패: {str(e)}")
            print("   💡 가능한 해결책:")
            print("      1. 인덱스 구축기를 다시 실행")
            print("      2. faiss_index 폴더가 존재하고 파일이 완전한지 확인")
            print("      3. 동일한 임베딩 모델을 사용하는지 확인")
            return False
    
    def _load_metadata(self):
        """메타데이터 로드"""
        metadata_file = self.index_dir / "metadata.json"
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                print(f"   📄 메타데이터 로드 완료: {metadata_file}")
            except Exception as e:
                print(f"   ⚠️ 메타데이터 로드 실패: {str(e)}")
                self.metadata = None
        else:
            print("   ⚠️ 메타데이터 파일을 찾을 수 없습니다")
            self.metadata = None
    
    def _print_index_info(self):
        """인덱스 정보 출력"""
        if not self.faiss_index:
            return
        
        print("\n📊 인덱스 정보:")
        print("-" * 30)
        
        # 기본 정보
        print(f"   • 임베딩 모델: all-MiniLM-L6-v2 (경량)")
        print(f"   • 인덱스 타입: FAISS HNSW")
        print(f"   • 인덱스 위치: {self.index_dir.absolute()}")
        
        # 메타데이터 정보
        if self.metadata:
            print(f"   • 구축 시간: {self.metadata.get('build_time', 'N/A')}")
            print(f"   • 임베딩 차원: {self.metadata.get('embedding_dimension', 'N/A')}")
            print(f"   • 총 문서 수: {self.metadata.get('total_documents', 'N/A')}")
            print(f"   • 기술적 내용 문서: {self.metadata.get('technical_content_count', 'N/A')}")
            print(f"   • 청크 크기: {self.metadata.get('chunk_size', 'N/A')}")
            print(f"   • PDF 소스: {Path(self.metadata.get('pdf_source', 'N/A')).name}")
        
        # HNSW 정보
        if hasattr(self.faiss_index.index, 'hnsw'):
            print(f"   • HNSW efSearch: {self.faiss_index.index.hnsw.efSearch}")
            try:
                print(f"   • HNSW 최대 레벨: {self.faiss_index.index.hnsw.max_level}")
            except:
                pass
        
        # 문서 정보
        try:
            total_vectors = self.faiss_index.index.ntotal
            print(f"   • 총 벡터 수: {total_vectors}")
        except:
            pass
    
    def search(self, query: str, k: int = 5, score_threshold: float = 0.0) -> List[Tuple[Document, float]]:
        """
        유사도 검색 수행
        Args:
            query: 검색 쿼리
            k: 반환할 결과 수
            score_threshold: 최소 유사도 점수 (0.0 ~ 1.0)
        Returns:
            검색 결과 리스트 (문서, 유사도 점수)
        """
        if not self.faiss_index:
            print("❌ FAISS 인덱스가 로드되지 않았습니다.")
            return []
        
        try:
            print(f"\n🔍 검색 수행: '{query}'")
            print("-" * 50)
            
            # 빈 쿼리 체크
            if not query.strip():
                print("   ❌ 검색어를 입력해주세요.")
                return []
            
            # HNSW 검색 파라미터 설정
            if hasattr(self.faiss_index.index, 'hnsw'):
                self.faiss_index.index.hnsw.efSearch = self.hnsw_config['efSearch']
                print(f"   🔧 HNSW efSearch 설정: {self.hnsw_config['efSearch']}")
            
            print("   🔄 검색 수행 중...")
            
            # 향상된 검색 수행
            try:
                # LangChain의 similarity_search_with_score 사용
                docs_and_scores = self.faiss_index.similarity_search_with_score(
                    query, k=k
                )
                
                print(f"   ✅ {len(docs_and_scores)}개 초기 결과 발견")
                
            except Exception as search_error:
                print(f"   ⚠️ LangChain 검색 실패: {str(search_error)}")
                print("   🔄 직접 FAISS 검색으로 재시도...")
                
                # 직접 FAISS 검색으로 재시도
                query_embedding = self.embeddings.embed_query(query)
                query_vector = np.array([query_embedding], dtype=np.float32)
                
                distances, indices = self.faiss_index.index.search(query_vector, k)
                
                docs_and_scores = []
                for distance, idx in zip(distances[0], indices[0]):
                    if idx != -1:
                        doc = self.faiss_index.docstore[idx]
                        similarity_score = 1.0 - distance  # 거리를 유사도로 변환
                        docs_and_scores.append((doc, similarity_score))
            
            # 점수 필터링
            if score_threshold > 0.0:
                filtered_results = [(doc, score) for doc, score in docs_and_scores 
                                  if score >= score_threshold]
                print(f"   🔍 점수 필터링 ({score_threshold} 이상): {len(filtered_results)}개 결과")
                docs_and_scores = filtered_results
            
            # 결과 정렬 (유사도 점수 기준 내림차순)
            docs_and_scores = sorted(docs_and_scores, key=lambda x: x[1], reverse=True)
            
            # 결과 출력
            if docs_and_scores:
                print(f"\n📋 검색 결과 ({len(docs_and_scores)}개):")
                print("-" * 40)
                
                for i, (doc, score) in enumerate(docs_and_scores, 1):
                    print(f"\n   📄 결과 {i}:")
                    print(f"      • 유사도 점수: {score:.4f}")
                    print(f"      • 페이지: {doc.metadata.get('page', 'N/A')}")
                    print(f"      • 청크 ID: {doc.metadata.get('chunk_id', 'N/A')}")
                    print(f"      • 청크 크기: {doc.metadata.get('chunk_size', 'N/A')}자")
                    print(f"      • 기술적 내용: {'✅' if doc.metadata.get('has_technical_content', False) else '❌'}")
                    print(f"      • 샘플 데이터: {'✅' if doc.metadata.get('is_sample', False) else '📖'}")
                    
                    # 내용 미리보기
                    preview = doc.page_content.strip()
                    if len(preview) > 150:
                        preview = preview[:150] + "..."
                    print(f"      • 내용 미리보기:")
                    print(f"        {preview}")
            else:
                print("   ❌ 검색 결과가 없습니다.")
                print("   💡 다른 검색어를 시도해보세요.")
            
            return docs_and_scores
            
        except Exception as e:
            print(f"   ❌ 검색 실패: {str(e)}")
            return []
    
    def save_search_results(self, results: List[Tuple[Document, float]], query: str, 
                          save_format: str = "json"):
        """
        검색 결과 저장
        Args:
            results: 검색 결과
            query: 검색 쿼리
            save_format: 저장 형식 ("json" 또는 "txt")
        """
        if not results:
            print("   ❌ 저장할 결과가 없습니다.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_query = safe_query.replace(' ', '_')[:30]  # 파일명 길이 제한
        
        try:
            if save_format.lower() == "json":
                filename = f"search_{safe_query}_{timestamp}.json"
                filepath = self.results_dir / filename
                
                search_data = {
                    'query': query,
                    'timestamp': datetime.now().isoformat(),
                    'total_results': len(results),
                    'embedding_model': 'all-MiniLM-L6-v2',
                    'index_metadata': self.metadata,
                    'results': []
                }
                
                for i, (doc, score) in enumerate(results):
                    result_item = {
                        'rank': i + 1,
                        'score': float(score),
                        'page': doc.metadata.get('page', 'N/A'),
                        'chunk_id': doc.metadata.get('chunk_id', 'N/A'),
                        'chunk_size': doc.metadata.get('chunk_size', 'N/A'),
                        'has_technical_content': doc.metadata.get('has_technical_content', False),
                        'is_sample': doc.metadata.get('is_sample', False),
                        'content': doc.page_content,
                        'metadata': doc.metadata
                    }
                    search_data['results'].append(result_item)
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(search_data, f, ensure_ascii=False, indent=2)
                
            else:  # txt 형식
                filename = f"search_{safe_query}_{timestamp}.txt"
                filepath = self.results_dir / filename
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(f"검색 결과\n")
                    f.write(f"="*50 + "\n")
                    f.write(f"검색어: {query}\n")
                    f.write(f"검색 시간: {datetime.now().isoformat()}\n")
                    f.write(f"총 결과 수: {len(results)}\n")
                    f.write(f"임베딩 모델: all-MiniLM-L6-v2\n")
                    f.write(f"\n")
                    
                    for i, (doc, score) in enumerate(results, 1):
                        f.write(f"결과 {i}\n")
                        f.write(f"-"*30 + "\n")
                        f.write(f"유사도 점수: {score:.4f}\n")
                        f.write(f"페이지: {doc.metadata.get('page', 'N/A')}\n")
                        f.write(f"청크 ID: {doc.metadata.get('chunk_id', 'N/A')}\n")
                        f.write(f"기술적 내용: {'예' if doc.metadata.get('has_technical_content', False) else '아니오'}\n")
                        f.write(f"샘플 데이터: {'예' if doc.metadata.get('is_sample', False) else '아니오'}\n")
                        f.write(f"\n내용:\n{doc.page_content}\n")
                        f.write(f"\n" + "="*50 + "\n\n")
            
            print(f"   ✅ 검색 결과 저장: {filepath}")
            
        except Exception as e:
            print(f"   ❌ 결과 저장 실패: {str(e)}")
    
    def interactive_search(self):
        """대화형 검색 모드"""
        print("\n🔍 대화형 검색 모드")
        print("=" * 60)
        print("📋 사용 가능한 명령어:")
        print("   • <검색어>: 직접 검색 (예: 'RSI', '볼린저밴드', '이동평균')")
        print("   • help: 도움말")
        print("   • info: 인덱스 정보")
        print("   • save json: JSON 형식으로 결과 저장")
        print("   • save txt: 텍스트 형식으로 결과 저장")
        print("   • clear: 화면 지우기")
        print("   • quit: 종료")
        print()
        print(f"📦 현재 모델: all-MiniLM-L6-v2 (경량)")
        print(f"📁 결과 저장 위치: {self.results_dir.absolute()}")
        print()
        
        last_results = []
        last_query = ""
        
        while True:
            try:
                command = input("🔍 검색어 입력: ").strip()
                
                if not command:
                    continue
                    
                command_lower = command.lower()
                
                if command_lower == 'quit':
                    print("👋 검색을 종료합니다.")
                    break
                    
                elif command_lower == 'help':
                    print("\n📋 도움말:")
                    print("   • 기술적 분석 관련 용어로 검색해보세요")
                    print("   • 예시: 'RSI', 'MACD', '이동평균선', '볼린저밴드'")
                    print("   • 문장으로도 검색 가능: '과매수 구간이란'")
                    print()
                    
                elif command_lower == 'info':
                    self._print_index_info()
                    
                elif command_lower == 'clear':
                    os.system('cls' if os.name == 'nt' else 'clear')
                    
                elif command_lower.startswith('save '):
                    if last_results and last_query:
                        save_format = command_lower.split()[1]
                        if save_format in ['json', 'txt']:
                            self.save_search_results(last_results, last_query, save_format)
                        else:
                            print("   ❌ 지원하는 형식: json, txt")
                    else:
                        print("   ❌ 저장할 검색 결과가 없습니다. 먼저 검색을 수행하세요.")
                        
                else:
                    # 검색 수행
                    results = self.search(command, k=5)
                    if results:
                        last_results = results
                        last_query = command
                        print(f"\n💡 결과를 저장하려면 'save json' 또는 'save txt'를 입력하세요.")
                    else:
                        print("   💡 다른 검색어를 시도해보세요:")
                        print("      - RSI, MACD, 볼린저밴드, 이동평균")
                        print("      - 과매수, 과매도, 추세분석")
                        print("      - 기술적분석, 차트패턴")
                
                print()
                
            except KeyboardInterrupt:
                print("\n👋 검색을 종료합니다.")
                break
            except Exception as e:
                print(f"❌ 오류 발생: {str(e)}")
    
    def batch_search(self, queries: List[str], k: int = 3) -> Dict[str, List[Tuple[Document, float]]]:
        """
        배치 검색 수행
        Args:
            queries: 검색 쿼리 리스트
            k: 각 쿼리당 반환할 결과 수
        Returns:
            쿼리별 검색 결과 딕셔너리
        """
        if not self.faiss_index:
            print("❌ FAISS 인덱스가 로드되지 않았습니다.")
            return {}
        
        print(f"\n🔍 배치 검색 수행: {len(queries)}개 쿼리")
        print("-" * 50)
        
        results = {}
        for i, query in enumerate(queries, 1):
            print(f"   📝 쿼리 {i}/{len(queries)}: '{query}'")
            query_results = self.search(query, k)
            results[query] = query_results
            
            if query_results:
                print(f"      ✅ {len(query_results)}개 결과 발견")
            else:
                print(f"      ❌ 결과 없음")
        
        # 배치 결과 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_file = self.results_dir / f"batch_search_{timestamp}.json"
        
        try:
            batch_data = {
                'timestamp': datetime.now().isoformat(),
                'total_queries': len(queries),
                'embedding_model': 'all-MiniLM-L6-v2',
                'queries': {}
            }
            
            for query, query_results in results.items():
                batch_data['queries'][query] = {
                    'total_results': len(query_results),
                    'results': [
                        {
                            'score': float(score),
                            'content': doc.page_content,
                            'metadata': doc.metadata
                        }
                        for doc, score in query_results
                    ]
                }
            
            with open(batch_file, 'w', encoding='utf-8') as f:
                json.dump(batch_data, f, ensure_ascii=False, indent=2)
            
            print(f"\n   ✅ 배치 검색 결과 저장: {batch_file}")
            
        except Exception as e:
            print(f"   ❌ 배치 결과 저장 실패: {str(e)}")
        
        return results

def main():
    """메인 실행 함수"""
    print("🔍 경량 FAISS 검색 엔진")
    print("📦 사용 모델: all-MiniLM-L6-v2 (22.7MB)")
    print("💾 인덱스 위치: ./faiss_index/")
    print("-" * 60)
    
    # 인덱스 파일 존재 확인
    index_dir = Path("./faiss_index")
    if not index_dir.exists() or not (index_dir / "index.faiss").exists():
        print("❌ FAISS 인덱스를 찾을 수 없습니다!")
        print("\n💡 해결 방법:")
        print("   1. 먼저 인덱스 구축기를 실행하세요:")
        print("      python faiss_builder.py")
        print("   2. 인덱스가 성공적으로 구축된 후 다시 실행하세요.")
        return
    
    # 검색 엔진 초기화
    try:
        search_engine = FAISSSearchEngine()
        
        # 인덱스 로드
        if search_engine.load_index():
            print("\n🎉 검색 엔진 준비 완료!")
            
            # 사용 예시 제공
            if search_engine.metadata and search_engine.metadata.get('is_sample'):
                print("\n💡 샘플 검색어 예시:")
                print("   • RSI")
                print("   • 이동평균선")
                print("   • 볼린저밴드")
                print("   • MACD")
                print("   • 과매수 과매도")
            
            # 대화형 검색 모드 실행
            search_engine.interactive_search()
            
        else:
            print("❌ 검색 엔진 초기화에 실패했습니다.")
            
    except Exception as e:
        print(f"❌ 초기화 실패: {str(e)}")
        print("💡 필요한 라이브러리가 설치되어 있는지 확인해주세요:")
        print("   pip install faiss-cpu langchain sentence-transformers python-dotenv")

if __name__ == "__main__":
    main()