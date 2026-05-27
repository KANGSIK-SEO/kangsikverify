# 서강식프로젝트: 가짜 미술품 검증 서비스

GPT API, LangChain Community의 Tavily 검색 도구, MET Collection API RAG를 묶은 예비 미술품 진위 검증 서비스입니다.

## 구성

```text
art_auth_agent.py  # LangChain 에이전트, 도구, MET API RAG, Tavily 검색
app.py             # Streamlit 웹 서비스
requirements.txt   # 실행 의존성
```

## 환경변수

상위 폴더의 `.env`를 자동으로 읽습니다.

```text
/Users/kangsikseo/Downloads/agent0506/.env
```

필요 키:

```text
OPENAI_API_KEY
TAVILY_API_KEY
OPENAI_MODEL=gpt-4o-mini
```

`OPENAI_MODEL`은 없으면 `gpt-4o-mini`를 사용합니다.

## 실행

```bash
cd /Users/kangsikseo/Downloads/agent0506/서강식프로젝트
pip install -r requirements.txt
streamlit run app.py
```

CLI 테스트:

```bash
python art_auth_agent.py -q "1880년 프랑스 인상주의 유화라고 주장합니다. 티타늄 화이트가 검출됐고 새 바니시가 보입니다."
```

## 서비스 흐름

1. 사용자가 작품 설명, provenance, 의심 단서와 작품 이미지를 입력합니다.
2. GPT 에이전트가 도구 호출 순서를 정합니다.
3. `inspect_uploaded_image`가 이미지 형식, 해상도, EXIF 유무를 확인합니다.
4. GPT 비전 입력이 이미지의 보이는 상태, 서명, 표면 위험 단서를 요약합니다.
5. `check_material_timeline`이 안료/재료의 시대착오 가능성을 봅니다.
6. `check_condition_language`가 바니시, 균열, 서명, UV/IR 같은 상태 단서를 봅니다.
7. `met_api_rag_search`가 MET Collection API에서 유사 소장품 메타데이터를 가져와 비교합니다.
8. `tavily_art_market_search`가 웹에서 경매, 전시, provenance, 위작 관련 정보를 검색합니다.
9. 최종 리포트는 위작 의심도, 이미지 근거, 외부 근거, 다음 검증 단계를 한국어로 정리합니다.

이미지 포함 CLI 테스트:

```bash
python art_auth_agent.py -q "1880년 프랑스 인상주의 유화라고 주장합니다." -i /path/to/artwork.jpg
```

## 주의

이 서비스는 법적 감정서가 아니라 감정 전 단계의 리스크 스크리닝 도구입니다. 최종 판단에는 실물 조사, 과학 분석, 전문가 감정이 필요합니다.
