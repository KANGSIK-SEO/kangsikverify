from __future__ import annotations

import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except StreamlitSecretNotFoundError:
    pass

from art_auth_agent import run_once  # noqa: E402


st.set_page_config(
    page_title="서강식프로젝트 | 가짜 미술품 검증",
    page_icon="🖼️",
    layout="wide",
)

st.title("서강식프로젝트")
st.caption("GPT + LangChain Community Tavily + MET API RAG 기반 가짜 미술품 검증 서비스")

with st.sidebar:
    st.header("사용 도구")
    st.write("LLM: OpenAI GPT API")
    st.write("외부 툴: Tavily Search via langchain-community")
    st.write("RAG: The Met Collection API")
    st.divider()
    st.write("환경변수는 상위 agent0506/.env에서 읽습니다.")

description = st.text_area(
    "작품 설명 / provenance / 의심 단서",
    height=260,
    placeholder=(
        "예: 1880년 프랑스 인상주의 유화라고 주장합니다. "
        "티타늄 화이트가 검출됐고 새 바니시와 서명만 선명한 상태가 보입니다. "
        "1930년 private collection 이후 1990년 경매 기록만 있습니다."
    ),
)

if st.button("검증 리포트 생성", type="primary", use_container_width=True):
    if not description.strip():
        st.warning("작품 설명을 입력해 주세요.")
    else:
        with st.spinner("도구 호출과 RAG 비교를 수행하는 중입니다..."):
            report = run_once(description)
        st.subheader("검증 리포트")
        st.markdown(report)

st.divider()
st.markdown(
    """
### 테스트 입력

```text
1880년 프랑스 인상주의 유화라고 주장합니다. 티타늄 화이트가 검출됐고 새 바니시와 서명만 선명한 상태가 보입니다. 1930년 private collection 이후 1990년 경매 기록만 있습니다.
```
"""
)
