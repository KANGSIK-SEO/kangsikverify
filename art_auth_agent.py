from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from langchain_community.tools.tavily_search import TavilySearchResults
except Exception:  # pragma: no cover - optional dependency import guard
    TavilySearchResults = None


APP_DIR = Path(__file__).resolve().parent
ENV_PATH = APP_DIR.parent / ".env"
load_dotenv(ENV_PATH)

MET_SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1/search"
MET_OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/{object_id}"
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


@dataclass
class ToolResult:
    tool: str
    risk: int
    findings: list[str]
    evidence: dict[str, Any]
    next_steps: list[str]
    sources: list[str]
    confidence: str = "medium"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


def _years(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)", text)]


def _claimed_year(text: str) -> int | None:
    values = _years(text)
    return min(values) if values else None


def _contains_any(text: str, words: list[str]) -> list[str]:
    lowered = text.lower()
    return [word for word in words if word.lower() in lowered]


def _image_data_url(image_path: str) -> str:
    path = Path(image_path).expanduser()
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


@tool
def inspect_uploaded_image(image_path: str) -> str:
    """업로드된 작품 이미지 파일의 형식, 크기, EXIF 유무 등 기본 검증 단서를 확인합니다."""
    path = Path(image_path).expanduser()
    if not path.exists():
        return ToolResult(
            tool="inspect_uploaded_image",
            risk=30,
            findings=[f"이미지 파일을 찾지 못했습니다: {path}"],
            evidence={"image_path": str(path)},
            next_steps=["정확한 이미지 파일을 다시 업로드하세요."],
            sources=["local file inspection"],
            confidence="low",
        ).to_json()

    findings: list[str] = []
    risk = 12
    evidence: dict[str, Any] = {
        "image_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "suffix": path.suffix.lower(),
    }
    if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        findings.append("일반 작품 이미지 형식이 아니어서 분석 호환성이 낮을 수 있습니다.")
        risk += 10

    try:
        from PIL import Image, ExifTags

        with Image.open(path) as image:
            evidence.update(
                {
                    "format": image.format,
                    "mode": image.mode,
                    "width": image.width,
                    "height": image.height,
                }
            )
            raw_exif = image.getexif()
            exif = {}
            for key, value in raw_exif.items():
                label = ExifTags.TAGS.get(key, str(key))
                exif[label] = str(value)
            evidence["exif_keys"] = sorted(exif.keys())
            if not raw_exif:
                findings.append("EXIF가 없거나 제거되어 촬영 원본성 판단이 제한됩니다.")
                risk += 8
            software = exif.get("Software")
            if software:
                findings.append(f"이미지 편집/생성 소프트웨어 메타데이터가 있습니다: {software}")
                risk += 15
            if image.width < 900 or image.height < 900:
                findings.append("해상도가 낮아 붓질, 균열, 서명 확대 검토에는 한계가 있습니다.")
                risk += 8
    except ImportError:
        findings.append("Pillow가 없어 이미지 내부 메타데이터를 읽지 못했습니다.")
        risk += 5
    except Exception as exc:
        findings.append(f"이미지 메타데이터 확인 실패: {exc}")
        risk += 10

    if not findings:
        findings.append("파일 메타데이터에서 즉각적인 고위험 신호는 감지되지 않았습니다.")

    return ToolResult(
        tool="inspect_uploaded_image",
        risk=min(risk, 75),
        findings=findings,
        evidence=evidence,
        next_steps=[
            "작품 전체, 서명, 뒷면, 가장자리, 균열 확대 이미지를 별도로 확보하세요.",
            "가능하면 UV/IR/사광 사진을 같은 조명 조건에서 추가 촬영하세요.",
        ],
        sources=["local image metadata inspection"],
        confidence="medium",
    ).to_json()


def summarize_image_with_gpt(image_path: str, description: str) -> str:
    """GPT 비전 모델로 업로드 이미지를 관찰 요약합니다. 실패하면 원인을 짧게 반환합니다."""
    path = Path(image_path).expanduser()
    if not path.exists():
        return f"이미지 비전 요약 실패: 파일을 찾지 못했습니다({path})."
    try:
        model = ChatOpenAI(model=_model_name(), temperature=0)
        response = model.invoke(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "업로드된 미술품 이미지를 감정 보조 관점에서 관찰해 주세요. "
                                "진품/위작을 단정하지 말고, 보이는 양식, 재료 추정, 상태, 서명/프레임/표면 위험 신호, "
                                "추가 촬영 필요 지점을 한국어 bullet로 요약하세요.\n\n"
                                f"사용자 설명: {description}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": _image_data_url(str(path))},
                        },
                    ],
                }
            ]
        )
        return str(response.content)
    except Exception as exc:
        return f"이미지 비전 요약 실패: {exc}"


@tool
def check_material_timeline(artwork_description: str) -> str:
    """작품 설명에서 제작연도와 재료/안료의 시대착오 가능성을 검사합니다."""
    year = _claimed_year(artwork_description)
    pigment_intro_years = {
        "titanium white": 1916,
        "티타늄 화이트": 1916,
        "cadmium red": 1910,
        "카드뮴 레드": 1910,
        "phthalocyanine blue": 1935,
        "프탈로시아닌 블루": 1935,
        "acrylic": 1940,
        "아크릴": 1940,
        "synthetic ultramarine": 1828,
        "합성 울트라마린": 1828,
        "zinc white": 1834,
        "징크 화이트": 1834,
    }
    hits = []
    risk = 15
    findings: list[str] = []

    for name, intro_year in pigment_intro_years.items():
        if name.lower() in artwork_description.lower():
            item = {"material": name, "introduced_year": intro_year}
            hits.append(item)
            if year and intro_year > year:
                findings.append(f"{year}년 작품 주장과 {name} 도입 시점({intro_year}년)이 충돌합니다.")
                risk += 35
            else:
                findings.append(f"{name}은 입력된 제작연도와 즉시 충돌하지 않습니다.")

    if year is None:
        findings.append("주장 제작연도가 명확하지 않아 재료 연대 검증력이 낮습니다.")
        risk += 10
    if not hits:
        findings.append("설명에서 기준표에 있는 주요 현대 안료/재료명이 감지되지 않았습니다.")
        risk += 5

    return ToolResult(
        tool="check_material_timeline",
        risk=min(risk, 95),
        findings=findings,
        evidence={"claimed_year": year, "matched_materials": hits},
        next_steps=[
            "XRF, Raman, FTIR 분석으로 안료와 바인더를 실제 측정하세요.",
            "도막 단면으로 원작층, 보수층, 후대 덧칠층을 분리하세요.",
        ],
        sources=["local material chronology table"],
        confidence="medium" if year and hits else "low",
    ).to_json()


@tool
def check_condition_language(artwork_description: str) -> str:
    """바니시, 균열, 서명, 지지체 등 노화 상태의 위험 표현을 검사합니다."""
    rules = {
        "새 바니시": "오래된 작품 주장과 새 바니시가 함께 언급됩니다.",
        "인공 균열": "균열이 자연 노화가 아니라 인공 처리일 가능성이 언급됩니다.",
        "서명만 선명": "서명과 본 화면의 노화 정도가 다를 수 있습니다.",
        "캔버스는 오래": "오래된 지지체 위에 후대 그림이 올라간 시나리오를 배제할 수 없습니다.",
        "uv": "UV 반응은 보수/후대 가필 영역 확인에 중요합니다.",
        "ir": "IR 반사/투과 결과는 밑그림과 수정 흔적 판단에 중요합니다.",
    }
    matched = []
    findings = []
    risk = 20

    for phrase, message in rules.items():
        if phrase.lower() in artwork_description.lower():
            matched.append(phrase)
            findings.append(message)
            risk += 15

    if not findings:
        findings.append("설명만으로는 강한 노화 불일치 표현이 감지되지 않았습니다.")

    return ToolResult(
        tool="check_condition_language",
        risk=min(risk, 90),
        findings=findings,
        evidence={"matched_phrases": matched},
        next_steps=[
            "사광 사진, 현미경 사진, UV/IR 이미지를 확보하세요.",
            "균열 안쪽 오염 축적과 바니시 층 순서를 확인하세요.",
        ],
        sources=["local condition risk rules"],
        confidence="medium" if matched else "low",
    ).to_json()


@tool
def met_api_rag_search(query: str, max_objects: int = 5) -> str:
    """MET Collection API에서 유사 작품 메타데이터를 가져와 비교용 RAG 컨텍스트를 만듭니다."""
    try:
        search_response = requests.get(
            MET_SEARCH_URL,
            params={"q": query, "hasImages": "true"},
            timeout=20,
        )
        search_response.raise_for_status()
        object_ids = (search_response.json().get("objectIDs") or [])[:max_objects]
    except Exception as exc:
        return ToolResult(
            tool="met_api_rag_search",
            risk=35,
            findings=[f"MET API 검색 실패: {exc}"],
            evidence={"query": query},
            next_steps=["네트워크 연결 또는 MET API 응답 상태를 확인하세요."],
            sources=[MET_SEARCH_URL],
            confidence="low",
        ).to_json()

    objects = []
    for object_id in object_ids:
        try:
            response = requests.get(MET_OBJECT_URL.format(object_id=object_id), timeout=20)
            response.raise_for_status()
            item = response.json()
            objects.append(
                {
                    "objectID": item.get("objectID"),
                    "title": item.get("title"),
                    "artistDisplayName": item.get("artistDisplayName"),
                    "objectDate": item.get("objectDate"),
                    "medium": item.get("medium"),
                    "culture": item.get("culture"),
                    "department": item.get("department"),
                    "objectURL": item.get("objectURL"),
                }
            )
        except Exception:
            continue

    findings = []
    if objects:
        findings.append(f"MET API에서 비교 가능한 공개 소장품 {len(objects)}건을 검색했습니다.")
    else:
        findings.append("MET API에서 비교 가능한 공개 소장품을 찾지 못했습니다.")

    return ToolResult(
        tool="met_api_rag_search",
        risk=20 if objects else 35,
        findings=findings,
        evidence={"query": query, "objects": objects},
        next_steps=[
            "작가명, 작품명, 매체, 시대를 더 구체적으로 입력해 비교 대상을 좁히세요.",
            "MET 결과의 medium/date와 의뢰 작품의 재료/시대 주장을 대조하세요.",
        ],
        sources=["MET Collection API", MET_SEARCH_URL],
        confidence="medium" if objects else "low",
    ).to_json()


@tool
def tavily_art_market_search(query: str) -> str:
    """Tavily 검색 도구로 작가, 작품명, 경매/전시/provenance 관련 외부 정보를 찾습니다."""
    if TavilySearchResults is None:
        return ToolResult(
            tool="tavily_art_market_search",
            risk=25,
            findings=["langchain-community Tavily 도구를 import하지 못했습니다."],
            evidence={"installed": False},
            next_steps=["pip install langchain-community tavily-python 후 다시 실행하세요."],
            sources=["langchain_community.tools.tavily_search"],
            confidence="low",
        ).to_json()

    if not os.getenv("TAVILY_API_KEY"):
        return ToolResult(
            tool="tavily_art_market_search",
            risk=25,
            findings=["TAVILY_API_KEY가 없어 외부 검색을 건너뛰었습니다."],
            evidence={"configured": False},
            next_steps=["agent0506/.env에 TAVILY_API_KEY를 설정하세요."],
            sources=["Tavily Search API"],
            confidence="low",
        ).to_json()

    try:
        search = TavilySearchResults(max_results=5)
        results = search.invoke({"query": query})
    except Exception as exc:
        return ToolResult(
            tool="tavily_art_market_search",
            risk=35,
            findings=[f"Tavily 검색 실패: {exc}"],
            evidence={"query": query},
            next_steps=["TAVILY_API_KEY와 네트워크 상태를 확인하세요."],
            sources=["Tavily Search API"],
            confidence="low",
        ).to_json()

    normalized = [
        {
            "title": item.get("title"),
            "url": item.get("url"),
            "content": item.get("content"),
        }
        for item in results
        if isinstance(item, dict)
    ]
    findings = [f"Tavily 외부 검색 결과 {len(normalized)}건을 확보했습니다."]
    risky_terms = _contains_any(
        json.dumps(normalized, ensure_ascii=False),
        ["forgery", "fake", "attributed to", "after", "style of", "위작", "진위"],
    )
    risk = 25 + min(len(risky_terms) * 10, 35)
    if risky_terms:
        findings.append(f"검색 결과에서 주의 표현이 감지됐습니다: {', '.join(risky_terms[:6])}")

    return ToolResult(
        tool="tavily_art_market_search",
        risk=risk,
        findings=findings,
        evidence={"query": query, "results": normalized},
        next_steps=[
            "검색 결과 URL의 발행 주체와 날짜를 확인하세요.",
            "경매 기록은 lot number, 추정가, condition report, provenance 문구를 원문 대조하세요.",
        ],
        sources=["Tavily Search API via langchain-community"],
        confidence="medium" if normalized else "low",
    ).to_json()


@tool
def synthesize_artwork_risk(tool_results_json: str) -> str:
    """여러 도구 JSON 결과를 종합해 위작 의심도를 계산합니다."""
    try:
        payload = json.loads(tool_results_json)
        if isinstance(payload, dict):
            payload = [payload]
    except json.JSONDecodeError:
        return ToolResult(
            tool="synthesize_artwork_risk",
            risk=40,
            findings=["도구 결과 JSON을 파싱하지 못했습니다."],
            evidence={"raw": tool_results_json[:800]},
            next_steps=["도구 결과를 JSON 배열로 다시 전달하세요."],
            sources=["internal synthesizer"],
            confidence="low",
        ).to_json()

    risks = [int(item.get("risk", 0)) for item in payload if isinstance(item, dict)]
    score = min(95, round(max(risks) * 0.6 + (sum(risks) / len(risks)) * 0.4)) if risks else 35
    findings = [
        finding
        for item in payload
        if isinstance(item, dict)
        for finding in item.get("findings", [])[:2]
    ]
    sources = list(
        dict.fromkeys(
            source
            for item in payload
            if isinstance(item, dict)
            for source in item.get("sources", [])
        )
    )

    return ToolResult(
        tool="synthesize_artwork_risk",
        risk=score,
        findings=findings[:8] or ["종합할 도구 결과가 부족합니다."],
        evidence={"component_risks": risks},
        next_steps=[
            "고위험 항목부터 실험실 분석, provenance 원문 확인, 전문가 리뷰를 진행하세요.",
            "이 점수는 의사결정 보조용이며 법적 감정서가 아닙니다.",
        ],
        sources=sources or ["internal synthesizer"],
        confidence="medium" if risks else "low",
    ).to_json()


SYSTEM_PROMPT = """
너는 '서강식프로젝트'의 가짜 미술품 검증 서비스 에이전트다.

도구 사용 규칙:
- 작품 설명이 들어오면 check_material_timeline, check_condition_language를 우선 고려한다.
- 이미지 경로 또는 이미지 분석 요약이 있으면 inspect_uploaded_image 결과와 GPT 비전 요약을 근거로 삼는다.
- 작가명/작품명/매체/시대가 있으면 met_api_rag_search로 MET 공개 소장품 데이터를 검색해 비교한다.
- provenance, 경매, 전시, 시장 정보 확인이 필요하면 tavily_art_market_search를 사용한다.
- 마지막에는 synthesize_artwork_risk로 도구 결과를 종합할 수 있다.

답변 규칙:
- 진품/위작을 단정하지 않는다. "위작 의심도"와 "검증 우선순위"로 말한다.
- MET API와 Tavily 결과는 참고 정보이며, 실물 감정과 과학 분석을 대체하지 않는다고 밝힌다.
- 한국어로 답한다.

최종 출력 형식:
1. 한줄 판단
2. 위작 의심도(0-100)
3. 핵심 근거
4. 이미지 관찰/메타데이터 근거
5. MET API RAG 비교 결과
6. Tavily 외부검색 요약
7. 다음 검증 단계
8. 주의 문구
""".strip()


def _model_name() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def build_agent():
    model = ChatOpenAI(model=_model_name(), temperature=0.1)
    tools = [
        inspect_uploaded_image,
        check_material_timeline,
        check_condition_language,
        met_api_rag_search,
        tavily_art_market_search,
        synthesize_artwork_risk,
    ]
    return create_agent(model=model, tools=tools, system_prompt=SYSTEM_PROMPT)


def _load_result(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"tool": "unknown", "risk": 35, "findings": [text], "sources": []}


def offline_report(description: str, image_path: str | None = None, error: Exception | None = None) -> str:
    results = []
    if image_path:
        results.append(_load_result(inspect_uploaded_image.invoke({"image_path": image_path})))
    results.extend([
        _load_result(check_material_timeline.invoke({"artwork_description": description})),
        _load_result(check_condition_language.invoke({"artwork_description": description})),
        _load_result(met_api_rag_search.invoke({"query": description, "max_objects": 3})),
    ])
    if os.getenv("TAVILY_API_KEY"):
        results.append(_load_result(tavily_art_market_search.invoke({"query": description})))

    risks = [int(item.get("risk", 0)) for item in results]
    score = min(95, round(max(risks) * 0.6 + (sum(risks) / len(risks)) * 0.4)) if risks else 35
    findings = [finding for item in results for finding in item.get("findings", [])]
    sources = list(dict.fromkeys(source for item in results for source in item.get("sources", [])))
    next_steps = list(dict.fromkeys(step for item in results for step in item.get("next_steps", [])))

    suffix = f"\n\nLLM 호출 실패 사유: {error}" if error else ""
    return f"""1. 한줄 판단
현재 입력 기준 위작 의심도는 {score}/100입니다.

2. 위작 의심도(0-100)
{score}

3. 핵심 근거
{chr(10).join(f"- {item}" for item in findings[:8])}

4. 이미지 관찰/메타데이터 근거
- 이미지가 업로드된 경우 파일 메타데이터와 GPT 비전 요약을 감정 입력에 반영합니다.

5. MET API RAG 비교 결과
- MET API 도구 결과는 위 핵심 근거와 sources에 포함했습니다.

6. Tavily 외부검색 요약
- TAVILY_API_KEY가 설정되어 있으면 외부 검색 결과를 함께 반영합니다.

7. 다음 검증 단계
{chr(10).join(f"- {item}" for item in next_steps[:8])}

8. 주의 문구
이 결과는 예비 검증 서비스 출력입니다. 법적 감정서나 실물 감정을 대체하지 않습니다.

근거 출처: {', '.join(sources) if sources else '내부 규칙'}
{suffix}"""


def run_once(description: str, image_path: str | None = None) -> str:
    enriched_description = description.strip()
    if image_path:
        image_metadata = inspect_uploaded_image.invoke({"image_path": image_path})
        vision_summary = summarize_image_with_gpt(image_path, description)
        enriched_description += (
            "\n\n[업로드 이미지 경로]\n"
            f"{image_path}\n\n"
            "[이미지 메타데이터 도구 결과]\n"
            f"{image_metadata}\n\n"
            "[GPT 비전 관찰 요약]\n"
            f"{vision_summary}"
        )
    try:
        agent = build_agent()
        result = agent.invoke({"messages": [{"role": "user", "content": enriched_description}]})
        return result["messages"][-1].content
    except Exception as exc:
        return offline_report(enriched_description, image_path, exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="서강식프로젝트 가짜 미술품 검증 서비스")
    parser.add_argument("-q", "--question", help="작품 설명, provenance, 의심 단서")
    parser.add_argument("-i", "--image", help="업로드 작품 이미지 경로")
    args = parser.parse_args()
    question = args.question or input("작품 설명> ").strip()
    if not question:
        raise SystemExit("작품 설명이 비어 있습니다.")
    print(run_once(question, image_path=args.image))


if __name__ == "__main__":
    main()
