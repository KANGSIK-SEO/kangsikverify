from __future__ import annotations

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_DIR / "kangsikverify_overview.pdf"


PAGES = [
    {
        "title": "kangsikverify",
        "subtitle": "Fake Artwork Verification Service",
        "lines": [
            "Purpose",
            "This service screens artwork authenticity risk before expert review.",
            "It does not make a legal authenticity decision.",
            "",
            "Core Inputs",
            "- Artwork description, claimed date, artist, medium",
            "- Provenance text, auction history, exhibition notes",
            "- Material or condition clues such as pigment, varnish, crack pattern",
            "",
            "Core Output",
            "- Forgery suspicion score from 0 to 100",
            "- Evidence-based risk signals",
            "- Recommended next verification steps",
        ],
    },
    {
        "title": "Architecture",
        "subtitle": "GPT API + Tools + MET API RAG",
        "lines": [
            "LLM Layer",
            "- OpenAI GPT API through LangChain agent",
            "- Korean final report generation",
            "- Tool-based reasoning instead of unsupported certainty",
            "",
            "External Tool Layer",
            "- Tavily Search via langchain-community",
            "- Used for market, auction, exhibition, and provenance search",
            "",
            "RAG Layer",
            "- The Met Collection API",
            "- Searches public collection metadata for comparison context",
            "- Compares date, medium, artist, department, and object record",
        ],
    },
    {
        "title": "Verification Workflow",
        "subtitle": "Risk Screening Process",
        "lines": [
            "1. User enters artwork and provenance description.",
            "2. Material timeline tool checks anachronistic pigments or media.",
            "3. Condition language tool checks varnish, signature, cracks, UV/IR clues.",
            "4. MET API RAG retrieves comparable public museum records.",
            "5. Tavily searches external market and provenance references.",
            "6. The agent synthesizes risk and recommends next tests.",
            "",
            "Recommended Next Tests",
            "- XRF, Raman, FTIR pigment and binder analysis",
            "- UV/IR imaging and microscope inspection",
            "- Original provenance document and catalogue raisonne review",
        ],
    },
]


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _page_stream(page: dict[str, object]) -> bytes:
    commands = ["BT", "/F1 24 Tf", "72 760 Td", f"({_escape_pdf_text(str(page['title']))}) Tj"]
    commands.extend(["/F1 14 Tf", "0 -28 Td", f"({_escape_pdf_text(str(page['subtitle']))}) Tj"])
    commands.extend(["/F1 11 Tf", "0 -34 Td"])
    first = True
    for line in page["lines"]:  # type: ignore[index]
        if not first:
            commands.append("0 -18 Td")
        first = False
        commands.append(f"({_escape_pdf_text(str(line))}) Tj")
    commands.append("ET")
    return ("\n".join(commands) + "\n").encode("ascii")


def build_pdf() -> bytes:
    objects: list[bytes] = []
    page_count = len(PAGES)
    catalog_id = 1
    pages_id = 2
    font_id = 3
    first_page_id = 4
    first_content_id = first_page_id + page_count

    kids = " ".join(f"{first_page_id + index} 0 R" for index in range(page_count))
    objects.append(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    streams = [_page_stream(page) for page in PAGES]
    for index in range(page_count):
        content_id = first_content_id + index
        page_object = (
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        objects.append(page_object.encode("ascii"))

    for stream in streams:
        objects.append(b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream")

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_id, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{object_id} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_start = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(output)


def main() -> None:
    OUTPUT.write_bytes(build_pdf())
    print(OUTPUT)


if __name__ == "__main__":
    main()
