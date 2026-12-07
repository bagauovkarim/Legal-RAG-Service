from pathlib import Path
from .document_loader import extract_docx_paragraphs, extract_guidance_html_blocks, extract_act_html_blocks
import json


def load_sources(raw_dir: Path) -> list[dict]:
    manifest_path = raw_dir / "sources.json"

    with manifest_path.open(encoding="utf-8") as file:
        data = json.load(file)

    return data["documents"]


def load_docx_source(raw_dir: Path, source):
    file_path = raw_dir / source["path"]
    blocks = extract_docx_paragraphs(file_path)

    return {
        "id": source["id"],
        "title": source["title"],
        "url": source["url"],
        "kind": source["kind"],
        "blocks": blocks,
    }

def load_guidance_source(raw_dir: Path, source):
    file_path = raw_dir / source["path"]
    blocks = extract_guidance_html_blocks(file_path)

    return {
        "id": source["id"],
        "title": source["title"],
        "url": source["url"],
        "kind": source["kind"],
        "blocks": blocks,
    }

def load_act_source(raw_dir: Path, source):
    file_path = raw_dir / source["path"]
    blocks = extract_act_html_blocks(file_path)

    return {
        "id": source["id"],
        "title": source["title"],
        "url": source["url"],
        "kind": source["kind"],
        "blocks": blocks,

    }

def load_corpus(raw_dir: Path):
    sources = load_sources(raw_dir)
    documents = []

    for source in sources:
        if source["path"].endswith(".docx"):
            document = load_docx_source(raw_dir, source)
            documents.append(document)
        elif source["kind"] == "agency_explanation":
            document = load_guidance_source(raw_dir, source)
            documents.append(document)
        elif source["kind"] == "legal_act" and source["path"].endswith(".html"):
            document = load_act_source(raw_dir, source)
            documents.append(document)
        else:
            raise ValueError

    return documents