import logging
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import RedirectResponse
from psycopg2 import Error as DatabaseError

from src.api.models import ChatMessage
from src.core.config import DPI
from src.services.ocr import (
    render_pdf_pages_to_images,
    run_vision_ocr_best,
    clean_with_azure_pipeline
)
from src.services.ocr2 import run_ocr2_pipeline
from src.services.ocr_provider import OCRProviderError
from src.services.storage import save_ocr_document, get_all_documents
from src.services.llm import (
    ChatProviderError,
    ChatProviderRateLimitError,
    find_relevant_sources,
    generate_chat_response,
)


app = FastAPI(title="SOCAR OCR + LLM API", version="1.0.0")
logger = logging.getLogger(__name__)
IMAGE_MIME_BY_EXTENSION = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


def _ocr_upload_mime(file: UploadFile) -> str:
    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    if filename.endswith(".pdf") or content_type == "application/pdf":
        return "application/pdf"
    if content_type.startswith("image/"):
        return content_type
    for extension, mime in IMAGE_MIME_BY_EXTENSION.items():
        if filename.endswith(extension):
            return mime
    raise HTTPException(status_code=400, detail="Only PDF or Image files are supported.")


def _store_ocr_results(filename: str, results: List[Dict[str, Any]]) -> None:
    try:
        save_ocr_document(filename, results)
    except DatabaseError as exc:
        logger.exception("Could not save OCR results")
        raise HTTPException(status_code=503, detail="Could not save OCR results") from exc


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs", status_code=302)

@app.post("/ocr/v1")
def ocr_endpoint(file: UploadFile = File(...)) -> List[Dict[str, Any]]:
    """
    Accepts a PDF file upload and returns the extracted Markdown text for each page.
    """
    mime = _ocr_upload_mime(file)
    raw = file.file.read()
    
    try:
        if mime == "application/pdf":
            pages = render_pdf_pages_to_images(raw, DPI)
        else:
            pages = [{"bytes": raw, "mime": mime}]

        results: List[Dict[str, Any]] = []

        for idx, page in enumerate(pages, start=1):
            raw_txt = run_vision_ocr_best(page["bytes"])
            cleaned = clean_with_azure_pipeline(raw_txt) if (raw_txt or "").strip() else ""
            results.append({"page_number": idx, "MD_text": cleaned})

    except OCRProviderError as exc:
        logger.warning("OCR v1 provider error: %s", exc)
        raise HTTPException(status_code=502, detail="OCR provider failed") from exc
    except Exception as exc:
        logger.exception("OCR v1 failed")
        raise HTTPException(status_code=500, detail="OCR processing failed") from exc

    _store_ocr_results(file.filename or "", results)
    return results


@app.post("/ocr/v2")
def ocr2_endpoint(file: UploadFile = File(...)) -> List[Dict[str, Any]]:
    """
    Accepts a PDF or Image file upload.
    Uses OpenRouter (Ministral) + Azure (Llama) pipeline.
    Returns the extracted Markdown text for each page.
    """
    mime = _ocr_upload_mime(file)
    raw = file.file.read()
    results: List[Dict[str, Any]] = []

    try:
        if mime == "application/pdf":
            pages = render_pdf_pages_to_images(raw, DPI)
        else:
            pages = [{"bytes": raw, "mime": mime}]

        for idx, page in enumerate(pages, start=1):
            cleaned = run_ocr2_pipeline(page["bytes"], mime_type=page["mime"])
            results.append({"page_number": idx, "MD_text": cleaned})

    except OCRProviderError as exc:
        logger.warning("OCR v2 provider error: %s", exc)
        raise HTTPException(status_code=502, detail="OCR provider failed") from exc
    except Exception as exc:
        logger.exception("OCR v2 failed")
        raise HTTPException(status_code=500, detail="OCR processing failed") from exc

    _store_ocr_results(file.filename or "", results)
    return results


@app.post("/llm")
def llm_endpoint(messages: List[ChatMessage]) -> Dict[str, Any]:
    if not messages:
        raise HTTPException(status_code=400, detail="Empty chat history")

    last_user_message = next(
        (msg.content for msg in reversed(messages) if msg.role == "user"),
        None
    )

    if not last_user_message:
        raise HTTPException(status_code=400, detail="No user message found")

    try:
        all_docs = get_all_documents()
    except DatabaseError as exc:
        logger.exception("Could not read OCR history")
        raise HTTPException(status_code=503, detail="Could not read OCR history") from exc

    all_sources = []
    for doc_name, ocr_results in all_docs:
        sources = find_relevant_sources(
            query=last_user_message,
            pdf_name=doc_name,
            pages=ocr_results
        )
        all_sources.extend(sources)

    try:
        answer = generate_chat_response(messages, all_sources)
    except ChatProviderRateLimitError as exc:
        logger.warning("%s", exc)
        raise HTTPException(status_code=503, detail="Chat provider rate limit reached") from exc
    except ChatProviderError as exc:
        logger.warning("%s", exc)
        raise HTTPException(status_code=502, detail="Chat provider failed") from exc

    return {
        "sources": all_sources,
        "answer": answer
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy", 
        "service": "PDF OCR + LLM API",
        "version": "1.0.0"
    }
