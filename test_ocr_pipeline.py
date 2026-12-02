import json
import unittest
from unittest.mock import Mock, patch

import fitz
import requests
from fastapi.testclient import TestClient

from src.api import endpoints
from src.services import ocr, ocr2
from src.services.ocr_provider import OCRProviderError
from src.utils.text_helpers import chunk_text


class TestOCRPipeline(unittest.TestCase):
    @patch.object(endpoints, "save_ocr_document")
    @patch.object(ocr2, "azure_fix_with_image_and_ministral", return_value="clean")
    @patch.object(ocr2, "OPENROUTER_API_KEY", "test-key")
    @patch.object(ocr2.requests, "post")
    def test_pdf_and_octet_stream_jpeg_use_jpeg_data_urls(self, post, repair, save):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": "raw text"}}],
        }
        with fitz.open() as document:
            document.new_page()
            pdf = document.tobytes()
        jpeg = ocr.render_pdf_pages_to_images(pdf, 96)[0]["bytes"]
        client = TestClient(endpoints.app)

        for upload in (("scan.pdf", pdf, "application/pdf"),
                       ("scan.JPG", jpeg, "application/octet-stream")):
            with self.subTest(filename=upload[0]):
                response = client.post("/ocr/v2", files={"file": upload})
                self.assertEqual(response.status_code, 200)
                content = json.loads(post.call_args.kwargs["data"])["messages"][1]["content"]
                self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/"))
                self.assertEqual(repair.call_args.kwargs["mime_type"], "image/jpeg")
                save.assert_called_with(upload[0], [{"page_number": 1, "MD_text": "clean"}])

    @patch.object(endpoints, "save_ocr_document")
    @patch.object(ocr, "GOOGLE_VISION_API_KEY", "test-key")
    @patch.object(ocr, "VISION_RETRIES", 1)
    @patch.object(ocr.requests, "post", side_effect=requests.Timeout("private provider details"))
    def test_vision_failure_is_distinct_from_a_blank_page(self, post, save):
        client = TestClient(endpoints.app)
        files = {"file": ("scan.png", b"test", "image/png")}
        response = client.post("/ocr/v1", files=files)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": "OCR provider failed"})
        save.assert_not_called()

        post.side_effect = None
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {"responses": [{}]}
        response = client.post("/ocr/v1", files=files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [{"page_number": 1, "MD_text": ""}])
        save.assert_called_once()

    @patch.object(endpoints, "save_ocr_document")
    @patch.object(ocr2, "OPENROUTER_API_KEY", "test-key")
    @patch.object(ocr2, "OPENROUTER_RETRIES", 1)
    @patch.object(ocr2.requests, "post")
    def test_malformed_openrouter_completion_is_not_stored(self, post, save):
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {"choices": []}
        response = TestClient(endpoints.app).post(
            "/ocr/v2", files={"file": ("scan.png", b"test", "image/png")}
        )
        self.assertEqual(response.status_code, 502)
        save.assert_not_called()

    @patch.object(ocr, "_azure_chat_url", return_value="https://azure.invalid")
    @patch.object(ocr.requests, "post", return_value=Mock(status_code=503))
    def test_azure_v1_http_error_becomes_an_ocr_provider_error(self, *_):
        with self.assertRaises(OCRProviderError):
            ocr.azure_chat_completions([])

    @patch.object(ocr2, "AZURE_OCR2_API_KEY", "test-key")
    @patch.object(ocr2, "AZURE_OCR2_ENDPOINT", "https://azure.invalid")
    @patch.object(ocr2.time, "sleep")
    @patch.object(ocr2.openai, "AzureOpenAI")
    def test_azure_v2_retries_invalid_completions(self, azure, sleep):
        create = azure.return_value.chat.completions.create
        invalid_completion = Mock()
        invalid_completion.model_dump.return_value = {"choices": []}
        create.side_effect = ["invalid response", invalid_completion, invalid_completion]

        with self.assertRaises(OCRProviderError):
            ocr2.azure_fix_with_image_and_ministral("raw", b"image")

        self.assertEqual(create.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_long_paragraphs_keep_text_and_respect_chunk_limit(self):
        unbroken = "Ə" * 12000
        chunks = chunk_text(unbroken, 9000)
        self.assertEqual([len(chunk) for chunk in chunks], [9000, 3000])
        self.assertEqual("".join(chunks), unbroken)
        text = "bir iki uc dord"
        self.assertEqual(chunk_text(text, 8), ["bir iki", "uc dord"])

    @patch.object(ocr2, "MAX_OCR_CHARS_PER_CHUNK", 6)
    @patch.object(ocr2, "openrouter_ocr_ministral", return_value="Привет\n\nworld")
    @patch.object(ocr2, "azure_fix_with_image_and_ministral", side_effect=["latin", "Привет", "world"])
    def test_cyrillic_retry_only_resends_the_affected_chunk(self, repair, _):
        self.assertEqual(ocr2.run_ocr2_pipeline(b"image"), "Привет\n\nworld")
        self.assertEqual(
            [call.kwargs["ocr_text"] for call in repair.call_args_list],
            ["Привет", "Привет", "world"],
        )
