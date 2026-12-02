import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient

from src.api import endpoints
from src.services import llm, ocr


CHAT_REQUEST = {"json": [{"role": "user", "content": "Question"}]}
OCR_REQUEST = {"files": {"file": ("scan.png", b"image", "image/png")}}


class TestAPIConcurrency(unittest.TestCase):
    @patch.object(endpoints, "save_ocr_document")
    @patch.object(endpoints, "get_all_documents", return_value=[])
    def test_health_responds_while_each_provider_call_waits(self, *_):
        routes = (
            ("/ocr/v1", "run_vision_ocr_best", OCR_REQUEST, ""),
            ("/ocr/v2", "run_ocr2_pipeline", OCR_REQUEST, "text"),
            ("/llm", "generate_chat_response", CHAT_REQUEST, "answer"),
        )
        for route, provider, request, result in routes:
            with self.subTest(route=route):
                entered, release = Event(), Event()

                def slow_provider(*args, **kwargs):
                    entered.set()
                    if not release.wait(timeout=5):
                        raise TimeoutError("Health check was blocked by the provider call")
                    return result

                # Using TestClient as a context manager shares one ASGI event loop.
                with patch.object(endpoints, provider, side_effect=slow_provider):
                    with TestClient(endpoints.app) as client, ThreadPoolExecutor(2) as callers:
                        pending = callers.submit(client.post, route, **request)
                        try:
                            self.assertTrue(entered.wait(timeout=3))
                            health = callers.submit(client.get, "/health").result(timeout=3)
                            self.assertEqual(health.status_code, 200)
                            self.assertFalse(pending.done())
                        finally:
                            release.set()
                        self.assertEqual(pending.result(timeout=3).status_code, 200)

    def test_pdf_rendering_uses_one_dedicated_worker(self):
        with patch.object(ocr, "_render_pdf_pages", side_effect=lambda *_: get_ident()):
            with ThreadPoolExecutor(2) as callers:
                renders = [callers.submit(ocr.render_pdf_pages_to_images, b"pdf", 96) for _ in range(4)]
                workers = {render.result(timeout=3) for render in renders}
        self.assertEqual(len(workers), 1)
        self.assertNotIn(get_ident(), workers)


@patch.object(endpoints, "get_all_documents", return_value=[])
class TestChatProviderErrors(unittest.TestCase):
    @patch.object(llm.requests, "post")
    def test_provider_errors_return_502(self, post, _):
        client = TestClient(endpoints.app)
        for status, body in ((503, {}), (200, {"choices": []})):
            with self.subTest(status=status):
                post.return_value = Mock(status_code=status)
                post.return_value.json.return_value = body
                response = client.post("/llm", **CHAT_REQUEST)
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json(), {"detail": "Chat provider failed"})
        post.side_effect = requests.Timeout("private provider details")
        response = client.post("/llm", **CHAT_REQUEST)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": "Chat provider failed"})

    @patch.object(llm.time, "sleep")
    @patch.object(llm.requests, "post", return_value=Mock(status_code=429))
    def test_exhausted_provider_rate_limit_returns_503(self, post, sleep, _):
        response = TestClient(endpoints.app).post("/llm", **CHAT_REQUEST)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Chat provider rate limit reached"})
        self.assertEqual(post.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2])
