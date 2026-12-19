import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import main

RESULT = {
    "answer": "Five product lines [1].",
    "contexts": [{"ticker": "AAPL", "doc_id": "d", "chunk_id": "d-0", "text": "secret text", "score": None}],
    "retries": 1,
    "is_sufficient": False,
    "citation_check": {"status": "verified"},
    "trace": ["Retrieved 1 chunks"],
}


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual((response.status_code, response.json()), (200, {"status": "ok"}))

    def test_ask_returns_answer_sources_and_trace(self):
        with mock.patch.object(main, "run_agent", return_value=RESULT):
            response = self.client.post("/ask", json={"question": "Segments?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "question": "Segments?",
            "answer": "Five product lines [1].",
            "sources": [{"ticker": "AAPL", "doc_id": "d", "chunk_id": "d-0", "score": None}],
            "retries": 1,
            "context_sufficient": False,
            "citation_status": "verified",
            "trace": ["Retrieved 1 chunks"],
        })

    def test_invalid_questions_are_rejected_without_running_the_agent(self):
        with mock.patch.object(main, "run_agent") as run:
            for body in ({}, {"question": ""}, {"question": "x" * 2001}):
                with self.subTest(body=str(body)[:40]):
                    self.assertEqual(self.client.post("/ask", json=body).status_code, 422)
        run.assert_not_called()

    def test_agent_error_is_a_502_without_internal_details(self):
        with mock.patch.object(main, "run_agent", side_effect=RuntimeError("password=hunter2")):
            response = self.client.post("/ask", json={"question": "q"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": "Agent execution failed: RuntimeError"})

    def test_weaviate_settings_come_from_the_environment(self):
        env = {"WEAVIATE_HOST": "weaviate", "WEAVIATE_PORT": "9000", "WEAVIATE_GRPC_PORT": "9001"}
        with mock.patch.dict(os.environ, env), mock.patch.object(main, "run_agent", return_value=RESULT) as run:
            self.client.post("/ask", json={"question": "q"})
        run.assert_called_once_with("q", weaviate_host="weaviate", weaviate_port=9000, weaviate_grpc_port=9001)


if __name__ == "__main__":
    unittest.main()
