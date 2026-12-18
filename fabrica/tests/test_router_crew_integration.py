"""Integracao equipe interna x roteador Groq->Gemma4->local (100% mock)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from internal_crew import ROLE_SYSTEM_PROMPTS, CrewRole
from llm_router import HttpResponse
from router_crew_adapter import ROLE_TO_TASK, build_router_crew


class FakeTransport:
    """Simula Groq/Gemini sem rede; registra URLs chamadas."""

    def __init__(self, *, fail_groq: bool = False) -> None:
        self.fail_groq = fail_groq
        self.urls: list[str] = []

    def __call__(self, request):
        self.urls.append(request.url)
        if "groq" in request.url:
            if self.fail_groq:
                return HttpResponse(500, {}, b'{"error":"boom"}')
            body = {
                "choices": [{"message": {"content": json.dumps({"via": "groq", "ok": True})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            return HttpResponse(200, {}, json.dumps(body).encode())
        body = {
            "candidates": [
                {"content": {"parts": [{"text": json.dumps({"via": "gemma", "ok": True})}]}}
            ],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        }
        return HttpResponse(200, {}, json.dumps(body).encode())


class RouterCrewIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["FABRICA_STATE_DIR"] = self.tmp.name
        os.environ["GROQ_API_KEY"] = "fake-test-key"
        os.environ["GEMINI_API_KEY"] = "fake-test-key"

    def tearDown(self) -> None:
        self.tmp.cleanup()
        for k in ("FABRICA_STATE_DIR", "GROQ_API_KEY", "GEMINI_API_KEY"):
            os.environ.pop(k, None)

    def _adapter(self, transport):
        crew = build_router_crew(transport=transport)
        return crew.vlm

    def test_role_task_mapping(self) -> None:
        self.assertEqual(ROLE_TO_TASK[CrewRole.PRODUTOR], "produtor")
        self.assertEqual(ROLE_TO_TASK[CrewRole.CRITICO], "vision")

    def test_groq_first(self) -> None:
        t = FakeTransport()
        out = self._adapter(t).infer_structured(
            role=CrewRole.PRODUTOR,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.PRODUTOR],
            payload={"task": "gerar_roteiro"},
        )
        self.assertEqual(out["via"], "groq")
        self.assertTrue(any("groq" in u for u in t.urls))

    def test_gemma_fallback_when_groq_fails(self) -> None:
        t = FakeTransport(fail_groq=True)
        out = self._adapter(t).infer_structured(
            role=CrewRole.DIRETOR,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.DIRETOR],
            payload={"task": "emitir_ordem"},
        )
        self.assertIn(out["via"], {"gemma", "groq"} | {"gemma"})
        self.assertEqual(out["via"], "gemma")

    def test_local_fallback_without_keys(self) -> None:
        os.environ.pop("GROQ_API_KEY", None)
        os.environ.pop("GEMINI_API_KEY", None)
        t = FakeTransport(fail_groq=True)
        out = self._adapter(t).infer_structured(
            role=CrewRole.CONTINUIDADE,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.CONTINUIDADE],
            payload={"task": "atualizar_quadro", "cena_id": "c01"},
        )
        self.assertIsInstance(out, dict)
        self.assertTrue(out)


if __name__ == "__main__":
    unittest.main()
