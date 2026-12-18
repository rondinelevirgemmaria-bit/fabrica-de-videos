"""Liga a equipe interna (internal_crew) ao roteador Groq -> Gemma 4 -> local.

Integracao autorizada por Rondinele em 2026-12-15. Nenhuma chave real neste
codigo: o roteador le segredos apenas de variaveis de ambiente ou Kaggle
Secrets com os labels reais GROQ_API_KEY_1..GROQ_API_KEY_4 e 'GEMINI_API_KEY'
(fallback GROQ_API_KEY/GEMINI_API_KEY; mesma org, quota compartilhada).

Divisao de tarefas (task -> tier do roteador):
- ProdutorDeLinha        -> "produtor"     (Groq strong gpt-oss-120b)
- SupervisorContinuidade -> "continuidade" (Groq light gpt-oss-20b)
- DiretorTecnico         -> "diretor"      (Groq light gpt-oss-20b)
- CriticoVisual          -> "vision"       (Groq qwen3.8-27b, 1 contact sheet)
Fallback 1: Gemma 4 via Gemini API. Fallback 2: modelo local residente
(por padrao o VLM da cuda:1 embrulhado; em testes, MockVLMAdapter).
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

from internal_crew import ROLE_SYSTEM_PROMPTS, CrewRole, InternalCrewOrchestrator, MockVLMAdapter, VLMAdapter
from llm_router import LLMRouter, LocalGenerationResult, RouterConfig

ROLE_TO_TASK: dict[CrewRole, str] = {
    CrewRole.PRODUTOR: "produtor",
    CrewRole.CONTINUIDADE: "continuidade",
    CrewRole.DIRETOR: "diretor",
    CrewRole.CRITICO: "vision",
}

_ROLE_MARKER = re.compile(r"\[CREW_ROLE=([A-Za-z]+)\]")


class LocalCrewFallback:
    """LocalModelAdapter do roteador embrulhando um VLMAdapter local (cuda:1).

    O papel da equipe viaja num marcador no system prompt e o payload JSON
    no conteudo do usuario, para o fallback local responder no mesmo contrato
    tipado que a equipe espera das APIs.
    """

    def __init__(self, vlm: VLMAdapter | None = None) -> None:
        self.vlm: VLMAdapter = vlm or MockVLMAdapter()
        self._loaded = False

    def preload(self) -> None:
        ensure = getattr(self.vlm, "ensure_loaded", None)
        if callable(ensure):
            ensure()
        self._loaded = True

    def healthcheck(self) -> bool:
        return self._loaded

    def generate(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LocalGenerationResult:
        system = ""
        user_text = ""
        images: list[bytes] = []
        for msg in messages:
            content = msg.get("content")
            if msg.get("role") == "system" and isinstance(content, str):
                system = content
            elif isinstance(content, str):
                user_text = content
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        user_text = str(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        url = str((part.get("image_url") or {}).get("url", ""))
                        if "," in url:
                            try:
                                images.append(base64.b64decode(url.split(",", 1)[1]))
                            except Exception:
                                pass
        match = _ROLE_MARKER.search(system)
        role = CrewRole(match.group(1)) if match else CrewRole.PRODUTOR
        try:
            payload = json.loads(user_text) if user_text.strip() else {}
        except json.JSONDecodeError:
            payload = {"task": "freeform", "prompt": user_text}
        result = self.vlm.infer_structured(
            role=role,
            system_prompt=ROLE_SYSTEM_PROMPTS[role],
            payload=payload if isinstance(payload, dict) else {"payload": payload},
            images=images,
        )
        return LocalGenerationResult(text=json.dumps(result, ensure_ascii=False))


class RouterVLMAdapter(VLMAdapter):
    """VLMAdapter cuja inferencia passa pelo roteador Groq->Gemma4->local."""

    device = "api+local"

    def __init__(self, router: LLMRouter) -> None:
        self.router = router
        self.last_response_meta: dict[str, Any] = {}

    def infer_structured(
        self,
        *,
        role: CrewRole,
        system_prompt: str,
        payload: dict[str, Any],
        images: list[bytes] | None = None,
    ) -> dict[str, Any]:
        prompt = json.dumps(payload, ensure_ascii=False)
        messages: list[dict[str, Any]] | None = None
        if images:
            # Politica do roteador: 1 contact sheet por chamada de visao.
            sheet = images[0]
            messages = [
                {"role": "system", "content": f"[CREW_ROLE={role.value}] {system_prompt}"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(sheet).decode("ascii")
                            },
                        },
                    ],
                },
            ]
        resp = self.router.complete(
            messages=messages,
            system=None if messages else f"[CREW_ROLE={role.value}] {system_prompt}",
            prompt=None if messages else prompt,
            task=ROLE_TO_TASK[role],
            json_mode=True,
            job_id=str(payload.get("job_id") or "") or None,
            step=str(payload.get("step") or payload.get("task") or "") or None,
        )
        self.last_response_meta = {
            "provider": getattr(resp, "provider", None),
            "model": getattr(resp, "model", None),
            "fallback_used": getattr(resp, "fallback_used", None),
        }
        text = getattr(resp, "text", "") or ""
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"Resposta do roteador nao e objeto JSON: {type(parsed)}")
        return parsed


def build_router_crew(
    *,
    config_path: str | Path | None = None,
    local_vlm: VLMAdapter | None = None,
    transport: Any | None = None,
) -> InternalCrewOrchestrator:
    """Monta a equipe interna ligada ao roteador.

    Config: ROUTER_CONFIG (env) ou router_config.example.json ao lado deste
    arquivo. Ledger/checkpoint apontam para /kaggle/working/state por padrao;
    fora do Kaggle, FABRICA_STATE_DIR redireciona (testes usam tmp).
    """
    cfg_file = Path(
        config_path
        or os.environ.get("ROUTER_CONFIG")
        or Path(__file__).with_name("router_config.example.json")
    )
    config = RouterConfig.from_json_file(cfg_file)
    state_dir = os.environ.get("FABRICA_STATE_DIR")
    if state_dir:
        config = dataclasses.replace(
            config,
            ledger_path=Path(state_dir) / "llm_quota_ledger.json",
            checkpoint_path=Path(state_dir) / "llm_checkpoints.json",
        )
    router = LLMRouter(
        config,
        transport=transport,
        local_adapter=LocalCrewFallback(local_vlm),
    )
    return InternalCrewOrchestrator(RouterVLMAdapter(router))


def crew_from_env() -> InternalCrewOrchestrator:
    """FABRICA_LLM_ROUTER=1 liga o roteador; sem isso, equipe local/mock."""
    if os.environ.get("FABRICA_LLM_ROUTER", "").strip() in {"1", "true", "yes"}:
        return build_router_crew()
    return InternalCrewOrchestrator()
