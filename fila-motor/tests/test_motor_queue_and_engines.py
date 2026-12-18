"""Testes mock da Fila Unica do Motor, Troca de Motor 1-por-vez, Cache Local,
Fallback Sob Demanda do Roteador LLM, QC pre-Wan, Checkpoint/Retomada e DLQ.

100% offline, zero rede, zero GPU, zero segredos reais.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest

from drive_bus import DriveBus, LocalDriveBackend, LockConflictError
from engine_manager import (
    DatasetAdapterSpec,
    DownloadProhibitedError,
    EngineKind,
    LocalWeightsCache,
    MockDatasetAdapter,
    MockImageEngine,
    MockVideoEngine,
    MockVoiceEngine,
    SingleGPUEngineManager,
    WeightsCacheMissError,
)
from image_qc import (
    DefaultImageQCValidator,
    MockImageCorrector,
    PreVideoQCGate,
)
from job_queue import (
    MotorJobQueue,
    MotorJobStatus,
    MotorJobTipo,
    MotorQueuePaths,
)
from kaggle_entrypoint import VideoFactoryPipeline, WorkerAPIService
from llm_router import (
    CredentialConfig,
    HttpRequest,
    HttpResponse,
    LLMRouter,
    OnDemandLocalModelAdapter,
    RouterConfig,
    SecretProvider,
)
from stages.stage_visual_video import make_synthetic_pattern_png


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _MockHttpTransport:
    """Transporte HTTP mock deterministico para testar Groq -> Gemma4 -> Local sob demanda."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[HttpRequest] = []

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.calls.append(request)
        return self._handler(request)


class TestMotorQueueAndEngines(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.drive_backend = LocalDriveBackend(self.root / "drive")
        self.clock = _FakeClock()
        self.drive = DriveBus(self.drive_backend, time_fn=self.clock)
        self.cache_dir = self.root / "weights_cache"
        self.engine_mgr = SingleGPUEngineManager.build_mock_default(self.cache_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------
    # 1. IDEMPOTENCIA (MESMO PAYLOAD NUNCA RODA 2X)
    # ------------------------------------------------------------------

    def test_idempotency_same_payload_never_runs_twice(self) -> None:
        queue = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            time_fn=self.clock,
        )
        req = {
            "agente_dono": "smurf",
            "tipo": "imagem",
            "payload": {"prompt": "detetive noir sob chuva", "seed": 77},
        }
        r1 = queue.enqueue(req)
        r2 = queue.enqueue(req)

        self.assertFalse(r1.deduplicated)
        self.assertTrue(r2.deduplicated)
        self.assertEqual(r1.job.job_id, r2.job.job_id)
        self.assertEqual(r1.job.payload_hash, r2.job.payload_hash)

        res1 = queue.process_next()
        self.assertIsNotNone(res1)
        assert res1 is not None
        self.assertEqual(res1.status, MotorJobStatus.CONCLUIDO)

        img_engine = self.engine_mgr.engines[EngineKind.IMAGEM]
        assert isinstance(img_engine, MockImageEngine)
        self.assertEqual(img_engine.execute_count, 1)

        # Reenvio apos conclusao + tentativa de reprocessar o mesmo job_id nao executam de novo
        r3 = queue.enqueue(req)
        self.assertTrue(r3.deduplicated)
        self.assertEqual(r3.job.job_id, r1.job.job_id)

        res_rerun = queue.process_job(r1.job.job_id)
        self.assertEqual(res_rerun.status, MotorJobStatus.CONCLUIDO)
        self.assertEqual(res_rerun.etapas_executadas_nesta_rodada, [])
        self.assertEqual(img_engine.execute_count, 1)

    # ------------------------------------------------------------------
    # 2. LOCK UNICO (UM JOB POR VEZ NA PLACA)
    # ------------------------------------------------------------------

    def test_single_lock_blocks_second_worker_until_released(self) -> None:
        queue_w1 = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            worker_id="worker-gpu-A",
            time_fn=self.clock,
        )
        queue_w2 = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            worker_id="worker-gpu-B",
            time_fn=self.clock,
        )
        enq = queue_w1.enqueue(
            {"agente_dono": "mimo", "tipo": "voz", "payload": {"texto": "Teste de lock unico"}}
        )

        # Worker A segura a trava ativa na GPU
        self.drive.acquire_lock(job_id="outro-job", owner_id="worker-gpu-A", ttl_seconds=600)

        with self.assertRaises(LockConflictError):
            queue_w2.process_job(enq.job.job_id)

        # Worker A libera -> Worker B processa normalmente
        self.drive.release_lock("worker-gpu-A")
        res = queue_w2.process_job(enq.job.job_id)
        self.assertEqual(res.status, MotorJobStatus.CONCLUIDO)
        self.assertIsNone(self.drive.get_current_lock())

    # ------------------------------------------------------------------
    # 3. TROCA DE MOTOR UNLOAD -> VRAM CLEAR -> LOAD SEM DOWNLOAD + ADAPTER 1-POR-VEZ
    # ------------------------------------------------------------------

    def test_engine_switch_unloads_clears_vram_loads_from_cache_without_download(self) -> None:
        # Bloqueio explicito de download em runtime
        with self.assertRaises(DownloadProhibitedError):
            self.engine_mgr.weights_cache.download_weights("video/novo.safetensors", "https://example.invalid/x")
        self.assertEqual(self.engine_mgr.weights_cache.download_attempts, 0)
        self.assertEqual(self.engine_mgr.weights_cache.blocked_download_attempts, 1)

        # Peso faltante no cache falha sem tentar baixar
        missing_cache = LocalWeightsCache(self.root / "empty_cache", allow_download=False)
        with self.assertRaises(WeightsCacheMissError):
            missing_cache.resolve_weights_path("video/default_video")
        self.assertEqual(missing_cache.download_attempts, 0)

        # Alterna IMAGEM -> VIDEO -> VOZ mantendo no maximo 1 motor carregado por vez
        self.engine_mgr.switch_to(EngineKind.IMAGEM)
        self.assertEqual(len(self.engine_mgr.loaded_engines()), 1)
        self.assertEqual(self.engine_mgr.active_kind, EngineKind.IMAGEM)

        self.engine_mgr.switch_to(EngineKind.VIDEO)
        self.assertEqual(len(self.engine_mgr.loaded_engines()), 1)
        self.assertEqual(self.engine_mgr.active_kind, EngineKind.VIDEO)

        self.engine_mgr.switch_to(EngineKind.VOZ)
        self.assertEqual(len(self.engine_mgr.loaded_engines()), 1)
        self.assertEqual(self.engine_mgr.active_kind, EngineKind.VOZ)

        self.engine_mgr.unload_current()
        self.assertEqual(len(self.engine_mgr.loaded_engines()), 0)

        status = self.engine_mgr.get_status()
        self.assertEqual(status["max_simultaneous_loaded"], 1)
        self.assertEqual(status["download_attempts"], 0)
        self.assertGreaterEqual(status["vram_release_count"], 3)

        # Prova ordem exata: LOAD:imagem -> UNLOAD:imagem -> VRAM_CLEAR -> LOAD:video -> UNLOAD:video -> VRAM_CLEAR -> LOAD:voz
        ev = self.engine_mgr.event_history
        idx_load_img = ev.index("LOAD:imagem:mock-flux-schnell-fp8")
        idx_unload_img = ev.index("UNLOAD:imagem:mock-flux-schnell-fp8")
        idx_load_vid = ev.index("LOAD:video:mock-wan21-i2v-gguf")
        idx_unload_vid = ev.index("UNLOAD:video:mock-wan21-i2v-gguf")
        idx_load_voz = ev.index("LOAD:voz:mock-chatterbox-tts")

        self.assertLess(idx_load_img, idx_unload_img)
        self.assertEqual(ev[idx_unload_img + 1], "VRAM_CLEAR")
        self.assertLess(idx_unload_img + 1, idx_load_vid)
        self.assertLess(idx_load_vid, idx_unload_vid)
        self.assertEqual(ev[idx_unload_vid + 1], "VRAM_CLEAR")
        self.assertLess(idx_unload_vid + 1, idx_load_voz)

    def test_adapters_mount_one_at_a_time_from_local_cache(self) -> None:
        self.engine_mgr.weights_cache.seed_mock_weights(
            ["adapters/lora_noir.safetensors", "adapters/lora_anime.safetensors"]
        )
        ad1 = MockDatasetAdapter(
            DatasetAdapterSpec(
                adapter_id="lora_noir",
                adapter_type="lora",
                weights_relpath="adapters/lora_noir.safetensors",
                compatible_kind=EngineKind.IMAGEM,
            )
        )
        ad2 = MockDatasetAdapter(
            DatasetAdapterSpec(
                adapter_id="lora_anime",
                adapter_type="lora",
                weights_relpath="adapters/lora_anime.safetensors",
                compatible_kind=EngineKind.IMAGEM,
            )
        )

        self.engine_mgr.adapter_manager.mount_one(ad1)
        self.assertTrue(ad1.is_mounted)
        self.assertFalse(ad2.is_mounted)

        self.engine_mgr.adapter_manager.mount_one(ad2)
        self.assertFalse(ad1.is_mounted)
        self.assertTrue(ad2.is_mounted)
        self.assertEqual(self.engine_mgr.adapter_manager.max_simultaneous_adapters, 1)
        self.assertEqual(
            self.engine_mgr.adapter_manager.history,
            ["ADAPTER_MOUNT:lora_noir", "ADAPTER_UNMOUNT:lora_noir", "ADAPTER_MOUNT:lora_anime"],
        )

    # ------------------------------------------------------------------
    # 4. MODELO DE RESERVA SOB DEMANDA SO EM FALHA DE API GROQ/GEMMA
    # ------------------------------------------------------------------

    def test_on_demand_local_fallback_never_loads_when_api_succeeds_and_unloads_after_fallback(self) -> None:
        reserve_adapter = OnDemandLocalModelAdapter(
            lambda **kwargs: "Resposta do modelo local de reserva"
        )
        secrets = SecretProvider(
            environ={"GROQ_TEST_KEY": "MOCK_KEY_test_key_123456", "GEMINI_TEST_KEY": "MOCK_KEY"},
            sources=("env",),
        )
        cfg = RouterConfig.default(
            groq_org_id="org-main",
            groq_secret_names=("GROQ_TEST_KEY",),
            gemini_secret_name="GEMINI_TEST_KEY",
        )

        # Caso A: API Groq responde 200 OK -> modelo de reserva NUNCA carrega
        def _ok_groq(_req: HttpRequest) -> HttpResponse:
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "OK via Groq"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")
            return HttpResponse(status_code=200, headers={}, body=body)

        router_ok = LLMRouter(
            cfg,
            secret_provider=secrets,
            transport=_MockHttpTransport(_ok_groq),
            local_adapter=reserve_adapter,
        )
        # Nao deve ter pre-carregado no __init__
        self.assertFalse(reserve_adapter.is_loaded)
        self.assertEqual(reserve_adapter.load_count, 0)

        resp_ok = router_ok.complete(
            task="strong",
            messages=[{"role": "user", "content": "Resumo curto"}],
        )
        self.assertEqual(resp_ok.provider, "groq")
        self.assertFalse(reserve_adapter.is_loaded)
        self.assertEqual(reserve_adapter.load_count, 0)
        self.assertEqual(reserve_adapter.unload_count, 0)

        # Caso B: Groq e Gemma4 falham (503) -> carrega reserva sob demanda e descarrega ao terminar
        def _all_remote_fail(_req: HttpRequest) -> HttpResponse:
            return HttpResponse(
                status_code=503,
                headers={},
                body=b'{"error": {"message": "service unavailable"}}',
            )

        router_fail = LLMRouter(
            cfg,
            secret_provider=secrets,
            transport=_MockHttpTransport(_all_remote_fail),
            local_adapter=reserve_adapter,
        )
        self.assertFalse(reserve_adapter.is_loaded)
        self.assertEqual(reserve_adapter.load_count, 0)

        resp_fb = router_fail.complete(
            task="strong",
            messages=[{"role": "user", "content": "Fallback necessario"}],
        )
        self.assertEqual(resp_fb.provider, "local")
        self.assertTrue(resp_fb.fallback_used)
        self.assertEqual(resp_fb.text, "Resposta do modelo local de reserva")
        # Carregou 1x sob demanda e descarregou imediatamente ao concluir
        self.assertFalse(reserve_adapter.is_loaded)
        self.assertEqual(reserve_adapter.load_count, 1)
        self.assertEqual(reserve_adapter.unload_count, 1)
        self.assertEqual(reserve_adapter.event_history, ["RESERVE_LOAD", "RESERVE_UNLOAD"])

    # ------------------------------------------------------------------
    # 5. QC / CORRECAO DE IMAGEM ANTES DO WAN (APROVA CORRIGIDA E BLOQUEIA RUIM)
    # ------------------------------------------------------------------

    def test_qc_corrects_blurry_image_before_wan_and_blocks_wan_when_unrecoverable(self) -> None:
        blurry_png = make_synthetic_pattern_png(seed=1, sharpness_contrast=2)
        blurry_b64 = base64.b64encode(blurry_png).decode("utf-8")

        # Caso 1: corretor consegue corrigir na tentativa 1 -> Wan executa
        qc_fix = PreVideoQCGate(
            validator=DefaultImageQCValidator(min_sharpness=100.0),
            corrector=MockImageCorrector(target_contrast=220, succeed_on_attempt=1),
            max_correction_attempts=2,
        )
        queue_fix = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            pre_video_qc=qc_fix,
            time_fn=self.clock,
        )
        enq1 = queue_fix.enqueue(
            {
                "agente_dono": "diretor",
                "tipo": "video",
                "payload": {"prompt": "camera lenta", "anchor_image_b64": blurry_b64},
            }
        )
        res1 = queue_fix.process_job(enq1.job.job_id)
        self.assertEqual(res1.status, MotorJobStatus.CONCLUIDO)
        vid_engine = self.engine_mgr.engines[EngineKind.VIDEO]
        assert isinstance(vid_engine, MockVideoEngine)
        self.assertEqual(vid_engine.execute_count, 1)

        # Caso 2: imagem irrecuperavel -> QC bloqueia e Wan NUNCA executa (vai para DLQ)
        qc_strict = PreVideoQCGate(
            validator=DefaultImageQCValidator(min_sharpness=100.0),
            corrector=MockImageCorrector(target_contrast=220, succeed_on_attempt=99),
            max_correction_attempts=2,
        )
        queue_strict = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            pre_video_qc=qc_strict,
            time_fn=self.clock,
        )
        enq2 = queue_strict.enqueue(
            {
                "agente_dono": "diretor",
                "tipo": "video",
                "payload": {"prompt": "cena bloqueada", "anchor_image_b64": blurry_b64},
            }
        )
        res2 = queue_strict.process_job(enq2.job.job_id)
        self.assertEqual(res2.status, MotorJobStatus.DLQ)
        self.assertIsNotNone(res2.dlq_path)
        self.assertTrue(self.drive.exists(res2.dlq_path or ""))
        # Wan NAO foi chamado para o job bloqueado (permanece 1 do caso anterior)
        self.assertEqual(vid_engine.execute_count, 1)

    # ------------------------------------------------------------------
    # 6. DLQ SEM TRAVAR A FILA + AVISO AO DONO
    # ------------------------------------------------------------------

    def test_dlq_failure_does_not_block_next_job_and_notifies_owners(self) -> None:
        notified: list[tuple[str, str]] = []
        qc_strict = PreVideoQCGate(
            validator=DefaultImageQCValidator(min_sharpness=100.0),
            corrector=None,
            max_correction_attempts=0,
        )
        queue = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            pre_video_qc=qc_strict,
            owner_notifier=lambda dono, payload: notified.append((dono, payload["status"])),
            time_fn=self.clock,
        )
        bad_img_b64 = base64.b64encode(b"not-a-valid-png").decode("utf-8")

        j_fail = queue.enqueue(
            {
                "agente_dono": "agente_a",
                "tipo": "video",
                "prioridade": 1,
                "payload": {"prompt": "vai falhar no qc", "anchor_image_b64": bad_img_b64},
            }
        )
        j_ok = queue.enqueue(
            {
                "agente_dono": "agente_b",
                "tipo": "voz",
                "prioridade": 2,
                "payload": {"texto": "Fala entregue sem travar a fila"},
            }
        )

        results = queue.process_all()
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].job_id, j_fail.job.job_id)
        self.assertEqual(results[0].status, MotorJobStatus.DLQ)
        self.assertEqual(results[1].job_id, j_ok.job.job_id)
        self.assertEqual(results[1].status, MotorJobStatus.CONCLUIDO)
        self.assertTrue(any(p.endswith(".wav") for p in results[1].output_paths))
        self.assertEqual(notified, [("agente_a", "DLQ"), ("agente_b", "CONCLUIDO")])
        self.assertTrue(self.drive.exists(MotorQueuePaths.owner_notification_file(j_ok.job.job_id)))

    # ------------------------------------------------------------------
    # 7. CHECKPOINT E RETOMADA SEM REFAZER ETAPAS CONCLUIDAS
    # ------------------------------------------------------------------

    def test_checkpoint_and_resume_skips_completed_steps(self) -> None:
        queue = MotorJobQueue(
            drive=self.drive,
            engine_manager=self.engine_mgr,
            time_fn=self.clock,
        )
        enq = queue.enqueue(
            {
                "agente_dono": "produtor",
                "tipo": "video",
                "payload": {"prompt": "floresta neon com neblina", "seed": 11},
            }
        )

        # Rodada 1: pausa logo apos qc_pre_video (ja rodou preparar + gerar_keyframe + qc_pre_video)
        res_p1 = queue.process_next(stop_after_step="qc_pre_video")
        self.assertIsNotNone(res_p1)
        assert res_p1 is not None
        self.assertEqual(res_p1.status, MotorJobStatus.PAUSADO)
        self.assertEqual(
            res_p1.etapas_executadas_nesta_rodada,
            ["preparar", "gerar_keyframe", "qc_pre_video"],
        )

        img_engine = self.engine_mgr.engines[EngineKind.IMAGEM]
        vid_engine = self.engine_mgr.engines[EngineKind.VIDEO]
        assert isinstance(img_engine, MockImageEngine)
        assert isinstance(vid_engine, MockVideoEngine)
        self.assertEqual(img_engine.execute_count, 1)
        self.assertEqual(vid_engine.execute_count, 0)
        self.assertTrue(self.drive.exists(MotorQueuePaths.checkpoint_file(enq.job.job_id)))

        # Rodada 2: retoma do checkpoint sem refazer keyframe nem QC
        self.clock.advance(12.5)
        res_p2 = queue.process_next()
        self.assertIsNotNone(res_p2)
        assert res_p2 is not None
        self.assertEqual(res_p2.status, MotorJobStatus.CONCLUIDO)
        self.assertEqual(res_p2.etapas_executadas_nesta_rodada, ["gerar_video", "entregar_output"])
        self.assertEqual(img_engine.execute_count, 1)  # Nao regerou keyframe!
        self.assertEqual(vid_engine.execute_count, 1)

        st = queue.get_status(enq.job.job_id)
        self.assertEqual(st["status"], "CONCLUIDO")
        self.assertEqual(st["percentual"], 100.0)
        self.assertGreaterEqual(st["tempo_decorrido_seg"], 12.5)

    # ------------------------------------------------------------------
    # 8. PRIORIDADE / FURA-FILA AUDITADO + ROTAS API /v1/motor/...
    # ------------------------------------------------------------------

    def test_priority_fura_fila_and_worker_api_motor_routes(self) -> None:
        pipeline = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "staging",
            engine_manager=self.engine_mgr,
            time_fn=self.clock,
        )
        service = WorkerAPIService(
            pipeline,
            api_token="mock-secret-token-for-unit-test-only",
        )
        auth = "Bearer mock-secret-token-for-unit-test-only"

        # Sem token -> 401
        code_401, _ = service.handle_request("GET", "/v1/motor/queue", auth_header=None)
        self.assertEqual(code_401, 401)

        # Pedido normal entra primeiro
        c1, d1 = service.handle_request(
            "POST",
            "/v1/motor/jobs",
            auth_header=auth,
            json_body={
                "agente_dono": "agente_normal",
                "tipo": "imagem",
                "prioridade": 5,
                "payload": {"prompt": "paisagem calma"},
            },
        )
        self.assertEqual(c1, 202)
        self.assertEqual(d1["posicao_fila"], 1)

        # Pedido pagante fura a fila para posicao 1 com registro de auditoria
        c2, d2 = service.handle_request(
            "POST",
            "/v1/motor/jobs",
            auth_header=auth,
            json_body={
                "agente_dono": "cliente_vip",
                "tipo": "voz",
                "prioridade": 5,
                "pagante": True,
                "fura_fila_motivo": "campanha_pagante_urgente",
                "payload": {"texto": "Locucao prioritaria"},
            },
        )
        self.assertEqual(c2, 202)
        self.assertEqual(d2["posicao_fila"], 1)

        # Status do normal agora e posicao 2
        cs, ds = service.handle_request(
            "GET",
            f"/v1/motor/jobs/{d1['job_id']}/status",
            auth_header=auth,
        )
        self.assertEqual(cs, 200)
        self.assertEqual(ds["posicao_fila"], 2)
        self.assertEqual(ds["etapa"], "enfileirado")
        self.assertEqual(ds["percentual"], 0.0)

        # Processa proximo -> deve pegar o pagante primeiro
        cp, dp = service.handle_request("POST", "/v1/motor/process-next", auth_header=auth)
        self.assertEqual(cp, 200)
        self.assertTrue(dp["processed"])
        self.assertEqual(dp["job_id"], d2["job_id"])
        self.assertEqual(dp["status"], "CONCLUIDO")


if __name__ == "__main__":
    unittest.main()
