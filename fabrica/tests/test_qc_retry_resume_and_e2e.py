"""Testes ponta a ponta: QC aprova/reprova, retry cirurgico, gerar-mais, DLQ, checkpoint/resume 12h,
triagem SO_BRIEFING, modos BATCH/SERVER autenticados e empacotador dry-run.
"""

from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path
from typing import Any

from build_kaggle_datasets import prepare_kaggle_dataset_bundles
from drive_bus import DriveBus, DrivePaths, LocalDriveBackend
from internal_crew import InternalCrewOrchestrator, MockVLMAdapter
from kaggle_entrypoint import MockTunnelAdapter, VideoFactoryPipeline, WorkerAPIService
from schemas import (
    JobManifest,
    JobStatus,
    KaggleEndpointInfo,
    NivelCompletude,
    PlanoLacunas,
    PostMortemProducao,
    RCALog,
    RelatorioExecucao,
    StudioBrain,
)
from stages.stage_assembly import MockWebhookNotifier
from stages.stage_visual_video import (
    MockLipSyncEngineAdapter,
    MockVideoEngineAdapter,
    make_synthetic_pattern_png,
)
from tests.test_drive_lock_and_memory import FakeClock
from tests.test_schemas_and_states import SAMPLE_PORTO_MANIFEST


class TestQCRetryResumeServerAndEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.clock = FakeClock()
        self.backend = LocalDriveBackend(self.root / "drive")
        self.drive = DriveBus(self.backend, time_fn=self.clock)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_porto_job(self, **overrides: Any) -> JobManifest:
        data = dict(SAMPLE_PORTO_MANIFEST, **overrides)
        manifest = JobManifest.model_validate(data)
        jid = manifest.job_id
        self.drive.write_model_atomic(DrivePaths.job_manifest(jid), manifest)
        # Sobe imagem base da c01 e trilha sonora para testar fluxo hibrido realista
        self.drive.write_bytes_atomic(
            DrivePaths.job_asset(jid, "assets/cenas/porto_inicial.png"),
            make_synthetic_pattern_png(seed=11, sharpness_contrast=200),
        )
        self.drive.write_bytes_atomic(
            DrivePaths.job_asset(jid, "assets/trilha_suspense.mp3"),
            b"FAKE_MP3_SOUNDTRACK_BYTES",
        )
        return manifest

    def test_qc_retry_surgical_adjustment_and_auto_generate_more_when_clip_is_short(self) -> None:
        manifest = self._seed_porto_job()
        jid = manifest.job_id

        # Hook do Critico: reprova c02_t1 na tentativa 1 com nota 5.4 + promove licao global; aprova na tentativa 2
        def critic_hook(alvo_id: str, payload: dict[str, Any], images: list[bytes]) -> dict[str, Any] | None:
            attempt = int(payload.get("tentativa_idx", 1))
            if alvo_id == "c02_t1" and attempt == 1:
                return {
                    "nota_media": 5.4,
                    "score_fisica": 5.2,
                    "score_identidade": 6.0,
                    "score_prompt": 5.0,
                    "falta_conteudo_ou_curto": False,
                    "o_que_ficou_bom": ["expressao facial tensa"],
                    "o_que_falhou": ["motion blur excessivo nas maos"],
                    "ajuste_recomendado": "Reduzir motion_strength em 0.15 e bloquear blur nas maos",
                    "reduzir_motion_delta": 0.15,
                    "adicionar_negativo": "blurred hands",
                    "promover_a_licao_global": True,
                    "licao_global_texto": "negativo: blurred hands",
                }
            return None

        # c01_t1 nasce curto na tentativa 1 -> aciona GERAR_MAIS automatico e completa frames na tentativa 2!
        video_engine = MockVideoEngineAdapter(short_clip_first_attempt_takes={"c01_t1"})
        lipsync_engine = MockLipSyncEngineAdapter()
        notifier = MockWebhookNotifier()
        crew = InternalCrewOrchestrator(MockVLMAdapter(critic_hook=critic_hook))

        pipeline = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "staging",
            crew=crew,
            video_adapter=video_engine,
            lipsync_adapter=lipsync_engine,
            notifier=notifier,
            time_fn=self.clock,
        )

        summary = pipeline.run_job(jid)
        self.assertEqual(summary.final_status, JobStatus.CONCLUIDO)
        self.assertEqual(summary.dlq_takes, [])
        # 4 ondas GPU na cuda:0 (Onda 1 TTS, Onda 3 Keyframe c02, Onda 4 Video, Onda 5 LipSync c02) -> 4 limpezas VRAM!
        self.assertEqual(summary.vram_cleanups_cuda0, 4)

        # Verifica ajuste cirurgico de motion_strength em c02_t1 (0.45 -> 0.30) e troca de seed
        c02_calls = [c for c in video_engine.calls if c["alvo_id"] == "c02_t1"]
        self.assertEqual(len(c02_calls), 2)
        self.assertAlmostEqual(float(c02_calls[0]["motion_strength"]), 0.45)
        self.assertAlmostEqual(float(c02_calls[1]["motion_strength"]), 0.30)
        self.assertNotEqual(c02_calls[0]["seed"], c02_calls[1]["seed"])

        # Verifica GERAR_MAIS automatico em c01_t1 (2 tentativas ate bater contagem de frames do Relogio Mestre)
        c01_calls = [c for c in video_engine.calls if str(c["alvo_id"]).startswith("c01_t1")]
        self.assertEqual(len(c01_calls), 2)

        # Verifica Lip-Sync seletivo: SOMENTE takes de c02 (precisa_lipsync=True), jamais c01 (narracao_off)
        self.assertTrue(all(tid.startswith("c02_") for tid in lipsync_engine.processed_takes))
        self.assertGreaterEqual(len(lipsync_engine.processed_takes), 1)

        # Verifica promocao de licao para studio_brain.json
        brain = self.drive.read_model(DrivePaths.STUDIO_BRAIN, StudioBrain)
        self.assertIn("negativo: blurred hands", brain.licoes_universais)

        # Verifica entrega final em /05_FINAL/ e notificacao unica (Calm Tech = 1 evento)
        relatorio = self.drive.read_model(DrivePaths.relatorio_execucao(jid), RelatorioExecucao)
        self.assertTrue(relatorio.ducking_trilha_aplicado)
        self.assertTrue(self.drive.exists(DrivePaths.video_final(jid)))
        post_mortem = self.drive.read_model(DrivePaths.post_mortem(jid), PostMortemProducao)
        self.assertEqual(post_mortem.nivel_completude_entrada, NivelCompletude.PARCIAL)
        self.assertEqual(len(notifier.events), 1)
        self.assertEqual(notifier.events[0][0], "PRODUCAO_FINALIZADA")

    def test_qc_exhausts_retry_budget_and_routes_best_attempt_to_dlq(self) -> None:
        manifest = self._seed_porto_job(max_tentativas_take=3)
        jid = manifest.job_id

        scores_by_attempt = {1: 4.2, 2: 6.4, 3: 5.1}

        def always_fail_c02(alvo_id: str, payload: dict[str, Any], images: list[bytes]) -> dict[str, Any] | None:
            if alvo_id == "c02_t1":
                att = int(payload.get("tentativa_idx", 1))
                return {
                    "nota_media": scores_by_attempt[att],
                    "score_fisica": 4.9,
                    "score_identidade": 6.0,
                    "score_prompt": 5.5,
                    "falta_conteudo_ou_curto": False,
                    "o_que_ficou_bom": ["iluminacao"],
                    "o_que_falhou": ["anatomia instavel"],
                    "ajuste_recomendado": "reduzir movimento",
                }
            return None

        crew = InternalCrewOrchestrator(MockVLMAdapter(critic_hook=always_fail_c02))
        pipeline = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "staging_dlq",
            crew=crew,
            time_fn=self.clock,
        )

        summary = pipeline.run_job(jid)
        self.assertEqual(summary.final_status, JobStatus.CONCLUIDO_COM_DLQ)
        self.assertIn("c02_t1", summary.dlq_takes)

        rca = self.drive.read_model(DrivePaths.dlq_rca_log(jid, "c02_t1"), RCALog)
        self.assertEqual(rca.status_revisao, "REVISAO_HUMANA")
        self.assertEqual(rca.total_tentativas, 3)
        # Tentativa 2 teve a maior nota (6.4) e deve ter sido escolhida para manter a edicao integra
        self.assertEqual(rca.melhor_tentativa_idx, 2)
        self.assertAlmostEqual(rca.melhor_nota_media, 6.4)
        dlq_mp4 = self.drive.read_bytes(DrivePaths.dlq_best_take(jid, "c02_t1"))
        self.assertIn(b"attempt=2", dlq_mp4)

    def test_watchdog_12h_pause_and_idempotent_resume_without_redoing_approved_takes(self) -> None:
        manifest = self._seed_porto_job()
        jid = manifest.job_id

        # Avanca o relogio para estourar o Watchdog logo apos renderizar o ultimo take de c01
        class AdvancingVideoEngine(MockVideoEngineAdapter):
            def __init__(self, clock: FakeClock) -> None:
                super().__init__()
                self._clock = clock

            def render_video_take(self, **kwargs: Any) -> Any:
                res = super().render_video_take(**kwargs)
                ordem = kwargs["ordem"]
                if str(ordem.alvo_id).startswith("c01_"):
                    # Simula 11h20m acumulados ao concluir c01
                    self._clock.advance(11 * 3600 + 20 * 60)
                return res

        eng_session1 = AdvancingVideoEngine(self.clock)
        pipe_session1 = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "s1",
            owner_id="kaggle-session-1",
            video_adapter=eng_session1,
            time_fn=self.clock,
        )

        s1_summary = pipe_session1.run_job(jid)
        self.assertEqual(s1_summary.final_status, JobStatus.PAUSADO_LIMITE_12H)
        # Trava deve ter sido liberada limpo no encerramento do Watchdog
        self.assertIsNone(self.drive.get_current_lock())
        s1_rendered_ids = [str(c["alvo_id"]) for c in eng_session1.calls]
        self.assertEqual(s1_rendered_ids, ["c01_t1"])

        # Nova sessao 2 no Kaggle (novo relogio de sessao fresco): retoma via Lazy Pull sem refazer c01_t1!
        clock_s2 = FakeClock(initial=self.clock() + 120.0)
        drive_s2 = DriveBus(self.backend, time_fn=clock_s2)
        eng_session2 = MockVideoEngineAdapter()
        pipe_session2 = VideoFactoryPipeline(
            drive=drive_s2,
            staging_root=self.root / "s2",
            owner_id="kaggle-session-2",
            video_adapter=eng_session2,
            time_fn=clock_s2,
        )

        s2_summary = pipe_session2.run_job(jid)
        self.assertEqual(s2_summary.final_status, JobStatus.CONCLUIDO)
        s2_rendered_ids = [str(c["alvo_id"]) for c in eng_session2.calls]
        # c01_t1 (ja aprovado na Sessao 1) NAO foi regerado; Sessao 2 retomou exatamente de c01_t2 em diante!
        self.assertNotIn("c01_t1", s2_rendered_ids)
        self.assertIn("c01_t2", s2_rendered_ids)
        self.assertTrue(any(tid.startswith("c02_") for tid in s2_rendered_ids))
        # Na Sessao 2 so rodaram as ondas 4 (Video) e 5 (LipSync) na cuda:0 (Ondas 1 e 3 nao repetiram!)
        self.assertEqual(s2_summary.vram_cleanups_cuda0, 2)

    def test_so_briefing_gap_analyzer_and_authenticated_server_mode_with_keyframe_approval(self) -> None:
        raw_manifest = {
            "job_id": "20261215_so_briefing_server",
            "modo_execucao": "ASSISTIDO",
            "pausar_pos_keyframes": True,
            "briefing_bruto": "O detetive entra no galpao escuro. Ele avista a pista brilhando na mesa!",
            "elenco": {
                "detetive": {
                    "ficha_visual": "45yo detective in trench coat",
                }
            },
            "cenas": [],
        }

        pipeline = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "server_staging",
            owner_id="kaggle-server-01",
            time_fn=self.clock,
            mode="SERVER",
        )
        tunnel = MockTunnelAdapter("https://unit-test-factory.trycloudflare.com")
        api = WorkerAPIService(
            pipeline,
            api_token="TEST_ONLY_PLACEHOLDER_TOKEN_12345",
            tunnel=tunnel,
            run_jobs_in_background=False,
        )
        endpoint = api.publish_online(local_port=8000)
        self.assertEqual(endpoint.status, "ONLINE")
        saved_ep = self.drive.read_model(DrivePaths.KAGGLE_ENDPOINT, KaggleEndpointInfo)
        self.assertEqual(saved_ep.public_url, "https://unit-test-factory.trycloudflare.com")

        # 1. Sem token ou token errado -> 401 Unauthorized
        code_unauth, _ = api.handle_request("GET", "/v1/health", auth_header=None)
        self.assertEqual(code_unauth, 401)
        code_bad, _ = api.handle_request("GET", "/v1/health", auth_header="Bearer wrong-token")
        self.assertEqual(code_bad, 401)

        auth = "Bearer TEST_ONLY_PLACEHOLDER_TOKEN_12345"

        # 2. Healthcheck autenticado
        code_h, health_data = api.handle_request("GET", "/v1/health", auth_header=auth)
        self.assertEqual(code_h, 200)
        self.assertIn("cuda:0", health_data["gpus"])
        self.assertIn("cuda:1", health_data["gpus"])

        # 3. Upload de asset antes de disparar o job
        png_b64 = base64.b64encode(make_synthetic_pattern_png(seed=7)).decode("utf-8")
        code_up, up_data = api.handle_request(
            "POST",
            "/v1/jobs/20261215_so_briefing_server/assets",
            auth_header=auth,
            json_body={"filename": "refs/detetive_rosto.png", "content_b64": png_b64},
        )
        self.assertEqual(code_up, 201)
        self.assertTrue(self.drive.exists(up_data["saved_asset"]))

        # 4. POST /v1/jobs com pausar_pos_keyframes=True -> executa ate Onda 3 e pausa aguardando aprovacao
        code_job, job_resp = api.handle_request("POST", "/v1/jobs", auth_header=auth, json_body=raw_manifest)
        self.assertEqual(code_job, 202)
        self.assertEqual(job_resp["status"], JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES.value)

        plano = self.drive.read_model(DrivePaths.plano_lacunas("20261215_so_briefing_server"), PlanoLacunas)
        self.assertEqual(plano.nivel_completude, NivelCompletude.SO_BRIEFING)
        self.assertTrue(plano.gerar_roteiro_cenas)
        self.assertGreaterEqual(len(plano.cenas_geradas_internamente), 2)
        self.assertTrue(self.drive.exists(DrivePaths.contact_sheet("20261215_so_briefing_server")))

        # 5. GET /v1/jobs/{id}/status
        code_st, st_data = api.handle_request(
            "GET",
            "/v1/jobs/20261215_so_briefing_server/status",
            auth_header=auth,
        )
        self.assertEqual(code_st, 200)
        self.assertEqual(st_data["status"], JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES.value)

        # 6. POST /v1/jobs/{id}/approve -> libera checkpoint de 1 clique e conclui Ondas 4, 5 e 6!
        code_ap, ap_data = api.handle_request(
            "POST",
            "/v1/jobs/20261215_so_briefing_server/approve",
            auth_header=auth,
            json_body={},
        )
        self.assertEqual(code_ap, 200)
        self.assertEqual(ap_data["status"], JobStatus.CONCLUIDO.value)

        # 7. POST /v1/system/shutdown -> desliga tunel e marca OFFLINE no Drive
        code_sd, _ = api.handle_request("POST", "/v1/system/shutdown", auth_header=auth)
        self.assertEqual(code_sd, 200)
        self.assertFalse(tunnel.active)
        ep_after = self.drive.read_model(DrivePaths.KAGGLE_ENDPOINT, KaggleEndpointInfo)
        self.assertEqual(ep_after.status, "OFFLINE")

    def test_build_kaggle_datasets_prepares_private_bundles_offline(self) -> None:
        layout = prepare_kaggle_dataset_bundles(self.root / "bundles", kaggle_username_slug="mimo-studio")
        self.assertTrue(layout.weights_metadata_file.is_file())
        self.assertTrue(layout.wheels_metadata_file.is_file())
        self.assertTrue(layout.install_script_file.is_file())
        self.assertIn("isPrivate\": true", layout.weights_metadata_file.read_text(encoding="utf-8"))

    def test_qc_deterministic_rule_rejects_low_physics_even_when_average_is_high(self) -> None:
        manifest = JobManifest.model_validate(SAMPLE_PORTO_MANIFEST)

        def hook(alvo_id: str, payload: dict[str, Any], images: list[bytes]) -> dict[str, Any]:
            if alvo_id == "fisica_baixa":
                return {"nota_media": 8.2, "score_fisica": 5.9}
            return {"nota_media": 7.0, "score_fisica": 6.0}

        crew = InternalCrewOrchestrator(MockVLMAdapter(critic_hook=hook))
        ordem = crew.diretor_emitir_ordem(
            alvo_id="fisica_baixa",
            cena=manifest.cenas[0],
            manifest=manifest,
            studio_brain=StudioBrain(),
            compact_memory={},
            tentativa_idx=1,
            num_frames_alvo=24,
        )
        ev_reprovado = crew.critico_avaliar(
            alvo_id="fisica_baixa",
            sampled_frames=[b"f1", b"f2", b"f3", b"f4"],
            ordem_diretor=ordem,
            manifest=manifest,
            tentativa_idx=1,
            actual_frames_count=24,
        )
        self.assertFalse(ev_reprovado.aprovado)

        ev_aprovado = crew.critico_avaliar(
            alvo_id="limiar_exato",
            sampled_frames=[b"f1", b"f2", b"f3", b"f4"],
            ordem_diretor=ordem,
            manifest=manifest,
            tentativa_idx=1,
            actual_frames_count=24,
        )
        self.assertTrue(ev_aprovado.aprovado)

    def test_batch_mode_queue_processes_jobs_and_is_idempotent_on_rerun(self) -> None:
        m1 = self._seed_porto_job(job_id="batch_job_01")
        m2 = self._seed_porto_job(job_id="batch_job_02")

        video_eng = MockVideoEngineAdapter()
        pipe = VideoFactoryPipeline(
            drive=self.drive,
            staging_root=self.root / "batch_staging",
            video_adapter=video_eng,
            time_fn=self.clock,
            mode="BATCH",
        )
        first_run = pipe.run_batch_queue()
        self.assertEqual([s.job_id for s in first_run], [m1.job_id, m2.job_id])
        self.assertTrue(all(s.final_status == JobStatus.CONCLUIDO for s in first_run))
        calls_after_first = len(video_eng.calls)
        self.assertGreater(calls_after_first, 0)

        # Disparo duplicado da fila: zero nova renderizacao de video!
        second_run = pipe.run_batch_queue()
        self.assertEqual(len(video_eng.calls), calls_after_first)
        self.assertTrue(all(s.final_status == JobStatus.CONCLUIDO for s in second_run))


if __name__ == "__main__":
    unittest.main()
