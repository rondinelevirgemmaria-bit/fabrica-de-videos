"""Unit tests for `llm_router` (100% mocked, zero real network, zero secrets, zero GPU)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from llm_router import (
    CheckpointRecord,
    ComplianceError,
    CredentialConfig,
    DEFAULT_GEMMA_MODEL,
    DEFAULT_GROQ_LIMITS,
    FileCheckpointStore,
    GROQ_MODEL_CATALOG,
    HttpRequest,
    HttpResponse,
    InMemoryCheckpointStore,
    LLMRouter,
    LocalGenerationResult,
    ModelConfig,
    ModelLimits,
    ProviderHTTPError,
    QuotaExhaustedError,
    QuotaLedger,
    ResidentLocalModelAdapter,
    ResponseParseError,
    RouterConfig,
    SecretNotFoundError,
    SecretProvider,
    TTSPolicyConfig,
    UnsupportedModalityError,
    VISION_TOKENS_PER_IMAGE,
    VisionPolicyError,
    build_gemini_request,
    build_groq_request,
    estimate_tokens,
    extract_and_validate_json,
    parse_gemini_response,
    parse_groq_response,
    parse_retry_delay_headers,
    resolve_task_tier,
    validate_compliance,
    validate_tts_language,
)


class FakeClock:
    """Deterministic controllable clock for minute/day windows, latency, and cooldown tests."""

    def __init__(self, initial: float = 1_797_382_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_groq_json(
    content: str = "roteiro aprovado",
    *,
    prompt_tokens: int = 40,
    completion_tokens: int = 60,
    finish_reason: str = "stop",
) -> bytes:
    payload = {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return json.dumps(payload).encode("utf-8")


def make_gemini_json(
    content: str = "fallback gemma ok",
    *,
    prompt_tokens: int = 35,
    completion_tokens: int = 55,
    finish_reason: str = "STOP",
) -> bytes:
    payload = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": content}],
                },
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": prompt_tokens + completion_tokens,
        },
    }
    return json.dumps(payload).encode("utf-8")


class TestCompliance(unittest.TestCase):
    """Verify mandatory Groq AUP multi-org rules, TTS policy, and third-party protections."""

    def test_four_account_pooling_blocked_by_compliance_error(self) -> None:
        """Attempting to pool 4 Groq accounts/orgs for 400 RPD must raise ComplianceError."""
        creds = tuple(
            CredentialConfig(
                key_id=f"groq_acct_{i}",
                provider="groq",
                secret_name=f"GROQ_KEY_{i}",
                org_id=f"org_pool_{i}",
                enabled=True,
            )
            for i in range(1, 5)
        )
        cfg = RouterConfig(credentials=creds)
        with self.assertRaises(ComplianceError) as ctx:
            validate_compliance(cfg)
        self.assertIn("Multiple Groq organizations enabled", str(ctx.exception))
        with self.assertRaises(ComplianceError):
            LLMRouter(cfg)

    def test_multi_org_requires_exception_documented_on_all_enabled_orgs(self) -> None:
        partial_cfg = RouterConfig(
            credentials=(
                CredentialConfig(
                    key_id="g1",
                    provider="groq",
                    secret_name="GROQ_KEY_1",
                    org_id="org_alpha",
                    enabled=True,
                    exception_documented=True,
                ),
                CredentialConfig(
                    key_id="g2",
                    provider="groq",
                    secret_name="GROQ_KEY_2",
                    org_id="org_beta",
                    enabled=True,
                    exception_documented=False,
                ),
            )
        )
        with self.assertRaises(ComplianceError):
            validate_compliance(partial_cfg)

        documented_cfg = RouterConfig(
            credentials=(
                CredentialConfig(
                    key_id="g1",
                    provider="groq",
                    secret_name="GROQ_KEY_1",
                    org_id="org_alpha",
                    enabled=True,
                    exception_documented=True,
                ),
                CredentialConfig(
                    key_id="g2",
                    provider="groq",
                    secret_name="GROQ_KEY_2",
                    org_id="org_beta",
                    enabled=True,
                    exception_documented=True,
                ),
            )
        )
        validate_compliance(documented_cfg)

    def test_third_party_disabled_by_default_and_requires_auth_and_terms(self) -> None:
        default_third_party = CredentialConfig(
            key_id="friend_key",
            provider="groq",
            secret_name="FRIEND_GROQ_KEY",
            org_id="org_friend",
            third_party=True,
        )
        self.assertFalse(default_third_party.is_enabled())

        safe_cfg = RouterConfig(
            credentials=(
                CredentialConfig(
                    key_id="own_key",
                    provider="groq",
                    secret_name="GROQ_API_KEY",
                    org_id="org_own",
                    enabled=True,
                ),
                default_third_party,
            )
        )
        validate_compliance(safe_cfg)

        missing_ack = RouterConfig(
            credentials=(
                CredentialConfig(
                    key_id="friend_key",
                    provider="gemini",
                    secret_name="FRIEND_GEMINI_KEY",
                    org_id="gcp_friend",
                    third_party=True,
                    enabled=True,
                    owner_authorized=True,
                    terms_ack=False,
                ),
            )
        )
        with self.assertRaises(ComplianceError):
            validate_compliance(missing_ack)

    def test_example_config_file_is_valid_and_raw_keys_rejected(self) -> None:
        example_path = (
            Path(__file__).resolve().parent.parent / "router_config.example.json"
        )
        cfg = RouterConfig.from_json_file(example_path)
        validate_compliance(cfg)
        self.assertEqual(cfg.gemma_default_model, DEFAULT_GEMMA_MODEL)
        self.assertEqual(cfg.gemma_daily_limit, 15_000)
        for gm in cfg.groq_models:
            self.assertEqual(gm.limits, DEFAULT_GROQ_LIMITS)
        self.assertEqual(cfg.vision_policy.tokens_per_image, 2048)
        self.assertEqual(cfg.vision_policy.provider_max_images, 3)
        self.assertEqual(cfg.vision_policy.policy_max_images, 1)
        self.assertFalse(cfg.tts_policy.pt_enabled)
        self.assertEqual(len(cfg.groq_audio_models), 2)

        with self.assertRaises(ComplianceError):
            CredentialConfig.from_dict(
                {
                    "key_id": "bad",
                    "provider": "groq",
                    "secret_name": "GROQ_API_KEY",
                    "api_key": "raw_value_not_allowed",
                }
            )


class TestLocalFallbackAndCheckpoints(unittest.TestCase):
    """Verify resident LocalModelAdapter cascade (Groq -> Gemma 4 -> Local) and atomic checkpoints."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tmp_dir.name) / "ledger.json"
        self.ckpt_path = Path(self.tmp_dir.name) / "checkpoints.json"
        self.clock = FakeClock()
        self.secrets = SecretProvider(
            environ={
                "GROQ_API_KEY": "mock_groq_secret_local_fb",
                "GEMINI_API_KEY": "mock_gemini_secret_local_fb",
            },
            sources=("env",),
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_local_resident_fallback_after_groq_and_gemma_fail_without_unloading(
        self,
    ) -> None:
        """Groq fails (429/exhausted) + Gemma fails (503) -> resident local assumes & stays loaded."""
        remote_calls: list[str] = []

        def failing_remote_transport(req: HttpRequest) -> HttpResponse:
            self.clock.advance(0.025)
            if "api.groq.com" in req.url:
                payload = json.loads(req.body.decode("utf-8"))
                remote_calls.append(f"groq:{payload['model']}")
                return HttpResponse(
                    429,
                    {"Retry-After": "60"},
                    b'{"error":{"message":"Groq org rate limit"}}',
                )
            remote_calls.append("gemini:gemma-4-31b-it")
            return HttpResponse(
                503,
                {},
                b'{"error":{"message":"Gemini service unavailable"}}',
            )

        preload_events = 0

        def on_preload() -> None:
            nonlocal preload_events
            preload_events += 1

        local_adapter = ResidentLocalModelAdapter(
            generator_fn=lambda *, model, messages, json_mode, **kw: LocalGenerationResult(
                text='{"roteiro": "assumido_pelo_modelo_local", "ok": true}',
                prompt_tokens=80,
                completion_tokens=40,
                total_tokens=120,
            ),
            preload_hook=on_preload,
        )

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            checkpoint_path=self.ckpt_path,
            credentials=(
                CredentialConfig("gk1", "groq", "GROQ_API_KEY", org_id="org_mimo"),
                CredentialConfig("gem1", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
            ),
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
            local_models=(
                ModelConfig("local/qwen-resident-14b", "local", ModelLimits()),
            ),
            local_default_model="local/qwen-resident-14b",
        )

        observed_checkpoints: list[CheckpointRecord] = []
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=failing_remote_transport,
            clock=self.clock,
            local_adapter=local_adapter,
            on_checkpoint=observed_checkpoints.append,
        )

        # Resident model was preloaded once at router initialization and passes healthcheck.
        self.assertTrue(local_adapter.is_loaded)
        self.assertTrue(local_adapter.healthcheck())
        self.assertEqual(preload_events, 1)

        resp1 = router.complete(
            prompt="Gere cena de abertura",
            task="roteiro",
            json_mode=True,
            job_id="job_ep01",
            step="cena_01",
            checkpoint_state={"ato": 1, "personagem": "Narrador"},
        )
        self.assertEqual(resp1.provider, "local")
        self.assertEqual(resp1.model, "local/qwen-resident-14b")
        self.assertTrue(resp1.fallback_used)
        self.assertFalse(resp1.resumed_from_checkpoint)
        self.assertEqual(json.loads(resp1.text)["roteiro"], "assumido_pelo_modelo_local")
        self.assertEqual(
            remote_calls, ["groq:openai/gpt-oss-120b", "gemini:gemma-4-31b-it"]
        )

        # Verify model remained resident (never unloaded or reloaded between calls).
        self.assertTrue(local_adapter.is_loaded)
        self.assertEqual(local_adapter.preload_count, 1)
        self.assertEqual(local_adapter.generate_count, 1)

        # Second distinct step reuses the already-resident local model (preload_count still 1).
        resp2 = router.complete(
            prompt="Gere cena 2",
            task="roteiro",
            json_mode=True,
            job_id="job_ep01",
            step="cena_02",
        )
        self.assertEqual(resp2.provider, "local")
        self.assertTrue(local_adapter.is_loaded)
        self.assertEqual(local_adapter.preload_count, 1)
        self.assertEqual(local_adapter.generate_count, 2)

        # Verify checkpoint transitions captured Groq -> Gemini -> Local without losing state_payload.
        cena01_records = [r for r in observed_checkpoints if r.step == "cena_01"]
        self.assertGreaterEqual(len(cena01_records), 4)
        self.assertEqual(cena01_records[0].status, "in_progress")
        self.assertEqual(cena01_records[0].active_provider, "groq")
        self.assertEqual(cena01_records[-1].status, "completed")
        self.assertEqual(cena01_records[-1].active_provider, "local")
        self.assertEqual(
            cena01_records[-1].state_payload,
            {"ato": 1, "personagem": "Narrador"},
        )

    def test_checkpoint_idempotent_resume_skips_completed_step_and_prevents_double_quota_commit(
        self,
    ) -> None:
        """Resuming a completed (job_id, step) executes 0 provider calls and 0 extra quota commits."""
        groq_http_calls = 0

        def ok_groq_transport(req: HttpRequest) -> HttpResponse:
            nonlocal groq_http_calls
            groq_http_calls += 1
            return HttpResponse(
                200,
                {},
                make_groq_json('{"audit": "aprovado"}', prompt_tokens=30, completion_tokens=20),
            )

        local_calls = 0
        local_adapter = ResidentLocalModelAdapter(
            generator_fn=lambda **kw: (
                local_calls := local_calls + 1,  # type: ignore[misc]
                '{"audit": "local"}',
            )[1]
        )

        ckpt_store = FileCheckpointStore(self.ckpt_path)
        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("gk1", "groq", "GROQ_API_KEY", org_id="org_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
            ),
        )
        router_a = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=ok_groq_transport,
            clock=self.clock,
            local_adapter=local_adapter,
            checkpoint_store=ckpt_store,
        )

        first = router_a.complete(
            prompt="Audite retencao do episodio",
            task="auditoria",
            json_mode=True,
            job_id="job_900",
            step="auditoria_final",
            idempotency_key="idem_job_900_auditoria_v1",
            checkpoint_state={"versao_roteiro": 3},
        )
        self.assertEqual(first.provider, "groq")
        self.assertFalse(first.resumed_from_checkpoint)
        self.assertEqual(groq_http_calls, 1)

        snap_after_first = router_a.ledger.get_bucket_snapshot(
            provider="groq", org_id="org_mimo", model="openai/gpt-oss-120b"
        )
        self.assertEqual(snap_after_first["day_requests"], 1)
        self.assertEqual(snap_after_first["day_tokens"], 50)

        # Simulate worker restart: brand-new router_b sharing disk ledger & disk FileCheckpointStore.
        router_b = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=ok_groq_transport,
            clock=self.clock,
            local_adapter=local_adapter,
            checkpoint_store=FileCheckpointStore(self.ckpt_path),
        )
        resumed = router_b.complete(
            prompt="Audite retencao do episodio",
            task="auditoria",
            json_mode=True,
            job_id="job_900",
            step="auditoria_final",
            idempotency_key="idem_job_900_auditoria_v1",
        )
        self.assertTrue(resumed.resumed_from_checkpoint)
        self.assertEqual(resumed.text, '{"audit": "aprovado"}')
        self.assertEqual(resumed.provider, "groq")
        self.assertEqual(groq_http_calls, 1)  # Zero new HTTP calls!
        self.assertEqual(local_adapter.generate_count, 0)  # Zero local calls!

        # Verify ledger quota was NOT committed a second time, even if commit() is re-invoked directly!
        res_dup = router_b.ledger.try_reserve(
            provider="groq",
            org_id="org_mimo",
            model="openai/gpt-oss-120b",
            limits=DEFAULT_GROQ_LIMITS,
            estimated_tokens=50,
        )
        assert res_dup.reservation is not None
        newly_committed = router_b.ledger.commit(
            res_dup.reservation,
            actual_tokens=50,
            idempotency_key="idem_job_900_auditoria_v1",
        )
        self.assertFalse(newly_committed)

        snap_after_resume = router_b.ledger.get_bucket_snapshot(
            provider="groq", org_id="org_mimo", model="openai/gpt-oss-120b"
        )
        self.assertEqual(snap_after_resume["day_requests"], 1)
        self.assertEqual(snap_after_resume["day_tokens"], 50)
        self.assertEqual(list(Path(self.tmp_dir.name).glob("*.tmp")), [])


class TestGroqCatalogAndTaskMapping(unittest.TestCase):
    """Verify Pedro's Groq catalog mapping, 1-contact-sheet vision policy, ASR ASH/ASD, and TTS pt block."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tmp_dir.name) / "ledger.json"
        self.clock = FakeClock()
        self.secrets = SecretProvider(
            environ={
                "GROQ_API_KEY": "groq_catalog_secret",
                "GEMINI_API_KEY": "gemini_catalog_secret",
            },
            sources=("env",),
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_role_to_model_mapping_strong_light_vision_asr_and_tts(self) -> None:
        models_called: list[tuple[str, dict]] = []

        def mock_transport(req: HttpRequest) -> HttpResponse:
            payload = json.loads(req.body.decode("utf-8"))
            models_called.append((payload["model"], payload))
            if payload["model"] == "qwen/qwen3.8-27b":
                # Preview vision returns markdown-fenced best-effort JSON to validate locally!
                return HttpResponse(
                    200,
                    {},
                    make_groq_json(
                        'Analise concluida:\n```json\n{"contact_sheet_ok": true, "frames": 9}\n```'
                    ),
                )
            return HttpResponse(200, {}, make_groq_json('{"ok": true}'))

        cfg = RouterConfig.from_json_file(
            Path(__file__).resolve().parent.parent / "router_config.example.json"
        )
        cfg = RouterConfig(
            **{
                **cfg.__dict__,
                "ledger_path": self.ledger_path,
                "checkpoint_path": None,
                "credentials": (
                    CredentialConfig("gk1", "groq", "GROQ_API_KEY", org_id="org_mimo"),
                    CredentialConfig("gem1", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
                ),
            }
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        # 1) Strong roles: produtor, roteiro, auditoria -> openai/gpt-oss-120b
        for role in ("produtor", "roteiro", "auditoria"):
            self.assertEqual(resolve_task_tier(role), "strong")
            resp = router.complete(prompt=f"Tarefa {role}", task=role, json_mode=True)
            self.assertEqual(resp.model, "openai/gpt-oss-120b")

        # 2) Light roles: diretor, continuidade, json_strict, memoria -> openai/gpt-oss-20b (strict JSON)
        for role in ("diretor", "continuidade", "json_strict", "memoria"):
            self.assertEqual(resolve_task_tier(role), "light")
            resp = router.complete(prompt=f"Tarefa {role}", task=role, json_mode=True)
            self.assertEqual(resp.model, "openai/gpt-oss-20b")
            self.assertEqual(
                models_called[-1][1].get("response_format"),
                {"type": "json_object"},
            )

        # 3) Critical Vision: qwen/qwen3.8-27b (1 contact sheet, preview, best-effort JSON validated locally)
        one_contact_sheet_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Valide contact sheet 3x3 em JSON."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64,AAAA"},
                    },
                ],
            }
        ]
        est_vis = estimate_tokens(one_contact_sheet_msg, max_output_tokens=200)
        self.assertGreaterEqual(est_vis, VISION_TOKENS_PER_IMAGE + 200)

        vis_resp = router.complete(
            messages=one_contact_sheet_msg,
            task="vision_critical",
            max_tokens=200,
            json_mode=True,
        )
        self.assertEqual(vis_resp.model, "qwen/qwen3.8-27b")
        # Best-effort JSON does NOT force response_format on wire for preview vision,
        # and extracts + validates clean JSON locally!
        self.assertNotIn("response_format", models_called[-1][1])
        self.assertEqual(
            json.loads(vis_resp.text),
            {"contact_sheet_ok": True, "frames": 9},
        )

        # Violating 1-contact-sheet policy (2 images, even though <= 3 provider limit) raises VisionPolicyError!
        two_images_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Duas imagens"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BB"}},
                ],
            }
        ]
        with self.assertRaises(VisionPolicyError):
            router.complete(messages=two_images_msg, task="vision")

        # 4) Whisper ASR catalog & ASH/ASD limits registered; upload rejected as out of chat scope
        asr_default = router.get_audio_model_config("asr")
        self.assertEqual(asr_default.name, "whisper-large-v3-turbo")
        self.assertEqual(asr_default.limits.ash, 7200)
        self.assertEqual(asr_default.limits.asd, 28800)

        asr_qc = router.get_audio_model_config("asr_qc")
        self.assertEqual(asr_qc.name, "whisper-large-v3")
        self.assertEqual(asr_qc.limits.ash, 7200)
        self.assertEqual(asr_qc.limits.asd, 28800)

        with self.assertRaises(UnsupportedModalityError):
            router.complete(prompt="audio.wav", task="asr")

        # 5) Orpheus English/Arabic TTS excluded for Portuguese (pt / pt-BR)
        self.assertFalse(GROQ_MODEL_CATALOG["canopylabs/orpheus-v1-english"].enabled_for_pt)
        self.assertFalse(GROQ_MODEL_CATALOG["canopylabs/orpheus-arabic-saudi"].enabled_for_pt)
        with self.assertRaises(UnsupportedModalityError):
            router.validate_tts_request("canopylabs/orpheus-v1-english", "pt-BR")
        with self.assertRaises(UnsupportedModalityError):
            validate_tts_language("canopylabs/orpheus-arabic-saudi", "pt")
        with self.assertRaises(ComplianceError):
            TTSPolicyConfig.from_dict({"pt_enabled": True})

    def test_vision_best_effort_invalid_json_falls_back_to_gemma(self) -> None:
        """If preview vision returns unparseable JSON when json_mode=True, local validator triggers fallback."""

        def mock_transport(req: HttpRequest) -> HttpResponse:
            if "api.groq.com" in req.url:
                return HttpResponse(
                    200,
                    {},
                    make_groq_json("Texto sem nenhum JSON valido de visao"),
                )
            return HttpResponse(
                200,
                {},
                make_gemini_json('{"fallback_vision_json": true}'),
            )

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("gk1", "groq", "GROQ_API_KEY", org_id="org_mimo"),
                CredentialConfig("gem1", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
            ),
            groq_models=(
                ModelConfig("qwen/qwen3.8-27b", "groq", DEFAULT_GROQ_LIMITS),
            ),
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )
        resp = router.complete(
            prompt="Retorne JSON da folha de contato",
            task="vision",
            json_mode=True,
        )
        self.assertEqual(resp.provider, "gemini")
        self.assertTrue(resp.fallback_used)
        self.assertEqual(json.loads(resp.text), {"fallback_vision_json": True})


class TestQuotaExhaustionAndRouting(unittest.TestCase):
    """Verify task selection (strong/light) and exhaustion cascade Groq -> Gemma 4."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tmp_dir.name) / "ledger.json"
        self.clock = FakeClock()
        self.secrets = SecretProvider(
            environ={
                "GROQ_API_KEY": "mock_groq_secret_value_01",
                "GEMINI_API_KEY": "mock_gemini_secret_value_01",
            },
            sources=("env",),
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_task_tier_selection_and_groq_to_gemma_exhaustion(self) -> None:
        tight_limits = ModelLimits(rpd=1, rpm=10, tpm=8000, tpd=200000)

        def mock_transport(req: HttpRequest) -> HttpResponse:
            payload = json.loads(req.body.decode("utf-8"))
            if "api.groq.com" in req.url:
                model_used = payload["model"]
                return HttpResponse(200, {}, make_groq_json(f"from {model_used}"))
            self.assertEqual(
                req.headers.get("x-goog-api-key"), "mock_gemini_secret_value_01"
            )
            self.assertNotIn("mock_gemini_secret_value_01", req.url)
            return HttpResponse(200, {}, make_gemini_json("from gemma-4-31b-it"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("groq_main", "groq", "GROQ_API_KEY", org_id="org_mimo"),
                CredentialConfig("gemini_fb", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", tight_limits),
                ModelConfig("qwen/qwen3.8-27b", "groq", tight_limits),
                ModelConfig("openai/gpt-oss-20b", "groq", tight_limits),
            ),
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        r1 = router.complete(prompt="Classifique tag curta", task="light", max_tokens=64)
        self.assertEqual(r1.provider, "groq")
        self.assertEqual(r1.model, "openai/gpt-oss-20b")
        self.assertFalse(r1.fallback_used)

        r2 = router.complete(prompt="Analise lacunas do roteiro", task="strong", max_tokens=128)
        self.assertEqual(r2.provider, "groq")
        self.assertEqual(r2.model, "openai/gpt-oss-120b")
        self.assertFalse(r2.fallback_used)

        r3 = router.complete(prompt="Refine estrutura narrativa", task="strong", max_tokens=128)
        self.assertEqual(r3.provider, "groq")
        self.assertEqual(r3.model, "qwen/qwen3.8-27b")
        self.assertFalse(r3.fallback_used)

        r4 = router.complete(prompt="Gere gancho final", task="strong", max_tokens=128)
        self.assertEqual(r4.provider, "gemini")
        self.assertEqual(r4.model, "gemma-4-31b-it")
        self.assertTrue(r4.fallback_used)
        self.assertEqual(r4.text, "from gemma-4-31b-it")

        self.clock.advance(86_401.0)
        r5 = router.complete(prompt="Novo dia de producao", task="strong", max_tokens=128)
        self.assertEqual(r5.provider, "groq")
        self.assertEqual(r5.model, "openai/gpt-oss-120b")
        self.assertFalse(r5.fallback_used)

    def test_tpm_minute_window_triggers_fallback_and_recovers_next_minute(self) -> None:
        def mock_transport(req: HttpRequest) -> HttpResponse:
            if "api.groq.com" in req.url:
                return HttpResponse(
                    200,
                    {},
                    make_groq_json("groq ok", prompt_tokens=3500, completion_tokens=3800),
                )
            return HttpResponse(200, {}, make_gemini_json("gemma ok"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("g1", "groq", "GROQ_API_KEY", org_id="org_mimo"),
                CredentialConfig("gem1", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
            ),
            groq_models=(
                ModelConfig(
                    "openai/gpt-oss-120b",
                    "groq",
                    ModelLimits(rpd=100, rpm=10, tpm=8000, tpd=200000),
                ),
            ),
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        first = router.complete(prompt="roteiro longo", max_tokens=1000)
        self.assertEqual(first.provider, "groq")
        self.assertEqual(first.total_tokens, 7300)

        second = router.complete(prompt="segundo roteiro no mesmo minuto", max_tokens=1000)
        self.assertEqual(second.provider, "gemini")
        self.assertTrue(second.fallback_used)

        self.clock.advance(61.0)
        third = router.complete(prompt="terceiro roteiro novo minuto", max_tokens=1000)
        self.assertEqual(third.provider, "groq")
        self.assertFalse(third.fallback_used)


class TestSameOrgWeightedRoundRobinAndCooldowns(unittest.TestCase):
    """Verify same-org round-robin rotation, per-(key, model) 429 cooldown, circuit breaker, and shared ledger."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tmp_dir.name) / "ledger.json"
        self.clock = FakeClock()
        self.secrets = SecretProvider(
            environ={
                "GROQ_KEY_A": "MOCK_KEY",
                "GROQ_KEY_B": "MOCK_KEY",
                "GEMINI_API_KEY": "MOCK_KEY",
            },
            sources=("env",),
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_round_robin_alternates_same_org_keys_while_sharing_single_org_ledger(
        self,
    ) -> None:
        """Healthy keys in the same org alternate k1 -> k2 -> k1 -> k2 and still share 1 org quota bucket."""
        def mock_transport(req: HttpRequest) -> HttpResponse:
            self.clock.advance(0.015)
            if "api.groq.com" in req.url:
                return HttpResponse(200, {}, make_groq_json("groq ok"))
            return HttpResponse(200, {}, make_gemini_json("gemma after shared rpd"))

        # Shared org limit RPD=3 across 2 keys in org_same_company -> MUST NOT allow 6 requests!
        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig(
                    key_id="groq_k1",
                    provider="groq",
                    secret_name="GROQ_KEY_A",
                    org_id="org_same_company",
                    enabled=True,
                ),
                CredentialConfig(
                    key_id="groq_k2",
                    provider="groq",
                    secret_name="GROQ_KEY_B",
                    org_id="org_same_company",
                    enabled=True,
                ),
                CredentialConfig(
                    key_id="gemini_k1",
                    provider="gemini",
                    secret_name="GEMINI_API_KEY",
                    org_id="gcp_main",
                    enabled=True,
                ),
            ),
            groq_models=(
                ModelConfig(
                    "openai/gpt-oss-120b",
                    "groq",
                    ModelLimits(rpd=3, rpm=10, tpm=8000, tpd=200000),
                ),
            ),
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        r1 = router.complete(prompt="chamada 1", max_tokens=64)
        r2 = router.complete(prompt="chamada 2", max_tokens=64)
        r3 = router.complete(prompt="chamada 3", max_tokens=64)
        self.assertEqual([r1.key_id, r2.key_id, r3.key_id], ["groq_k1", "groq_k2", "groq_k1"])

        # Call 4 hits shared RPD=3/3 on org_same_company -> falls back to Gemma 4!
        r4 = router.complete(prompt="chamada 4", max_tokens=64)
        self.assertEqual(r4.provider, "gemini")
        self.assertTrue(r4.fallback_used)

        snap = router.ledger.get_bucket_snapshot(
            provider="groq",
            org_id="org_same_company",
            model="openai/gpt-oss-120b",
        )
        self.assertEqual(snap["day_requests"], 3)

    def test_weighted_round_robin_prefers_healthier_key_when_quota_is_low(self) -> None:
        """Degraded key health + low remaining quota shifts round-robin weight toward healthier key."""
        fail_first_k1 = True

        def mock_transport(req: HttpRequest) -> HttpResponse:
            auth = req.headers.get("Authorization", "")
            nonlocal fail_first_k1
            if fail_first_k1 and "MOCK_KEY" in auth:
                fail_first_k1 = False
                return HttpResponse(500, {}, b"transient error on k1")
            return HttpResponse(200, {}, make_groq_json("ok"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            circuit_breaker_failure_threshold=5,
            credentials=(
                CredentialConfig("groq_k1", "groq", "GROQ_KEY_A", org_id="org_mimo", weight=1.0),
                CredentialConfig("groq_k2", "groq", "GROQ_KEY_B", org_id="org_mimo", weight=1.0),
            ),
            groq_models=(
                ModelConfig(
                    "openai/gpt-oss-120b",
                    "groq",
                    ModelLimits(rpd=10, rpm=10, tpm=8000, tpd=200000),
                ),
                ModelConfig(
                    "openai/gpt-oss-20b",
                    "groq",
                    ModelLimits(rpd=10, rpm=10, tpm=8000, tpd=200000),
                ),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        # Trigger 1 transient 500 on groq_k1 for 120b (falls back to 20b), degrading groq_k1 health on 120b.
        first = router.complete(prompt="degrada k1", task="strong", max_tokens=64)
        self.assertEqual(first.model, "openai/gpt-oss-20b")
        self.assertLess(
            router.get_key_health("groq_k1", "openai/gpt-oss-120b")["health_score"],
            router.get_key_health("groq_k2", "openai/gpt-oss-120b")["health_score"],
        )

        # Across next 5 calls on 120b, healthier groq_k2 receives strictly more traffic than degraded groq_k1.
        chosen = [
            router.complete(prompt=f"req {i}", task="strong", max_tokens=64).key_id
            for i in range(5)
        ]
        self.assertGreater(chosen.count("groq_k2"), chosen.count("groq_k1"))

    def test_auth_revocation_quarantines_key_and_fails_over_within_same_org(self) -> None:
        def mock_transport(req: HttpRequest) -> HttpResponse:
            if "api.groq.com" in req.url:
                auth = req.headers.get("Authorization", "")
                if "MOCK_KEY" in auth:
                    return HttpResponse(
                        401,
                        {},
                        b'{"error":{"message":"Revoked key MOCK_KEY"}}',
                    )
                return HttpResponse(200, {}, make_groq_json("failover ok"))
            return HttpResponse(200, {}, make_gemini_json("gemma"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("groq_k1", "groq", "GROQ_KEY_A", org_id="org_mimo"),
                CredentialConfig("groq_k2", "groq", "GROQ_KEY_B", org_id="org_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        res = router.complete(prompt="chamada com chave revogada", max_tokens=64)
        self.assertEqual(res.provider, "groq")
        self.assertEqual(res.key_id, "groq_k2")
        auth_attempts = [a for a in res.attempts if a.outcome == "auth_failover"]
        self.assertEqual(len(auth_attempts), 1)
        self.assertNotIn("MOCK_KEY", auth_attempts[0].detail)

    def test_429_per_key_model_cooldown_skips_cooled_key_and_recovers(self) -> None:
        """Key in 429 cooldown for (gk1, 120b) is skipped so gk2 serves 120b, while gk1 still works on 20b."""
        calls_log: list[tuple[str, str]] = []
        fail_gk1_on_120b = True

        def mock_transport(req: HttpRequest) -> HttpResponse:
            if "api.groq.com" in req.url:
                payload = json.loads(req.body.decode("utf-8"))
                auth = req.headers.get("Authorization", "")
                used_alias = (
                    "gk1" if "MOCK_KEY" in auth else "gk2"
                )
                model = payload["model"]
                calls_log.append((used_alias, model))
                if fail_gk1_on_120b and used_alias == "gk1" and model == "openai/gpt-oss-120b":
                    return HttpResponse(
                        429,
                        {
                            "Retry-After": "30",
                            "x-ratelimit-reset-tokens": "45s",
                        },
                        b'{"error":{"message":"Rate limit reached"}}',
                    )
                return HttpResponse(200, {}, make_groq_json(f"{used_alias}:{model}"))
            return HttpResponse(200, {}, make_gemini_json("gemma during cooldown"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("gk1", "groq", "GROQ_KEY_A", org_id="org_mimo"),
                CredentialConfig("gk2", "groq", "GROQ_KEY_B", org_id="org_mimo"),
                CredentialConfig("gem", "gemini", "GEMINI_API_KEY", org_id="gcp_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
                ModelConfig("openai/gpt-oss-20b", "groq", DEFAULT_GROQ_LIMITS),
            ),
            task_routes={
                "strong": ("openai/gpt-oss-120b",),
                "light": ("openai/gpt-oss-20b",),
            },
            gemini_models=(
                ModelConfig("gemma-4-31b-it", "gemini", ModelLimits(rpd=15000)),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
        )

        # Call 1 on 120b picks gk1 -> gets 429 -> sets 45s cooldown on (gk1, 120b),
        # does NOT retry gk2 on 120b in the same burst, and falls back to next model (20b).
        r1 = router.complete(prompt="teste 429", task="strong", max_tokens=128)
        self.assertEqual(r1.model, "openai/gpt-oss-20b")
        self.assertNotIn(("gk2", "openai/gpt-oss-120b"), calls_log)

        rem_120b, _ = router.ledger.get_key_cooldown_remaining(
            provider="groq",
            org_id="org_mimo",
            key_id="gk1",
            model="openai/gpt-oss-120b",
        )
        self.assertAlmostEqual(rem_120b, 45.0)

        # Call 2 at t+10s on 120b: gk1 is in cooldown -> skipped ('key_model_cooldown') -> gk2 serves 120b!
        self.clock.advance(10.0)
        r2 = router.complete(prompt="durante cooldown gk1", task="strong", max_tokens=128)
        self.assertEqual(r2.provider, "groq")
        self.assertEqual(r2.key_id, "gk2")
        self.assertTrue(
            any(
                a.key_id == "gk1" and a.outcome == "key_model_cooldown"
                for a in r2.attempts
            )
        )

        # Meanwhile at t+10s, gk1 is NOT in cooldown for openai/gpt-oss-20b (cooldown is per key+model)!
        router.set_key_cooldown(
            key_id="gk2",
            model="openai/gpt-oss-20b",
            duration_seconds=30.0,
        )
        r_light = router.complete(prompt="modelo 20b com gk1", task="light", max_tokens=64)
        self.assertEqual(r_light.provider, "groq")
        self.assertEqual(r_light.model, "openai/gpt-oss-20b")
        self.assertEqual(r_light.key_id, "gk1")

        # After 45s cooldown expires, gk1 is eligible on 120b again!
        fail_gk1_on_120b = False
        self.clock.advance(40.0)
        rem_expired, _ = router.ledger.get_key_cooldown_remaining(
            provider="groq",
            org_id="org_mimo",
            key_id="gk1",
            model="openai/gpt-oss-120b",
        )
        self.assertEqual(rem_expired, 0.0)

    def test_circuit_breaker_opens_skips_unhealthy_key_and_recovers_half_open(self) -> None:
        fail_gk1 = True
        gk1_http_hits = 0

        def mock_transport(req: HttpRequest) -> HttpResponse:
            nonlocal gk1_http_hits
            auth = req.headers.get("Authorization", "")
            if "MOCK_KEY" in auth:
                gk1_http_hits += 1
                if fail_gk1:
                    return HttpResponse(502, {}, b"Bad Gateway upstream")
            return HttpResponse(200, {}, make_groq_json("ok"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            circuit_breaker_failure_threshold=2,
            circuit_breaker_reset_seconds=30.0,
            credentials=(
                CredentialConfig("gk1", "groq", "GROQ_KEY_A", org_id="org_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
            ),
            gemini_models=(),
        )
        local_adapter = ResidentLocalModelAdapter(generator_fn=lambda **kw: "local rescue")
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=mock_transport,
            clock=self.clock,
            local_adapter=local_adapter,
        )

        # 2 consecutive 502 failures open the circuit breaker on (gk1, 120b).
        router.complete(prompt="falha 1")
        router.complete(prompt="falha 2")
        self.assertEqual(gk1_http_hits, 2)
        self.assertEqual(
            router.get_key_health("gk1", "openai/gpt-oss-120b")["circuit_state"],
            "open",
        )

        # Call 3 while circuit is OPEN skips gk1 without making any HTTP request!
        r3 = router.complete(prompt="circuito aberto")
        self.assertEqual(r3.provider, "local")
        self.assertEqual(gk1_http_hits, 2)
        self.assertTrue(any(a.outcome == "circuit_open" for a in r3.attempts))

        # Advance past reset_seconds (31s) -> circuit enters HALF_OPEN and closes on 200 success!
        fail_gk1 = False
        self.clock.advance(31.0)
        r4 = router.complete(prompt="sonda half-open")
        self.assertEqual(r4.provider, "groq")
        self.assertEqual(gk1_http_hits, 3)
        self.assertEqual(
            router.get_key_health("gk1", "openai/gpt-oss-120b")["circuit_state"],
            "closed",
        )

    def test_structured_logs_contain_telemetry_fields_and_zero_secrets(self) -> None:
        raw_groq_a = "MOCK_KEY"
        raw_groq_b = "MOCK_KEY"
        raw_gem = "MOCK_KEY"

        def leaky_then_ok_transport(req: HttpRequest) -> HttpResponse:
            self.clock.advance(0.042)
            auth = req.headers.get("Authorization", "")
            if raw_groq_a in auth:
                return HttpResponse(
                    500,
                    {},
                    f"Error echoing secret {raw_groq_a} and {raw_gem}".encode("utf-8"),
                )
            return HttpResponse(200, {}, make_groq_json("sucesso limpo"))

        cfg = RouterConfig(
            ledger_path=self.ledger_path,
            credentials=(
                CredentialConfig("alias_k1", "groq", "GROQ_KEY_A", org_id="org_mimo"),
                CredentialConfig("alias_k2", "groq", "GROQ_KEY_B", org_id="org_mimo"),
            ),
            groq_models=(
                ModelConfig("openai/gpt-oss-120b", "groq", DEFAULT_GROQ_LIMITS),
                ModelConfig("openai/gpt-oss-20b", "groq", DEFAULT_GROQ_LIMITS),
            ),
        )
        router = LLMRouter(
            cfg,
            secret_provider=self.secrets,
            transport=leaky_then_ok_transport,
            clock=self.clock,
        )

        with self.assertLogs("fabrica.llm_router", level="INFO") as captured:
            resp = router.complete(
                prompt="Teste logs estruturados",
                task="produtor",
                job_id="job_log_1",
                step="etapa_1",
            )

        self.assertEqual(resp.provider, "groq")
        self.assertGreaterEqual(len(captured.records), 2)

        parsed_events: list[dict] = []
        for rec in captured.records:
            msg = rec.getMessage()
            self.assertNotIn(raw_groq_a, msg)
            self.assertNotIn(raw_groq_b, msg)
            self.assertNotIn(raw_gem, msg)
            event_obj = json.loads(msg)
            for required_key in (
                "key_alias",
                "model",
                "status",
                "latency_ms",
                "quota_remaining",
            ):
                self.assertIn(required_key, event_obj)
            parsed_events.append(event_obj)

        success_events = [e for e in parsed_events if e["status"] == "success"]
        self.assertEqual(len(success_events), 1)
        self.assertEqual(success_events[0]["key_alias"], "alias_k2")
        self.assertGreater(success_events[0]["latency_ms"], 0.0)
        self.assertEqual(success_events[0]["quota_remaining"]["rpd"], 99)

    def test_retry_header_formats_parsing(self) -> None:
        self.assertAlmostEqual(
            parse_retry_delay_headers({"x-ratelimit-reset-requests": "1m15.5s"}),
            75.5,
        )
        self.assertAlmostEqual(
            parse_retry_delay_headers({"x-ratelimit-reset-tokens": "500ms"}),
            0.5,
        )
        self.assertAlmostEqual(
            parse_retry_delay_headers(
                {"Retry-After": "Wed, 16 Dec 2026 00:48:30 GMT"},
                now=1_797_382_080.0,
            ),
            30.0,
        )


class TestAtomicLedgerPersistence(unittest.TestCase):
    """Verify reserve/commit/release lifecycle, disk reload, and TTL cleanup."""

    def test_reserve_commit_release_and_reload_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_file = Path(tmp) / "atomic_ledger.json"
            clock = FakeClock()
            limits = ModelLimits(rpd=2, rpm=2, tpm=2000, tpd=5000)

            ledger_a = QuotaLedger(ledger_file, clock=clock, reservation_ttl_seconds=120.0)
            out1 = ledger_a.try_reserve(
                provider="groq",
                org_id="org_1",
                model="openai/gpt-oss-20b",
                limits=limits,
                estimated_tokens=800,
            )
            self.assertTrue(out1.allowed)
            assert out1.reservation is not None

            ledger_b = QuotaLedger(ledger_file, clock=clock, reservation_ttl_seconds=120.0)
            out2 = ledger_b.try_reserve(
                provider="groq",
                org_id="org_1",
                model="openai/gpt-oss-20b",
                limits=limits,
                estimated_tokens=800,
            )
            self.assertTrue(out2.allowed)
            assert out2.reservation is not None

            out3 = ledger_b.try_reserve(
                provider="groq",
                org_id="org_1",
                model="openai/gpt-oss-20b",
                limits=limits,
                estimated_tokens=200,
            )
            self.assertFalse(out3.allowed)
            self.assertIn("rpd_exceeded", out3.reason)

            self.assertTrue(ledger_b.release(out2.reservation))
            snap_mid = ledger_a.get_bucket_snapshot(
                provider="groq", org_id="org_1", model="openai/gpt-oss-20b"
            )
            self.assertEqual(snap_mid["day_requests"], 1)
            self.assertEqual(snap_mid["active_reservations"], 1)

            ledger_a.commit(out1.reservation, actual_tokens=512)

            ledger_c = QuotaLedger(ledger_file, clock=clock, reservation_ttl_seconds=120.0)
            snap_final = ledger_c.get_bucket_snapshot(
                provider="groq", org_id="org_1", model="openai/gpt-oss-20b"
            )
            self.assertEqual(snap_final["day_requests"], 1)
            self.assertEqual(snap_final["day_tokens"], 512)
            self.assertEqual(snap_final["active_reservations"], 0)
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    def test_expired_reservation_is_pruned_after_ttl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_file = Path(tmp) / "ttl_ledger.json"
            clock = FakeClock()
            limits = ModelLimits(rpd=1)
            ledger = QuotaLedger(ledger_file, clock=clock, reservation_ttl_seconds=30.0)

            res = ledger.try_reserve(
                provider="groq",
                org_id="org_1",
                model="qwen/qwen3.8-27b",
                limits=limits,
                estimated_tokens=100,
            )
            self.assertTrue(res.allowed)

            blocked = ledger.try_reserve(
                provider="groq",
                org_id="org_1",
                model="qwen/qwen3.8-27b",
                limits=limits,
                estimated_tokens=100,
            )
            self.assertFalse(blocked.allowed)

            clock.advance(31.0)
            recovered = ledger.try_reserve(
                provider="groq",
                org_id="org_1",
                model="qwen/qwen3.8-27b",
                limits=limits,
                estimated_tokens=100,
            )
            self.assertTrue(recovered.allowed)


class TestSecretProviderAndRedaction(unittest.TestCase):
    """Verify lazy Kaggle Secrets loading and zero secret leakage in repr/errors/checkpoints."""

    def test_lazy_kaggle_secrets_and_safe_repr(self) -> None:
        kaggle_inits = 0

        class FakeKaggleClient:
            def get_secret(self, name: str) -> str | None:
                if name == "KAGGLE_ONLY_SECRET":
                    return "super_confidential_kaggle_val_999"
                return None

        def factory() -> FakeKaggleClient:
            nonlocal kaggle_inits
            kaggle_inits += 1
            return FakeKaggleClient()

        sp = SecretProvider(
            environ={"ENV_SECRET": "super_confidential_env_val_888"},
            sources=("env", "kaggle"),
            kaggle_client_factory=factory,
        )

        val_env = sp.get_secret("ENV_SECRET")
        self.assertEqual(val_env, "super_confidential_env_val_888")
        self.assertEqual(kaggle_inits, 0)

        val_kag = sp.get_secret("KAGGLE_ONLY_SECRET")
        self.assertEqual(val_kag, "super_confidential_kaggle_val_999")
        self.assertEqual(kaggle_inits, 1)

        self.assertEqual(
            sp.get_secret("KAGGLE_ONLY_SECRET"), "super_confidential_kaggle_val_999"
        )
        self.assertEqual(kaggle_inits, 1)

        for text in (repr(sp), str(sp)):
            self.assertNotIn("super_confidential_env_val_888", text)
            self.assertNotIn("super_confidential_kaggle_val_999", text)
            self.assertIn("ENV_SECRET", text)
            self.assertIn("KAGGLE_ONLY_SECRET", text)

        with self.assertRaises(SecretNotFoundError):
            sp.get_secret("NON_EXISTENT_SECRET", required=True)

    def test_real_kaggle_labels_and_wrong_kgat_in_GROQ_API_KEY_1(self) -> None:
        values = {
            "GROQ_API_KEY_1": "KGAT_wrong_kaggle_token_mock",
            "GROQ_API_KEY_2": "MOCK_KEY_GROQ_API_KEY_2",
            "GROQ_API_KEY_3": "MOCK_KEY_GROQ_API_KEY_3",
            "GROQ_API_KEY_4": "MOCK_KEY_GROQ_API_KEY_4",
            "GEMINI_API_KEY": "MOCK_KEY",
        }

        class FakeKaggleClient:
            def get_secret(self, name: str) -> str | None:
                return values.get(name)

        sp = SecretProvider(environ={}, sources=("env", "kaggle"), kaggle_client_factory=FakeKaggleClient)
        # GROQ_API_KEY_1 com KGAT_ e rejeitado; GROQ_API_KEY cai para GROQ_API_KEY_2.
        self.assertEqual(sp.get_secret("GROQ_API_KEY"), "MOCK_KEY_GROQ_API_KEY_2")
        self.assertEqual(sp.get_secret("GROQ_API_KEY_3"), "MOCK_KEY_GROQ_API_KEY_3")
        self.assertEqual(sp.get_secret("GROQ_API_KEY_4"), "MOCK_KEY_GROQ_API_KEY_4")
        self.assertEqual(sp.get_secret("GEMINI_API_KEY"), "MOCK_KEY")
        self.assertEqual(sp.get_secret("GEMINI_API_KEY"), "MOCK_KEY")
        self.assertIsNone(sp.get_secret("GROQ_API_KEY_1", required=False))

    def test_error_messages_and_checkpoints_redact_all_secrets(self) -> None:
        raw_groq_secret = "MOCK_KEY"
        raw_gem_secret = "MOCK_KEY"
        custom_secret = "custom_vault_secret_xyz_987654"

        with tempfile.TemporaryDirectory() as tmp:
            sp = SecretProvider(
                environ={
                    "GROQ_API_KEY": custom_secret,
                    "GEMINI_API_KEY": raw_gem_secret,
                },
                sources=("env",),
            )

            def leaky_transport(req: HttpRequest) -> HttpResponse:
                if "api.groq.com" in req.url:
                    raise RuntimeError(
                        f"Proxy failed for Authorization: Bearer {custom_secret} and {raw_groq_secret}"
                    )
                return HttpResponse(
                    500,
                    {"x-debug-key": raw_gem_secret},
                    f"Upstream error with x-goog-api-key={raw_gem_secret}".encode("utf-8"),
                )

            ckpt_mem = InMemoryCheckpointStore()
            cfg = RouterConfig.default(ledger_path=Path(tmp) / "ledger.json")
            router = LLMRouter(
                cfg,
                secret_provider=sp,
                transport=leaky_transport,
                checkpoint_store=ckpt_mem,
            )

            with self.assertRaises(QuotaExhaustedError) as ctx:
                router.complete(
                    prompt="teste redacao",
                    job_id="job_sec",
                    step="etapa_sec",
                )

            err_str = str(ctx.exception)
            self.assertNotIn(custom_secret, err_str)
            self.assertNotIn(raw_groq_secret, err_str)
            self.assertNotIn(raw_gem_secret, err_str)
            for att in ctx.exception.attempts:
                self.assertNotIn(custom_secret, att.detail)
                self.assertNotIn(raw_groq_secret, att.detail)
                self.assertNotIn(raw_gem_secret, att.detail)

            saved_ckpt = ckpt_mem.load("job_sec", "etapa_sec")
            assert saved_ckpt is not None
            self.assertEqual(saved_ckpt.status, "failed")
            ckpt_dump = json.dumps(saved_ckpt.to_dict())
            self.assertNotIn(custom_secret, ckpt_dump)
            self.assertNotIn(raw_groq_secret, ckpt_dump)
            self.assertNotIn(raw_gem_secret, ckpt_dump)

            http_err = ProviderHTTPError(
                f"Failed key={raw_gem_secret}",
                provider="gemini",
                status_code=500,
                headers={"x-goog-api-key": raw_gem_secret},
                body=f"token {raw_groq_secret}",
            )
            self.assertNotIn(raw_gem_secret, str(http_err))
            self.assertNotIn(raw_gem_secret, http_err.headers["x-goog-api-key"])
            self.assertNotIn(raw_groq_secret, http_err.body)


class TestParsersAndRequests(unittest.TestCase):
    """Verify Groq OpenAI-compatible, Gemini generateContent, and local JSON validators."""

    def test_groq_request_and_response_parser(self) -> None:
        req = build_groq_request(
            api_key="groq_test_token",
            model="qwen/qwen3.8-27b",
            messages=[
                {"role": "system", "content": "Responda em JSON."},
                {"role": "user", "content": "Analise cena 1."},
            ],
            temperature=0.1,
            max_tokens=512,
            json_mode=True,
        )
        self.assertEqual(req.method, "POST")
        self.assertEqual(req.headers["Authorization"], "Bearer groq_test_token")
        sent = json.loads(req.body.decode("utf-8"))
        self.assertEqual(sent["model"], "qwen/qwen3.8-27b")
        self.assertEqual(sent["response_format"], {"type": "json_object"})

        # Best-effort mode omits wire response_format while local validator extracts clean JSON.
        req_best = build_groq_request(
            api_key="groq_test_token",
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": "Contact sheet JSON"}],
            json_mode=True,
            best_effort_json=True,
        )
        sent_best = json.loads(req_best.body.decode("utf-8"))
        self.assertNotIn("response_format", sent_best)
        self.assertEqual(
            extract_and_validate_json('Resultado: {"ok": 1} fim.'),
            '{"ok": 1}',
        )

        parsed = parse_groq_response(
            make_groq_json('{"gap": false}', prompt_tokens=25, completion_tokens=10).decode(
                "utf-8"
            )
        )
        self.assertEqual(parsed.text, '{"gap": false}')
        self.assertEqual(parsed.prompt_tokens, 25)
        self.assertEqual(parsed.completion_tokens, 10)
        self.assertEqual(parsed.total_tokens, 35)
        self.assertEqual(parsed.finish_reason, "stop")

        with self.assertRaises(ResponseParseError):
            parse_groq_response('{"choices": []}')

    def test_gemini_generate_content_request_and_response_parser(self) -> None:
        req = build_gemini_request(
            api_key="gemini_header_only_token",
            model="gemma-4-31b-it",
            messages=[
                {"role": "system", "content": "Voce e o gap_analyzer."},
                {"role": "user", "content": "Avalie retencao."},
                {"role": "assistant", "content": "Retencao alta."},
                {"role": "user", "content": "Gere JSON final."},
            ],
            temperature=0.3,
            max_tokens=768,
            json_mode=True,
        )
        self.assertEqual(
            req.url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemma-4-31b-it:generateContent",
        )
        self.assertEqual(req.headers["x-goog-api-key"], "gemini_header_only_token")
        self.assertNotIn("key=", req.url)

        sent = json.loads(req.body.decode("utf-8"))
        self.assertEqual(
            sent["systemInstruction"],
            {"parts": [{"text": "Voce e o gap_analyzer."}]},
        )
        self.assertEqual(len(sent["contents"]), 3)
        self.assertEqual(sent["contents"][1]["role"], "model")
        self.assertEqual(sent["generationConfig"]["maxOutputTokens"], 768)
        self.assertEqual(sent["generationConfig"]["responseMimeType"], "application/json")

        raw_gemini = json.dumps(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "raciocinio interno", "thought": True},
                                {"text": '{"score": 9.4}'},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 85,
                },
            }
        )
        parsed = parse_gemini_response(raw_gemini)
        self.assertEqual(parsed.text, '{"score": 9.4}')
        self.assertEqual(parsed.prompt_tokens, 50)
        self.assertEqual(parsed.completion_tokens, 20)
        self.assertEqual(parsed.total_tokens, 85)
        self.assertEqual(parsed.finish_reason, "STOP")

        blocked_json = json.dumps({"promptFeedback": {"blockReason": "SAFETY"}})
        with self.assertRaises(ResponseParseError):
            parse_gemini_response(blocked_json)

    def test_token_estimation_positive_and_monotonic(self) -> None:
        short_est = estimate_tokens([{"role": "user", "content": "Oi"}], max_output_tokens=100)
        long_est = estimate_tokens(
            [{"role": "user", "content": "Texto muito maior " * 100}],
            max_output_tokens=100,
        )
        self.assertGreater(short_est, 100)
        self.assertGreater(long_est, short_est)


if __name__ == "__main__":
    unittest.main()
