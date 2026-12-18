"""Testes de importacao dos 8 modulos, validacao de contratos JSON e maquina de estados."""

from __future__ import annotations

import importlib
import unittest

from schemas import (
    IllegalStateTransitionError,
    JobManifest,
    JobStateMachine,
    JobStatus,
    ModelRegistryConfig,
    ValidationError,
)


SAMPLE_PORTO_MANIFEST = {
    "job_id": "20261215_ep01_cena_porto",
    "modo_execucao": "AUTONOMO",
    "pausar_pos_keyframes": False,
    "max_gpu_minutes": 90,
    "resolucao": {"largura": 768, "altura": 448, "fps": 24},
    "duracao_max_take_seg": 4.5,
    "estilo_global": "cinematic film grain, 35mm lens, dramatic rim lighting, high detail",
    "prompt_negativo_global": "blurry, deformed face, extra limbs, melting objects, watermark",
    "briefing_bruto": None,
    "trilha_sonora": {
        "arquivo_asset": "assets/trilha_suspense.mp3",
        "volume_db": -16,
        "ducking_fala_db": -12,
    },
    "elenco": {
        "narrador": {
            "voz_ref": "assets/vozes/narrador_grave.wav",
            "imagem_ref_rosto": None,
            "ficha_visual": None,
        },
        "carlos": {
            "voz_ref": "assets/vozes/carlos.wav",
            "imagem_ref_rosto": "assets/refs/carlos_base.png",
            "ficha_visual": "38yo Brazilian man, short dark hair, scarred eyebrow, worn brown leather jacket",
        },
    },
    "cenas": [
        {
            "cena_id": "c01",
            "tipo": "narracao_off",
            "falante": "narrador",
            "texto_fala": "O nevoeiro engoliu o cais antes mesmo do primeiro alarme tocar.",
            "emocao_voz": "grave, lento, tenso",
            "imagem_base_cena": "assets/cenas/porto_inicial.png",
            "usar_ref_personagem": None,
            "prompt_keyframe": None,
            "prompt_movimento": "Slow cinematic drone push-in over foggy docks at dawn, water ripples",
            "precisa_lipsync": False,
            "continuar_cena_anterior": False,
            "transicao_saida": "cut",
        },
        {
            "cena_id": "c02",
            "tipo": "fala_em_cena",
            "falante": "carlos",
            "texto_fala": "Fecha o portao agora, eles ja acharam a gente!",
            "emocao_voz": "urgente, ofegante",
            "imagem_base_cena": None,
            "usar_ref_personagem": "carlos",
            "prompt_keyframe": "Medium close-up of [carlos] turning toward camera inside dark warehouse",
            "prompt_movimento": "Slight handheld shake, natural head movement while speaking",
            "precisa_lipsync": True,
            "continuar_cena_anterior": False,
            "transicao_saida": "cut",
        },
    ],
}


class TestImportsSchemasAndStates(unittest.TestCase):
    def test_all_eight_architecture_modules_are_importable(self) -> None:
        modules = [
            "schemas",
            "drive_bus",
            "memory_manager",
            "gap_analyzer",
            "internal_crew",
            "stages.stage_tts_clock",
            "stages.stage_visual_video",
            "stages.stage_assembly",
            "kaggle_entrypoint",
            "build_kaggle_datasets",
        ]
        for mod_name in modules:
            imported = importlib.import_module(mod_name)
            self.assertIsNotNone(imported, f"Falha ao importar modulo {mod_name}")

    def test_job_manifest_validates_canonical_blueprint_json(self) -> None:
        manifest = JobManifest.model_validate(SAMPLE_PORTO_MANIFEST)
        self.assertEqual(manifest.job_id, "20261215_ep01_cena_porto")
        self.assertEqual(len(manifest.cenas), 2)
        self.assertEqual(manifest.max_tentativas_take, 3)
        self.assertAlmostEqual(manifest.nota_minima_media, 7.0)
        roundtrip = JobManifest.model_validate_json(manifest.model_dump_json())
        self.assertEqual(manifest, roundtrip)

    def test_job_manifest_rejects_malformed_and_inconsistent_payloads(self) -> None:
        # 1. JSON malformado
        with self.assertRaises(ValidationError):
            JobManifest.model_validate_json("{malformed_json:")

        # 2. Sem cenas e sem briefing_bruto
        bad_empty = dict(SAMPLE_PORTO_MANIFEST, cenas=[], briefing_bruto="   ")
        with self.assertRaises(ValidationError):
            JobManifest.model_validate(bad_empty)

        # 3. Primeira cena pedindo continuar_cena_anterior=True
        c01_bad = dict(SAMPLE_PORTO_MANIFEST["cenas"][0], continuar_cena_anterior=True)
        with self.assertRaises(ValidationError):
            JobManifest.model_validate(dict(SAMPLE_PORTO_MANIFEST, cenas=[c01_bad]))

        # 4. precisa_lipsync=True em narracao_off
        c01_lipsync = dict(SAMPLE_PORTO_MANIFEST["cenas"][0], precisa_lipsync=True)
        with self.assertRaises(ValidationError):
            JobManifest.model_validate(dict(SAMPLE_PORTO_MANIFEST, cenas=[c01_lipsync]))

        # 5. Campo extra desconhecido ou orcamento invalido
        with self.assertRaises(ValidationError):
            JobManifest.model_validate(dict(SAMPLE_PORTO_MANIFEST, max_tentativas_take=0))
        with self.assertRaises(ValidationError):
            JobManifest.model_validate(dict(SAMPLE_PORTO_MANIFEST, campo_inventado=123))

    def test_state_machine_enforces_valid_and_blocks_illegal_transitions(self) -> None:
        self.assertEqual(
            JobStateMachine.validate_transition(JobStatus.RECEBIDO, JobStatus.TRIAGEM_LACUNAS),
            JobStatus.TRIAGEM_LACUNAS,
        )
        self.assertEqual(
            JobStateMachine.validate_transition(JobStatus.ONDA4_VIDEO, JobStatus.PAUSADO_LIMITE_12H),
            JobStatus.PAUSADO_LIMITE_12H,
        )
        self.assertEqual(
            JobStateMachine.validate_transition(JobStatus.PAUSADO_LIMITE_12H, JobStatus.ONDA4_VIDEO),
            JobStatus.ONDA4_VIDEO,
        )

        # Pulo ilegal direto de RECEBIDO para CONCLUIDO
        with self.assertRaises(IllegalStateTransitionError):
            JobStateMachine.validate_transition(JobStatus.RECEBIDO, JobStatus.CONCLUIDO)

        # Estado terminal CONCLUIDO nao pode voltar para ONDA1_VOZES
        with self.assertRaises(IllegalStateTransitionError):
            JobStateMachine.validate_transition(JobStatus.CONCLUIDO, JobStatus.ONDA1_VOZES)

    def test_model_registry_is_configurable_and_marks_t4_validation_todo(self) -> None:
        reg = ModelRegistryConfig()
        self.assertEqual(set(reg.engines.keys()), {"tts", "keyframe", "video", "lipsync", "vlm_crew"})
        self.assertEqual(reg.engines["vlm_crew"].device, "cuda:1")
        self.assertEqual(reg.engines["video"].device, "cuda:0")
        for slot, entry in reg.engines.items():
            self.assertFalse(entry.validated_on_kaggle_t4, f"Slot {slot} nao deve fingir validacao T4 previa")
            self.assertIn("TODO(T4-VALIDATION)", entry.validation_todo)


if __name__ == "__main__":
    unittest.main()
