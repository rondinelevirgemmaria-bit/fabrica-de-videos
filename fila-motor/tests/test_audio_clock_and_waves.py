"""Testes do Relogio Mestre de audio, normalizacao TTS -14 LUFS, nitidez Laplaciana e setpts FFmpeg."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from drive_bus import DriveBus, LocalDriveBackend
from memory_manager import MemoryManager
from schemas import CenaSpec, JobManifest, JobStatus, TipoCena
from stages import Cuda0VRAMGuard, VRAMOverlapError
from stages.stage_assembly import clamp_setpts_factor
from stages.stage_tts_clock import (
    MockTTSAdapter,
    WaveAndFfprobeAudioClock,
    calculate_scene_takes_from_duration,
    measure_wav_rms_dbfs,
    run_wave1_tts,
    run_wave2_master_clock,
)
from stages.stage_visual_video import (
    compute_laplacian_variance,
    make_synthetic_pattern_png,
    select_sharpest_tail_frame,
)
from tests.test_schemas_and_states import SAMPLE_PORTO_MANIFEST


class TestAudioClockLaplacianAndSync(unittest.TestCase):
    def test_master_clock_calculates_exact_takes_and_frames_from_audio_duration(self) -> None:
        cena = CenaSpec(
            cena_id="c01",
            tipo=TipoCena.NARRACAO_OFF,
            falante="narrador",
            texto_fala="Teste matematico do relogio mestre.",
        )

        # Caso 1: 4.500 ms exatos com max 4.5s -> 1 unico take de 108 frames (24 fps)
        plan_exact = calculate_scene_takes_from_duration(
            job_id="job_math",
            cena=cena,
            duracao_audio_ms=4500,
            duracao_max_take_seg=4.5,
            fps=24,
            arquivo_audio_drive="/02_AUDIO/job_math/c01.wav",
        )
        self.assertEqual(plan_exact.num_takes, 1)
        self.assertEqual(plan_exact.takes[0].duracao_ms, 4500)
        self.assertEqual(plan_exact.takes[0].num_frames, 108)

        # Caso 2: 10.000 ms (10s) com max 4.5s -> teto(10 / 4.5) = 3 sub-takes somando exatamente 10.000 ms
        plan_multi = calculate_scene_takes_from_duration(
            job_id="job_math",
            cena=cena,
            duracao_audio_ms=10_000,
            duracao_max_take_seg=4.5,
            fps=24,
            arquivo_audio_drive="/02_AUDIO/job_math/c01.wav",
        )
        self.assertEqual(plan_multi.num_takes, 3)
        self.assertEqual(sum(t.duracao_ms for t in plan_multi.takes), 10_000)
        self.assertEqual(plan_multi.takes[0].inicio_ms, 0)
        self.assertEqual(plan_multi.takes[-1].fim_ms, 10_000)
        # Chaves de idempotencia unicas por sub-take
        keys = {t.idempotency_key for t in plan_multi.takes}
        self.assertEqual(len(keys), 3)

    def test_wave1_tts_recovers_from_silent_attempt_and_normalizes_to_minus_14_lufs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = DriveBus(LocalDriveBackend(root / "drive"))
            manifest = JobManifest.model_validate(SAMPLE_PORTO_MANIFEST)
            drive.write_model_atomic(f"/01_FILA/{manifest.job_id}/job_manifest.json", manifest)

            mgr = MemoryManager(drive, owner_id="w1-test", staging_dir=root / "staging")
            mgr.boot_job(manifest.job_id)
            mgr.transition_status(JobStatus.TRIAGEM_LACUNAS, proxima_onda=1)
            vram = Cuda0VRAMGuard()

            c01_text = manifest.cenas[0].texto_fala
            assert c01_text is not None
            tts = MockTTSAdapter(
                fixed_durations_by_text={c01_text: 6.0},
                fail_silent_first_attempt_for={c01_text},
            )

            audios = run_wave1_tts(
                manifest=manifest,
                drive=drive,
                memory_mgr=mgr,
                vram_guard=vram,
                tts_adapter=tts,
            )
            self.assertEqual(vram.cleanup_count, 1)
            self.assertFalse(tts.loaded_on_cuda0)
            # Tentou 2x para c01 (1a silenciosa -> 2a normalizada) e 1x para c02 = 3 chamadas
            self.assertEqual(len(tts.calls), 3)

            c01_wav = drive.read_bytes(audios["c01"])
            measured_lufs = measure_wav_rms_dbfs(c01_wav)
            self.assertAlmostEqual(measured_lufs, -14.0, delta=0.25)

            timeline = run_wave2_master_clock(
                manifest=manifest,
                drive=drive,
                memory_mgr=mgr,
                clock_probe=WaveAndFfprobeAudioClock(),
            )
            c01_tl = next(c for c in timeline.cenas if c.cena_id == "c01")
            self.assertEqual(c01_tl.duracao_audio_ms, 6000)
            self.assertEqual(c01_tl.num_takes, 2)  # ceil(6.0 / 4.5) = 2 takes

    def test_laplacian_sharpness_selector_picks_sharpest_among_last_10_frames(self) -> None:
        blurry = make_synthetic_pattern_png(seed=1, sharpness_contrast=20)
        medium = make_synthetic_pattern_png(seed=2, sharpness_contrast=90)
        razor_sharp = make_synthetic_pattern_png(seed=3, sharpness_contrast=250)

        self.assertGreater(compute_laplacian_variance(razor_sharp), compute_laplacian_variance(medium))
        self.assertGreater(compute_laplacian_variance(medium), compute_laplacian_variance(blurry))

        frames = [blurry] * 5 + [medium, blurry, razor_sharp, medium, blurry]
        chosen, score, idx = select_sharpest_tail_frame(frames, tail_window=10)
        self.assertEqual(idx, 7)
        self.assertEqual(chosen, razor_sharp)
        self.assertGreater(score, 10_000.0)

    def test_setpts_clamp_and_vram_overlap_protection(self) -> None:
        factor_ok, clamped_ok = clamp_setpts_factor(3000, 2900)
        self.assertFalse(clamped_ok)
        self.assertAlmostEqual(factor_ok, 1.0345, places=3)

        factor_high, clamped_high = clamp_setpts_factor(5000, 3000)
        self.assertTrue(clamped_high)
        self.assertEqual(factor_high, 1.08)

        factor_low, clamped_low = clamp_setpts_factor(2000, 3500)
        self.assertTrue(clamped_low)
        self.assertEqual(factor_low, 0.92)

        guard = Cuda0VRAMGuard()
        with self.assertRaises(VRAMOverlapError):
            with guard.wave_engine_scope("onda_a", object()):
                with guard.wave_engine_scope("onda_b_ilegal", object()):
                    pass
        # Apos sair do bloco externo, guarda deve estar limpa
        self.assertIsNone(guard.active_wave)


if __name__ == "__main__":
    unittest.main()
