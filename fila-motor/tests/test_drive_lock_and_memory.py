"""Testes de escrita atomica .bak, trava session_lock com heartbeat, compactacao e Lazy Pull."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from drive_bus import DriveBus, DrivePaths, LocalDriveBackend, LockConflictError
from memory_manager import MemoryManager
from schemas import JobManifest, JobMemory, JobStatus, StudioBrain
from tests.test_schemas_and_states import SAMPLE_PORTO_MANIFEST


class FakeClock:
    def __init__(self, initial: float = 1_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestDriveLockAtomicWriteAndMemory(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.clock = FakeClock()
        self.backend = LocalDriveBackend(self.root / "drive")
        self.drive = DriveBus(self.backend, time_fn=self.clock)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_atomic_write_creates_bak_and_recovers_from_corrupted_primary(self) -> None:
        brain_v1 = StudioBrain(versao="1.0.0", licoes_universais=["regra inicial estavel"])
        self.drive.write_model_atomic(DrivePaths.STUDIO_BRAIN, brain_v1, create_bak=True)
        self.assertFalse(self.drive.exists(f"{DrivePaths.STUDIO_BRAIN}.bak"))

        brain_v2 = StudioBrain(versao="1.1.0", licoes_universais=["regra inicial estavel", "segunda regra"])
        self.drive.write_model_atomic(DrivePaths.STUDIO_BRAIN, brain_v2, create_bak=True)
        self.assertTrue(self.drive.exists(f"{DrivePaths.STUDIO_BRAIN}.bak"))

        # Verifica que o .bak guarda exatamente a versao anterior (v1)
        bak_loaded = self.drive.read_model(f"{DrivePaths.STUDIO_BRAIN}.bak", StudioBrain, fallback_to_bak=False)
        self.assertEqual(bak_loaded.versao, "1.0.0")

        # Simula queda abrupta corrompendo o arquivo principal no meio da gravacao
        self.backend.write_bytes_raw(DrivePaths.STUDIO_BRAIN, b"{corrupted-truncated-json")
        recovered = self.drive.read_model(DrivePaths.STUDIO_BRAIN, StudioBrain, fallback_to_bak=True)
        self.assertEqual(recovered.versao, "1.0.0")

        # Confirma que o arquivo principal foi restaurado automaticamente a partir do .bak
        re_read_direct = self.drive.read_model(DrivePaths.STUDIO_BRAIN, StudioBrain, fallback_to_bak=False)
        self.assertEqual(re_read_direct.versao, "1.0.0")

    def test_session_lock_blocks_concurrent_worker_respects_heartbeat_and_expires_after_ttl(self) -> None:
        lock_a = self.drive.acquire_lock(job_id="job_porto", owner_id="worker-A", ttl_seconds=600)
        self.assertEqual(lock_a.owner_id, "worker-A")

        # 4 minutos depois: worker-B tenta abrir o mesmo job e e bloqueado
        self.clock.advance(240)
        with self.assertRaises(LockConflictError):
            self.drive.acquire_lock(job_id="job_porto", owner_id="worker-B", ttl_seconds=600)

        # Worker-B tambem nao pode liberar a trava ativa do worker-A
        with self.assertRaises(LockConflictError):
            self.drive.release_lock("worker-B")

        # 5 minutos (t=300s): worker-A renova heartbeat
        self.clock.advance(60)
        self.drive.refresh_heartbeat("worker-A")

        # Em t=750s (450s desde o ultimo heartbeat < 600s TTL): trava continua ativa!
        self.clock.advance(450)
        with self.assertRaises(LockConflictError):
            self.drive.acquire_lock(job_id="job_porto", owner_id="worker-B", ttl_seconds=600)

        # Em t=950s (650s desde o ultimo heartbeat > 600s TTL): sessao A morreu, worker-B assume!
        self.clock.advance(200)
        lock_b = self.drive.acquire_lock(job_id="job_porto", owner_id="worker-B", ttl_seconds=600)
        self.assertEqual(lock_b.owner_id, "worker-B")
        self.assertTrue(self.drive.release_lock("worker-B"))
        self.assertIsNone(self.drive.get_current_lock())

    def test_rolling_summary_compacts_over_15_items_and_archives_raw_history(self) -> None:
        manifest = JobManifest.model_validate(SAMPLE_PORTO_MANIFEST)
        self.drive.write_model_atomic(DrivePaths.job_manifest(manifest.job_id), manifest)

        mgr = MemoryManager(
            self.drive,
            owner_id="worker-mem",
            staging_dir=self.root / "staging",
            time_fn=self.clock,
        )
        mgr.boot_job(manifest.job_id)

        for i in range(1, 18):
            mgr.record_what_worked(f"Configuracao aprovada #{i}: seed={100 + i}, motion=0.40")

        assert mgr.job_memory is not None
        self.assertGreaterEqual(len(mgr.job_memory.o_que_deu_certo), 5)
        self.assertLessEqual(len(mgr.job_memory.o_que_deu_certo), 8)
        self.assertEqual(mgr.job_memory.compactacoes_realizadas, 1)

        archive_path = DrivePaths.archive_log(manifest.job_id)
        self.assertTrue(self.drive.exists(archive_path))
        lines = self.drive.read_bytes(archive_path).decode("utf-8").strip().splitlines()
        self.assertEqual(len(lines), 1)
        archived_entry = json.loads(lines[0])
        self.assertEqual(len(archived_entry["itens_arquivados"]), 16)

    def test_lazy_pull_downloads_only_metadata_and_last_frame_skipping_approved_mp4(self) -> None:
        manifest = JobManifest.model_validate(SAMPLE_PORTO_MANIFEST)
        jid = manifest.job_id
        self.drive.write_model_atomic(DrivePaths.job_manifest(jid), manifest)

        approved_mp4_path = DrivePaths.take_video(jid, "c01_t1")
        last_frame_path = DrivePaths.take_last_frame(jid, "c01_t1")
        self.drive.write_bytes_atomic(approved_mp4_path, b"HEAVY_VIDEO_BYTES_DO_NOT_DOWNLOAD")
        self.drive.write_bytes_atomic(last_frame_path, b"LAST_FRAME_PNG_BYTES")

        mem = JobMemory(job_id=jid, status=JobStatus.PAUSADO_LIMITE_12H)
        mem.takes_aprovados["c01_t1"] = approved_mp4_path
        mem.ponteiro_retomada.proxima_onda = 4
        mem.ponteiro_retomada.proxima_cena = "c02"
        mem.ponteiro_retomada.arquivo_ultimo_frame_drive = last_frame_path
        self.drive.write_model_atomic(DrivePaths.job_memory(jid), mem)

        # Limpa log de leituras antes do boot da nova sessao
        self.backend.read_log.clear()
        ctx = self.drive.lazy_pull_job_context(jid, self.root / "lazy_staging")

        self.assertIsNotNone(ctx.local_last_frame_path)
        assert ctx.local_last_frame_path is not None
        self.assertEqual(ctx.local_last_frame_path.read_bytes(), b"LAST_FRAME_PNG_BYTES")
        self.assertNotIn(approved_mp4_path, self.backend.read_log)
        self.assertIn(last_frame_path, self.backend.read_log)


if __name__ == "__main__":
    unittest.main()
