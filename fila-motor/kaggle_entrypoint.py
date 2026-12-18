"""Ponto de entrada unificado no Kaggle (Modo A: BATCH Headless | Modo B: SERVER FastAPI + Tunel).

Amarra de ponta a ponta:
- Lock distribuido session_lock.json com heartbeat no Google Drive
- Hidratacao Lazy Pull e Memoria em 3 Camadas + Watchdog 11h15m
- Triagem automatica de lacunas (gap_analyzer.py)
- Execucao sequencial das 6 ondas com isolamento estrito Dual-GPU (cuda:0 motores | cuda:1 VLM)
- Retomada idempotente apos queda ou limite de 12h sem refazer ativos ja aprovados
- Servidor API autenticado via Bearer Token (WORKER_API_TOKEN) + publicacao de kaggle_endpoint.json
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

from drive_bus import DriveBus, DrivePaths, LocalDriveBackend, GoogleDriveServiceAccountBackend, get_secret
from engine_manager import SingleGPUEngineManager
from gap_analyzer import GapAnalyzer
from image_qc import PreVideoQCGate
from internal_crew import InternalCrewOrchestrator
from job_queue import MotorJobQueue
from memory_manager import MemoryManager
from schemas import (
    CenaStatus,
    JobManifest,
    JobMemory,
    JobStatus,
    KaggleEndpointInfo,
    ValidationError,
)
from stages import Cuda0VRAMGuard
from stages.stage_assembly import (
    FFmpegAdapter,
    HttpWebhookNotifier,
    MockFFmpegAdapter,
    MockWebhookNotifier,
    WebhookNotifier,
    run_wave6_assembly,
)
from stages.stage_tts_clock import (
    AudioClockProbe,
    TTSAdapter,
    run_wave1_tts,
    run_wave2_master_clock,
)
from stages.stage_visual_video import (
    KeyframeEngineAdapter,
    LipSyncEngineAdapter,
    VideoEngineAdapter,
    run_wave3_keyframes,
    run_wave4_video_generation,
    run_wave5_selective_lipsync,
)


@dataclass
class PipelineExecutionSummary:
    job_id: str
    final_status: JobStatus
    vram_cleanups_cuda0: int
    dlq_takes: list[str]
    video_final_drive_path: str | None = None
    paused_reason: str | None = None


class VideoFactoryPipeline:
    """Orquestrador deterministico das Etapas 2 a 5 da Fabrica Autonoma de Video."""

    def __init__(
        self,
        *,
        drive: DriveBus,
        staging_root: str | Path,
        owner_id: str = "kaggle-worker-01",
        crew: InternalCrewOrchestrator | None = None,
        tts_adapter: TTSAdapter | None = None,
        clock_probe: AudioClockProbe | None = None,
        keyframe_adapter: KeyframeEngineAdapter | None = None,
        video_adapter: VideoEngineAdapter | None = None,
        lipsync_adapter: LipSyncEngineAdapter | None = None,
        ffmpeg_adapter: FFmpegAdapter | None = None,
        notifier: WebhookNotifier | None = None,
        watchdog_limit_seconds: float = MemoryManager.WATCHDOG_LIMIT_SECONDS,
        time_fn: Callable[[], float] = time.time,
        start_heartbeat_thread: bool = False,
        mode: str = "BATCH",
        engine_manager: SingleGPUEngineManager | None = None,
        pre_video_qc: PreVideoQCGate | None = None,
        motor_queue: MotorJobQueue | None = None,
    ) -> None:
        self.drive = drive
        self.staging_root = Path(staging_root)
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self.owner_id = owner_id
        self.crew = crew or InternalCrewOrchestrator()
        self.gap_analyzer = GapAnalyzer(self.drive, self.crew)
        self.tts_adapter = tts_adapter
        self.clock_probe = clock_probe
        self.keyframe_adapter = keyframe_adapter
        self.video_adapter = video_adapter
        self.lipsync_adapter = lipsync_adapter
        self.ffmpeg_adapter = ffmpeg_adapter
        self.notifier = notifier or MockWebhookNotifier()
        self.watchdog_limit_seconds = watchdog_limit_seconds
        self.time_fn = time_fn
        self.start_heartbeat_thread = start_heartbeat_thread
        self.mode = mode
        self.vram_guard = Cuda0VRAMGuard()
        self.active_memory_mgr: MemoryManager | None = None
        self.engine_manager = engine_manager
        self.pre_video_qc = pre_video_qc
        self.motor_queue = motor_queue

    def get_motor_queue(self) -> MotorJobQueue:
        """Retorna (ou inicializa sob demanda) a fila unica do motor integrada ao DriveBus."""
        if self.motor_queue is None:
            mgr = self.engine_manager or SingleGPUEngineManager.build_mock_default(
                self.staging_root / "weights_cache"
            )
            self.engine_manager = mgr
            self.motor_queue = MotorJobQueue(
                drive=self.drive,
                engine_manager=mgr,
                pre_video_qc=self.pre_video_qc or PreVideoQCGate(),
                owner_notifier=lambda dono, payload: self.notifier.send_once(
                    f"motor_owner:{dono}:{payload['job_id']}", payload
                ),
                worker_id=self.owner_id,
                time_fn=self.time_fn,
            )
        return self.motor_queue

    def run_job(self, job_id: str) -> PipelineExecutionSummary:
        """Executa ou retoma um job ponta a ponta protegendo lock, VRAM e checkpoints."""
        job_staging = self.staging_root / job_id
        job_staging.mkdir(parents=True, exist_ok=True)

        self.drive.acquire_lock(
            job_id=job_id,
            owner_id=self.owner_id,
            start_heartbeat_thread=self.start_heartbeat_thread,
            mode=self.mode,
        )
        memory_mgr = MemoryManager(
            self.drive,
            owner_id=self.owner_id,
            staging_dir=job_staging,
            watchdog_limit_seconds=self.watchdog_limit_seconds,
            time_fn=self.time_fn,
        )
        self.active_memory_mgr = memory_mgr

        try:
            ctx = memory_mgr.boot_job(job_id)
            mem = memory_mgr.job_memory
            assert mem is not None

            # Idempotencia global: se o job ja concluiu anteriormente, nao refaz
            if mem.status in (JobStatus.CONCLUIDO, JobStatus.CONCLUIDO_COM_DLQ):
                memory_mgr.mark_clean_completion()
                return PipelineExecutionSummary(
                    job_id=job_id,
                    final_status=mem.status,
                    vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                    dlq_takes=list(mem.fila_cenas.revisao_humana_dlq),
                    video_final_drive_path=DrivePaths.video_final(job_id),
                )

            if mem.status == JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES and not mem.keyframes_liberados_humano:
                memory_mgr.mark_clean_completion()
                return PipelineExecutionSummary(
                    job_id=job_id,
                    final_status=JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES,
                    vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                    dlq_takes=[],
                    paused_reason="Aguardando POST /v1/jobs/{id}/approve para liberar keyframes.",
                )

            # Preserva ponteiro de retomada caso esteja voltando de PAUSADO_LIMITE_12H
            resume_wave = mem.ponteiro_retomada.proxima_onda

            # Etapa 3: Triagem de Lacunas (reaproveita plano salvo na retomada)
            if ctx.plano_lacunas is not None and resume_wave >= 1 and len(ctx.manifest.cenas) > 0:
                manifest = ctx.manifest
                plano_lacunas = ctx.plano_lacunas
            else:
                manifest, plano_lacunas = self.gap_analyzer.analyze_and_prepare(
                    ctx.manifest,
                    memory_mgr.studio_brain,
                    memory_mgr=memory_mgr,
                )

            # Onda 1: Sintese de Vozes (cuda:0) - pulada na retomada se ja concluida
            if resume_wave < 2:
                run_wave1_tts(
                    manifest=manifest,
                    drive=self.drive,
                    memory_mgr=memory_mgr,
                    vram_guard=self.vram_guard,
                    tts_adapter=self.tts_adapter,
                )
                if mem.status == JobStatus.PAUSADO_LIMITE_12H:
                    return PipelineExecutionSummary(
                        job_id=job_id,
                        final_status=JobStatus.PAUSADO_LIMITE_12H,
                        vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                        dlq_takes=[],
                        paused_reason=mem.resumo_executivo_atual,
                    )

            # Onda 2: Relogio Mestre de Audio (CPU)
            if ctx.timeline_plan is not None and resume_wave >= 3:
                timeline = ctx.timeline_plan
            else:
                timeline = run_wave2_master_clock(
                    manifest=manifest,
                    drive=self.drive,
                    memory_mgr=memory_mgr,
                    clock_probe=self.clock_probe,
                )

            # Onda 3: Keyframes Faltantes (cuda:0 + cuda:1)
            if resume_wave < 4 or (manifest.pausar_pos_keyframes and not mem.keyframes_liberados_humano):
                w3_res = run_wave3_keyframes(
                    manifest=manifest,
                    plano_lacunas=plano_lacunas,
                    drive=self.drive,
                    memory_mgr=memory_mgr,
                    crew=self.crew,
                    vram_guard=self.vram_guard,
                    keyframe_adapter=self.keyframe_adapter,
                    notify_hook=self.notifier.send_once,
                )
                if w3_res.paused_for_human_approval:
                    memory_mgr.mark_clean_completion()
                    return PipelineExecutionSummary(
                        job_id=job_id,
                        final_status=JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES,
                        vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                        dlq_takes=[],
                        paused_reason="Pausa pos-keyframes ativa; contact_sheet.jpg disponivel no Drive.",
                    )
                if mem.status == JobStatus.PAUSADO_LIMITE_12H:
                    return PipelineExecutionSummary(
                        job_id=job_id,
                        final_status=JobStatus.PAUSADO_LIMITE_12H,
                        vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                        dlq_takes=[],
                        paused_reason=mem.resumo_executivo_atual,
                    )

            # Onda 4: Geracao de Video + Loop de Qualidade + Extrator Laplaciano + DLQ
            w4_res = run_wave4_video_generation(
                manifest=manifest,
                timeline=timeline,
                drive=self.drive,
                memory_mgr=memory_mgr,
                crew=self.crew,
                vram_guard=self.vram_guard,
                video_adapter=self.video_adapter,
            )
            if w4_res.paused_by_watchdog or mem.status == JobStatus.PAUSADO_LIMITE_12H:
                return PipelineExecutionSummary(
                    job_id=job_id,
                    final_status=JobStatus.PAUSADO_LIMITE_12H,
                    vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                    dlq_takes=w4_res.dlq_takes,
                    paused_reason=mem.resumo_executivo_atual,
                )

            # Onda 5: Lip-Sync Seletivo (cuda:0)
            run_wave5_selective_lipsync(
                manifest=manifest,
                timeline=timeline,
                drive=self.drive,
                memory_mgr=memory_mgr,
                vram_guard=self.vram_guard,
                lipsync_adapter=self.lipsync_adapter,
            )
            if mem.status == JobStatus.PAUSADO_LIMITE_12H:
                return PipelineExecutionSummary(
                    job_id=job_id,
                    final_status=JobStatus.PAUSADO_LIMITE_12H,
                    vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                    dlq_takes=w4_res.dlq_takes,
                    paused_reason=mem.resumo_executivo_atual,
                )

            # Onda 6: Montagem Sincronizada por Audio (FFmpeg) + Relatorios + Webhook unico
            w6_res = run_wave6_assembly(
                manifest=manifest,
                plano_lacunas=plano_lacunas,
                timeline=timeline,
                raw_video_durations_ms=w4_res.raw_video_durations_ms,
                dlq_takes=w4_res.dlq_takes,
                vram_cleanups_count=self.vram_guard.cleanup_count,
                drive=self.drive,
                memory_mgr=memory_mgr,
                crew=self.crew,
                staging_dir=job_staging,
                ffmpeg_adapter=self.ffmpeg_adapter,
                notifier=self.notifier,
            )
            memory_mgr.mark_clean_completion()
            return PipelineExecutionSummary(
                job_id=job_id,
                final_status=w6_res.relatorio.status_final,
                vram_cleanups_cuda0=self.vram_guard.cleanup_count,
                dlq_takes=w6_res.relatorio.takes_em_dlq,
                video_final_drive_path=w6_res.relatorio.arquivo_video_final_drive,
            )
        except Exception:
            try:
                self.drive.release_lock(self.owner_id)
            except Exception:
                pass
            raise

    def run_batch_queue(self, *, target_job_id: str | None = None) -> list[PipelineExecutionSummary]:
        """Modo A (BATCH): processa jobs em /01_FILA/ e encerra limpo para economizar cota GPU."""
        job_ids = [target_job_id] if target_job_id else self.drive.list_pending_jobs()
        summaries: list[PipelineExecutionSummary] = []
        for jid in job_ids:
            if not self.drive.exists(DrivePaths.job_manifest(jid)):
                continue
            summary = self.run_job(jid)
            summaries.append(summary)
            if summary.final_status == JobStatus.PAUSADO_LIMITE_12H:
                break
        return summaries


# ============================================================================
# MODO B: SERVIDOR INTERATIVO (BEARER TOKEN + TUNEL + PUBLICACAO NO DRIVE)
# ============================================================================


class TunnelAdapter(ABC):
    @abstractmethod
    def start_tunnel(self, local_port: int) -> str:
        """Inicia tunel reverso e retorna URL publica HTTPS."""

    @abstractmethod
    def stop_tunnel(self) -> None:
        """Encerra processo do tunel."""


class MockTunnelAdapter(TunnelAdapter):
    """Tunel simulado offline para validacao de publicacao em kaggle_endpoint.json."""

    def __init__(self, fake_url: str = "https://mock-video-factory.trycloudflare.com") -> None:
        self.fake_url = fake_url
        self.active = False

    def start_tunnel(self, local_port: int) -> str:
        self.active = True
        return self.fake_url

    def stop_tunnel(self) -> None:
        self.active = False


class CloudflaredTunnelAdapter(TunnelAdapter):
    """Adapter de producao para Cloudflare Quick Tunnel no Kaggle."""

    def __init__(self, binary_path: str = "cloudflared") -> None:
        self.binary_path = binary_path
        self._proc: subprocess.Popen[str] | None = None

    def start_tunnel(self, local_port: int) -> str:
        self._proc = subprocess.Popen(
            [self.binary_path, "tunnel", "--url", f"http://127.0.0.1:{local_port}", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert self._proc.stdout is not None
        pattern = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")
        deadline = time.time() + 30.0
        while time.time() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                break
            match = pattern.search(line)
            if match:
                return match.group(0)
        self.stop_tunnel()
        raise RuntimeError("Timeout aguardando URL publica do cloudflared.")

    def stop_tunnel(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


def probe_gpus_health() -> dict[str, Any]:
    """Inspeciona GPUs cuda:0 e cuda:1 via torch quando disponivel ou reporta modo mock/CPU."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            gpus: dict[str, Any] = {}
            for idx in range(min(2, torch.cuda.device_count())):
                free_b, total_b = torch.cuda.mem_get_info(idx)
                gpus[f"cuda:{idx}"] = {
                    "name": torch.cuda.get_device_name(idx),
                    "free_vram_gb": round(free_b / (1024**3), 2),
                    "total_vram_gb": round(total_b / (1024**3), 2),
                }
            return gpus
    except ImportError:
        pass
    return {
        "cuda:0": {"name": "mock-t4-engines", "free_vram_gb": 15.0, "total_vram_gb": 15.0},
        "cuda:1": {"name": "mock-t4-vlm-crew", "free_vram_gb": 10.2, "total_vram_gb": 15.0},
    }


class WorkerAPIService:
    """Nucleo HTTP/REST do Modo B independente de framework (usado por FastAPI e stdlib HTTPServer).

    Protege 100% das rotas com Authorization: Bearer <WORKER_API_TOKEN> em tempo constante.
    """

    def __init__(
        self,
        pipeline: VideoFactoryPipeline,
        *,
        api_token: str | None = None,
        tunnel: TunnelAdapter | None = None,
        run_jobs_in_background: bool = False,
        motor_queue: MotorJobQueue | None = None,
    ) -> None:
        token = api_token if api_token is not None else get_secret("WORKER_API_TOKEN", required=True)
        if not token or len(token.strip()) < 8:
            raise ValueError("WORKER_API_TOKEN invalido ou muito curto (minimo 8 caracteres).")
        self._expected_token = token.strip()
        self.pipeline = pipeline
        self.drive = pipeline.drive
        self.tunnel = tunnel or MockTunnelAdapter()
        self.run_jobs_in_background = run_jobs_in_background
        self.motor_queue = motor_queue or pipeline.motor_queue
        self._session_boot_epoch = pipeline.time_fn()
        self.shutdown_triggered = False
        self.public_url: str | None = None
        self._bg_threads: list[threading.Thread] = []

    def _get_motor_queue(self) -> MotorJobQueue:
        if self.motor_queue is None:
            self.motor_queue = self.pipeline.get_motor_queue()
        return self.motor_queue

    def publish_online(self, local_port: int = 8000) -> KaggleEndpointInfo:
        self.public_url = self.tunnel.start_tunnel(local_port)
        info = KaggleEndpointInfo(
            status="ONLINE",
            public_url=self.public_url,
            owner_id=self.pipeline.owner_id,
        )
        self.drive.publish_endpoint(info)
        return info

    def verify_bearer_header(self, auth_header: str | None) -> bool:
        if not auth_header or not auth_header.startswith("Bearer "):
            return False
        provided = auth_header[len("Bearer ") :].strip()
        return hmac.compare_digest(provided.encode("utf-8"), self._expected_token.encode("utf-8"))

    def handle_request(
        self,
        method: str,
        path: str,
        *,
        auth_header: str | None,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Roteia as 6 rotas especificadas na Secao 4 da Arquitetura Mestre."""
        if not self.verify_bearer_header(auth_header):
            return 401, {"error": "Unauthorized: Bearer WORKER_API_TOKEN ausente ou invalido."}

        clean_path = path.split("?", 1)[0].rstrip("/")

        if method == "GET" and clean_path == "/v1/health":
            elapsed = max(0.0, self.pipeline.time_fn() - self._session_boot_epoch)
            remaining = max(0.0, self.pipeline.watchdog_limit_seconds - elapsed)
            return 200, {
                "status": "OFFLINE" if self.shutdown_triggered else "ONLINE",
                "gpus": probe_gpus_health(),
                "fila_jobs": self.drive.list_pending_jobs(),
                "tempo_restante_sessao_seg": round(remaining, 1),
            }

        if method == "POST" and clean_path == "/v1/jobs":
            try:
                manifest = JobManifest.model_validate(json_body or {})
            except ValidationError as exc:
                return 422, {"error": str(exc), "details": exc.errors()}

            self.drive.write_model_atomic(
                DrivePaths.job_manifest(manifest.job_id),
                manifest,
                create_bak=True,
            )
            if self.run_jobs_in_background:
                t = threading.Thread(target=self.pipeline.run_job, args=(manifest.job_id,), daemon=True)
                self._bg_threads.append(t)
                t.start()
                return 202, {"job_id": manifest.job_id, "status": "ENFILEIRADO"}

            summary = self.pipeline.run_job(manifest.job_id)
            return 202, {
                "job_id": manifest.job_id,
                "status": summary.final_status.value,
                "video_final": summary.video_final_drive_path,
            }

        m_assets = re.fullmatch(r"/v1/jobs/([^/]+)/assets", clean_path)
        if method == "POST" and m_assets:
            job_id = m_assets.group(1)
            body = json_body or {}
            filename = str(body.get("filename") or "").strip()
            content_b64 = str(body.get("content_b64") or "").strip()
            if not filename or not content_b64:
                return 400, {"error": "Informe 'filename' e 'content_b64'."}
            try:
                raw_bytes = base64.b64decode(content_b64.encode("utf-8"))
            except Exception:
                return 400, {"error": "content_b64 invalido."}
            asset_drive_path = DrivePaths.job_asset(job_id, filename)
            self.drive.write_bytes_atomic(asset_drive_path, raw_bytes, create_bak=True)
            return 201, {"job_id": job_id, "saved_asset": asset_drive_path, "bytes": len(raw_bytes)}

        m_status = re.fullmatch(r"/v1/jobs/([^/]+)/status", clean_path)
        if method == "GET" and m_status:
            job_id = m_status.group(1)
            mem_path = DrivePaths.job_memory(job_id)
            if not self.drive.exists(mem_path):
                if self.drive.exists(DrivePaths.job_manifest(job_id)):
                    return 200, {"job_id": job_id, "status": JobStatus.RECEBIDO.value, "percentual_concluido": 0.0}
                return 404, {"error": f"Job '{job_id}' nao encontrado."}
            mem = self.drive.read_model(mem_path, JobMemory)
            total_cenas = max(1, len(mem.estados_cenas))
            done_cenas = sum(
                1
                for st in mem.estados_cenas.values()
                if st in (CenaStatus.CONCLUIDA, CenaStatus.REVISAO_HUMANA_DLQ)
            )
            pct = (
                100.0
                if mem.status in (JobStatus.CONCLUIDO, JobStatus.CONCLUIDO_COM_DLQ)
                else round((done_cenas / total_cenas) * 100.0, 1)
            )
            return 200, {
                "job_id": job_id,
                "status": mem.status.value,
                "percentual_concluido": pct,
                "estados_cenas": {k: v.value for k, v in mem.estados_cenas.items()},
                "takes_em_dlq": mem.fila_cenas.revisao_humana_dlq,
            }

        m_approve = re.fullmatch(r"/v1/jobs/([^/]+)/approve", clean_path)
        if method == "POST" and m_approve:
            job_id = m_approve.group(1)
            mem_path = DrivePaths.job_memory(job_id)
            if not self.drive.exists(mem_path):
                return 404, {"error": f"Memoria do job '{job_id}' nao encontrada."}
            mem = self.drive.read_model(mem_path, JobMemory)
            body = json_body or {}
            regenerar: list[str] = list(body.get("regenerar_cenas") or [])

            if regenerar:
                for cid in regenerar:
                    mem.keyframes_aprovados.pop(cid, None)
                    self.drive.backend.delete_file(DrivePaths.cena_keyframe(job_id, cid))
                    mem.estados_cenas[cid] = CenaStatus.TIMELINE_PRONTA
                mem.keyframes_liberados_humano = False
                mem.status = JobStatus.ONDA3_KEYFRAMES
                self.drive.write_model_atomic(mem_path, mem, create_bak=True)
                return 200, {"job_id": job_id, "acao": "REGERAR_CENAS", "cenas": regenerar}

            mem.keyframes_liberados_humano = True
            self.drive.write_model_atomic(mem_path, mem, create_bak=True)
            if not self.run_jobs_in_background:
                summary = self.pipeline.run_job(job_id)
                return 200, {"job_id": job_id, "status": summary.final_status.value}
            t = threading.Thread(target=self.pipeline.run_job, args=(job_id,), daemon=True)
            self._bg_threads.append(t)
            t.start()
            return 200, {"job_id": job_id, "status": "RETOMADO"}

        if method == "POST" and clean_path == "/v1/motor/jobs":
            queue = self._get_motor_queue()
            try:
                enq = queue.enqueue(json_body or {})
            except ValidationError as exc:
                return 422, {"error": str(exc), "details": exc.errors()}
            except ValueError as exc:
                return 409, {"error": str(exc)}
            code = 200 if enq.deduplicated else 202
            return code, {
                "job_id": enq.job.job_id,
                "agente_dono": enq.job.agente_dono,
                "tipo": enq.job.tipo.value,
                "status": enq.job.status.value,
                "posicao_fila": enq.posicao_fila,
                "deduplicated": enq.deduplicated,
                "payload_hash": enq.job.payload_hash,
            }

        m_motor_status = re.fullmatch(r"/v1/motor/jobs/([^/]+)/status", clean_path)
        if method == "GET" and m_motor_status:
            queue = self._get_motor_queue()
            job_id = m_motor_status.group(1)
            try:
                return 200, queue.get_status(job_id)
            except KeyError:
                return 404, {"error": f"Motor job '{job_id}' nao encontrado."}

        if method == "GET" and clean_path == "/v1/motor/queue":
            queue = self._get_motor_queue()
            return 200, {
                "jobs": queue.list_queue(),
                "engine_status": queue.engine_manager.get_status(),
            }

        if method == "POST" and clean_path == "/v1/motor/process-next":
            queue = self._get_motor_queue()
            res = queue.process_next()
            if res is None:
                return 200, {"processed": False, "reason": "fila_vazia"}
            return 200, {
                "processed": True,
                "job_id": res.job_id,
                "agente_dono": res.agente_dono,
                "tipo": res.tipo.value,
                "status": res.status.value,
                "output_paths": res.output_paths,
                "dlq_path": res.dlq_path,
                "erro": res.erro,
                "notified_owner": res.notified_owner,
            }

        if method == "POST" and clean_path == "/v1/system/shutdown":
            self.shutdown_triggered = True
            if self.pipeline.active_memory_mgr is not None:
                self.pipeline.active_memory_mgr.request_graceful_pause("Shutdown solicitado via POST /v1/system/shutdown")
            else:
                try:
                    self.drive.release_lock(self.pipeline.owner_id)
                except Exception:
                    pass
            self.tunnel.stop_tunnel()
            self.drive.publish_endpoint(
                KaggleEndpointInfo(status="OFFLINE", public_url=None, owner_id=self.pipeline.owner_id)
            )
            return 200, {"status": "SHUTTING_DOWN", "lock_released": True}

        return 404, {"error": f"Rota desconhecida: {method} {clean_path}"}


def create_fastapi_app(service: WorkerAPIService) -> Any:
    """Cria aplicacao FastAPI real quando instalada no Kaggle, delegando para WorkerAPIService."""
    from fastapi import FastAPI, File, Form, Header, Request, Response, UploadFile  # type: ignore[import-not-found]

    app = FastAPI(title="Fabrica Autonoma de Video - Kaggle Dual-T4 Worker", version="1.0.0")

    def _reply(code: int, payload: dict[str, Any]) -> Response:
        return Response(
            content=json.dumps(payload, ensure_ascii=False),
            status_code=code,
            media_type="application/json",
        )

    @app.get("/v1/health")
    async def health(authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("GET", "/v1/health", auth_header=authorization)
        return _reply(code, data)

    @app.post("/v1/jobs")
    async def create_job(request: Request, authorization: str | None = Header(default=None)) -> Response:
        body = await request.json()
        code, data = service.handle_request("POST", "/v1/jobs", auth_header=authorization, json_body=body)
        return _reply(code, data)

    @app.post("/v1/jobs/{job_id}/assets")
    async def upload_asset(
        job_id: str,
        file: UploadFile = File(...),
        relpath: str | None = Form(default=None),
        authorization: str | None = Header(default=None),
    ) -> Response:
        raw = await file.read()
        fname = relpath or file.filename or "uploaded_asset.bin"
        b64 = base64.b64encode(raw).decode("utf-8")
        code, data = service.handle_request(
            "POST",
            f"/v1/jobs/{job_id}/assets",
            auth_header=authorization,
            json_body={"filename": fname, "content_b64": b64},
        )
        return _reply(code, data)

    @app.get("/v1/jobs/{job_id}/status")
    async def job_status(job_id: str, authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("GET", f"/v1/jobs/{job_id}/status", auth_header=authorization)
        return _reply(code, data)

    @app.post("/v1/jobs/{job_id}/approve")
    async def approve_job(job_id: str, request: Request, authorization: str | None = Header(default=None)) -> Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        code, data = service.handle_request(
            "POST",
            f"/v1/jobs/{job_id}/approve",
            auth_header=authorization,
            json_body=body,
        )
        return _reply(code, data)

    @app.post("/v1/motor/jobs")
    async def enqueue_motor_job(request: Request, authorization: str | None = Header(default=None)) -> Response:
        body = await request.json()
        code, data = service.handle_request("POST", "/v1/motor/jobs", auth_header=authorization, json_body=body)
        return _reply(code, data)

    @app.get("/v1/motor/jobs/{job_id}/status")
    async def motor_job_status(job_id: str, authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("GET", f"/v1/motor/jobs/{job_id}/status", auth_header=authorization)
        return _reply(code, data)

    @app.get("/v1/motor/queue")
    async def motor_queue_list(authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("GET", "/v1/motor/queue", auth_header=authorization)
        return _reply(code, data)

    @app.post("/v1/motor/process-next")
    async def motor_process_next(authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("POST", "/v1/motor/process-next", auth_header=authorization)
        return _reply(code, data)

    @app.post("/v1/system/shutdown")
    async def shutdown(authorization: str | None = Header(default=None)) -> Response:
        code, data = service.handle_request("POST", "/v1/system/shutdown", auth_header=authorization)
        return _reply(code, data)

    return app


def create_stdlib_http_server(service: WorkerAPIService, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Servidor HTTP nativo (stdlib) para rodar/testar Modo SERVER mesmo sem FastAPI/uvicorn instalados."""

    class _Handler(BaseHTTPRequestHandler):
        def _dispatch(self, method: str) -> None:
            auth = self.headers.get("Authorization")
            length = int(self.headers.get("Content-Length") or "0")
            body_obj: dict[str, Any] | None = None
            if length > 0:
                raw = self.rfile.read(length)
                try:
                    body_obj = json.loads(raw.decode("utf-8"))
                except Exception:
                    body_obj = None
            code, resp = service.handle_request(method, self.path, auth_header=auth, json_body=body_obj)
            encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)


def build_default_pipeline_from_env() -> VideoFactoryPipeline:
    """Constroi pipeline lendo configuracao exclusivamente de variaveis de ambiente / Kaggle Secrets."""
    mode = (os.environ.get("MODE") or "BATCH").strip().upper()
    local_drive_dir = os.environ.get("LOCAL_DRIVE_ROOT")
    if local_drive_dir:
        backend = LocalDriveBackend(local_drive_dir)
    else:
        folder_id = get_secret("GDRIVE_ROOT_FOLDER_ID", required=True)
        assert folder_id is not None
        backend = GoogleDriveServiceAccountBackend(root_folder_id=folder_id)

    drive = DriveBus(backend)
    staging = Path(os.environ.get("FACTORY_STAGING_DIR") or tempfile.mkdtemp(prefix="video_factory_"))
    owner_id = os.environ.get("WORKER_OWNER_ID") or f"kaggle-{os.getpid()}"
    use_mock_ffmpeg = os.environ.get("USE_MOCK_ENGINES", "1") == "1"

    return VideoFactoryPipeline(
        drive=drive,
        staging_root=staging,
        owner_id=owner_id,
        ffmpeg_adapter=MockFFmpegAdapter() if use_mock_ffmpeg else None,
        notifier=HttpWebhookNotifier() if get_secret("WEBHOOK_NOTIFY_URL") else MockWebhookNotifier(),
        mode=mode,
    )


def main() -> int:
    mode = (os.environ.get("MODE") or "BATCH").strip().upper()
    pipeline = build_default_pipeline_from_env()

    if mode == "BATCH":
        target_job = os.environ.get("JOB_ID")
        pipeline.run_batch_queue(target_job_id=target_job)
        return 0

    if mode == "MOTOR_QUEUE":
        pipeline.get_motor_queue().process_all()
        return 0

    if mode == "SERVER":
        port = int(os.environ.get("PORT") or "8000")
        use_cloudflared = os.environ.get("ENABLE_CLOUDFLARED", "0") == "1"
        tunnel: TunnelAdapter = CloudflaredTunnelAdapter() if use_cloudflared else MockTunnelAdapter()
        service = WorkerAPIService(pipeline, tunnel=tunnel, run_jobs_in_background=True)
        service.publish_online(local_port=port)
        try:
            import uvicorn  # type: ignore[import-not-found]

            app = create_fastapi_app(service)
            uvicorn.run(app, host="127.0.0.1", port=port)
        except ImportError:
            httpd = create_stdlib_http_server(service, host="127.0.0.1", port=port)
            try:
                while not service.shutdown_triggered:
                    httpd.handle_request()
            finally:
                httpd.server_close()
        return 0

    raise ValueError(f"MODE invalido: {mode!r}. Use 'BATCH' ou 'SERVER'.")


if __name__ == "__main__":
    raise SystemExit(main())
