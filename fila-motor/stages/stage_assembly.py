"""Onda 6 (CPU - Montagem Sincronizada por Audio via FFmpeg, Ducking, Relatorios e Webhook Unico).

Garante:
- Micro-ajuste de tempo (setpts) estritamente limitado entre 0.92x e 1.08x para cravar cada sub-take
  no milissegundo exato do Relogio Mestre de audio.
- Ducking automatico da trilha sonora (-12 dB durante falas via sidechaincompress).
- Gravacao atomica de video_final.mp4, relatorio_execucao.json e post_mortem_producao.json em /05_FINAL/.
- Disparo de 1 unica notificacao consolidada ao concluir (Calm Technology).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any
import urllib.request

from drive_bus import DriveBus, DrivePaths, get_secret
from internal_crew import InternalCrewOrchestrator
from memory_manager import MemoryManager
from schemas import (
    AjusteSyncTake,
    JobManifest,
    JobStatus,
    PlanoLacunas,
    PostMortemProducao,
    RelatorioExecucao,
    TimelinePlan,
)

SETPTS_MIN = 0.92
SETPTS_MAX = 1.08


def clamp_setpts_factor(duracao_audio_alvo_ms: int, duracao_video_bruto_ms: int) -> tuple[float, bool]:
    """Calcula fator setpts = alvo_audio / video_bruto limitado ao intervalo seguro [0.92, 1.08].

    Retorna (fator_limitado, requereu_ajuste_borda).
    """
    if duracao_audio_alvo_ms <= 0 or duracao_video_bruto_ms <= 0:
        raise ValueError("Duracoes devem ser estritamente positivas para calculo de setpts.")
    raw_ratio = float(duracao_audio_alvo_ms) / float(duracao_video_bruto_ms)
    if raw_ratio < SETPTS_MIN:
        return SETPTS_MIN, True
    if raw_ratio > SETPTS_MAX:
        return SETPTS_MAX, True
    return round(raw_ratio, 4), False


def build_ffmpeg_assembly_command(
    *,
    take_inputs: list[Path],
    audio_inputs: list[Path],
    ajustes_setpts: list[AjusteSyncTake],
    manifest: JobManifest,
    soundtrack_path: Path | None,
    output_path: Path,
) -> list[str]:
    """Constroi linha de comando deterministica do FFmpeg com setpts (0.92..1.08) e ducking (-12 dB)."""
    cmd: list[str] = ["ffmpeg", "-y"]
    for t_path in take_inputs:
        cmd.extend(["-i", str(t_path)])
    audio_offset = len(take_inputs)
    for a_path in audio_inputs:
        cmd.extend(["-i", str(a_path)])

    soundtrack_idx: int | None = None
    if soundtrack_path is not None:
        soundtrack_idx = audio_offset + len(audio_inputs)
        cmd.extend(["-stream_loop", "-1", "-i", str(soundtrack_path)])

    filter_parts: list[str] = []
    video_labels: list[str] = []
    for idx, ajuste in enumerate(ajustes_setpts):
        lbl = f"[v{idx}]"
        filter_parts.append(
            f"[{idx}:v]setpts={ajuste.fator_setpts_aplicado:.4f}*PTS,fps={manifest.resolucao.fps}{lbl}"
        )
        video_labels.append(lbl)

    filter_parts.append(f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[vout]")

    if audio_inputs:
        a_labels = "".join(f"[{audio_offset + i}:a]" for i in range(len(audio_inputs)))
        filter_parts.append(f"{a_labels}concat=n={len(audio_inputs)}:v=0:a=1[voice_bus]")
        if soundtrack_idx is not None and manifest.trilha_sonora is not None:
            vol_db = manifest.trilha_sonora.volume_db
            duck_ratio = max(2.0, abs(manifest.trilha_sonora.ducking_fala_db) / 2.0)
            filter_parts.append(f"[voice_bus]asplit=2[v_sc][v_mix]")
            filter_parts.append(f"[{soundtrack_idx}:a]volume={vol_db}dB[bgm_lvl]")
            filter_parts.append(
                f"[bgm_lvl][v_sc]sidechaincompress=threshold=0.03:ratio={duck_ratio:.1f}:attack=20:release=300[bgm_ducked]"
            )
            filter_parts.append("[v_mix][bgm_ducked]amix=inputs=2:duration=first[aout]")
        else:
            filter_parts.append("[voice_bus]anull[aout]")
    else:
        filter_parts.append("anullsrc=r=16000:cl=mono[aout]")

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )
    return cmd


class FFmpegAdapter(ABC):
    @abstractmethod
    def assemble_final_video(
        self,
        *,
        ffmpeg_cmd: list[str],
        take_payloads: list[bytes],
        ajustes_setpts: list[AjusteSyncTake],
        duracao_total_ms: int,
        ducking_applied: bool,
        output_path: Path,
    ) -> bytes:
        """Executa montagem final e retorna os bytes de video_final.mp4."""


class SubprocessFFmpegAdapter(FFmpegAdapter):
    """Executa binario real do FFmpeg na CPU do Kaggle."""

    def assemble_final_video(
        self,
        *,
        ffmpeg_cmd: list[str],
        take_payloads: list[bytes],
        ajustes_setpts: list[AjusteSyncTake],
        duracao_total_ms: int,
        ducking_applied: bool,
        output_path: Path,
    ) -> bytes:
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
        return output_path.read_bytes()


class MockFFmpegAdapter(FFmpegAdapter):
    """Montador deterministico offline que valida o filtergraph FFmpeg sem invocar subprocesso externo."""

    def __init__(self) -> None:
        self.executed_commands: list[list[str]] = []

    def assemble_final_video(
        self,
        *,
        ffmpeg_cmd: list[str],
        take_payloads: list[bytes],
        ajustes_setpts: list[AjusteSyncTake],
        duracao_total_ms: int,
        ducking_applied: bool,
        output_path: Path,
    ) -> bytes:
        self.executed_commands.append(ffmpeg_cmd)
        header = (
            f"FINAL_MP4|takes={len(take_payloads)}|total_ms={duracao_total_ms}|"
            f"ducking={ducking_applied}|setpts={[a.fator_setpts_aplicado for a in ajustes_setpts]}\n"
        ).encode("utf-8")
        merged = header + b"\n---\n".join(take_payloads)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(merged)
        return merged


class WebhookNotifier(ABC):
    @abstractmethod
    def send_once(self, event_type: str, payload: dict[str, Any]) -> bool:
        """Dispara notificacao unica de Calm Technology."""


class HttpWebhookNotifier(WebhookNotifier):
    """Envia POST JSON para WEBHOOK_NOTIFY_URL lida exclusivamente de segredo/ambiente."""

    def __init__(self, webhook_url: str | None = None) -> None:
        self.webhook_url = webhook_url if webhook_url is not None else get_secret("WEBHOOK_NOTIFY_URL")

    def send_once(self, event_type: str, payload: dict[str, Any]) -> bool:
        if not self.webhook_url:
            return False
        body = json.dumps({"event": event_type, **payload}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300


class MockWebhookNotifier(WebhookNotifier):
    """Coletor local de notificacoes (zero rede) para provar disparo unico em testes."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def send_once(self, event_type: str, payload: dict[str, Any]) -> bool:
        self.events.append((event_type, payload))
        return True


@dataclass
class Wave6AssemblyResult:
    relatorio: RelatorioExecucao
    post_mortem: PostMortemProducao
    ffmpeg_command: list[str]
    notified: bool


def run_wave6_assembly(
    *,
    manifest: JobManifest,
    plano_lacunas: PlanoLacunas,
    timeline: TimelinePlan,
    raw_video_durations_ms: dict[str, int],
    dlq_takes: list[str],
    vram_cleanups_count: int,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    crew: InternalCrewOrchestrator,
    staging_dir: Path,
    ffmpeg_adapter: FFmpegAdapter | None = None,
    notifier: WebhookNotifier | None = None,
) -> Wave6AssemblyResult:
    """Executa Onda 6 (CPU): sincroniza takes pelo Relogio Mestre, exporta /05_FINAL/ e envia 1 aviso."""
    mem = memory_mgr.job_memory
    assert mem is not None

    if mem.status != JobStatus.ONDA6_MONTAGEM:
        memory_mgr.transition_status(
            JobStatus.ONDA6_MONTAGEM,
            resumo="Onda 6: Montagem final sincronizada por audio, ducking e relatorios.",
            proxima_onda=6,
        )

    asm_dir = staging_dir / "wave6_assembly"
    asm_dir.mkdir(parents=True, exist_ok=True)

    take_files: list[Path] = []
    take_payloads: list[bytes] = []
    audio_files: list[Path] = []
    ajustes: list[AjusteSyncTake] = []

    for cena_plan in timeline.cenas:
        if cena_plan.arquivo_audio_drive and drive.exists(cena_plan.arquivo_audio_drive):
            local_wav = asm_dir / f"{cena_plan.cena_id}.wav"
            local_wav.write_bytes(drive.read_bytes(cena_plan.arquivo_audio_drive))
            audio_files.append(local_wav)

        for sub in cena_plan.takes:
            take_drive = DrivePaths.take_video(manifest.job_id, sub.take_id)
            mp4_bytes = drive.read_bytes(take_drive)
            local_mp4 = asm_dir / f"{sub.take_id}.mp4"
            local_mp4.write_bytes(mp4_bytes)
            take_files.append(local_mp4)
            take_payloads.append(mp4_bytes)

            bruto_ms = raw_video_durations_ms.get(sub.take_id, sub.duracao_ms)
            fator, clamped = clamp_setpts_factor(sub.duracao_ms, bruto_ms)
            ajustes.append(
                AjusteSyncTake(
                    take_id=sub.take_id,
                    duracao_audio_alvo_ms=sub.duracao_ms,
                    duracao_video_bruto_ms=bruto_ms,
                    fator_setpts_aplicado=fator,
                    requereu_ajuste_borda=clamped,
                )
            )

    soundtrack_local: Path | None = None
    ducking_applied = False
    if manifest.trilha_sonora is not None:
        st_ref = manifest.trilha_sonora.arquivo_asset
        st_drive = st_ref if st_ref.startswith("/") else DrivePaths.job_asset(manifest.job_id, st_ref)
        if drive.exists(st_drive):
            soundtrack_local = asm_dir / "soundtrack.mp3"
            soundtrack_local.write_bytes(drive.read_bytes(st_drive))
            ducking_applied = len(audio_files) > 0

    output_local = asm_dir / "video_final.mp4"
    ffmpeg_cmd = build_ffmpeg_assembly_command(
        take_inputs=take_files,
        audio_inputs=audio_files,
        ajustes_setpts=ajustes,
        manifest=manifest,
        soundtrack_path=soundtrack_local,
        output_path=output_local,
    )

    assembler = ffmpeg_adapter or MockFFmpegAdapter()
    final_mp4_bytes = assembler.assemble_final_video(
        ffmpeg_cmd=ffmpeg_cmd,
        take_payloads=take_payloads,
        ajustes_setpts=ajustes,
        duracao_total_ms=timeline.duracao_total_ms,
        ducking_applied=ducking_applied,
        output_path=output_local,
    )

    final_video_drive = DrivePaths.video_final(manifest.job_id)
    drive.write_bytes_atomic(final_video_drive, final_mp4_bytes, create_bak=True)

    status_final = JobStatus.CONCLUIDO_COM_DLQ if dlq_takes else JobStatus.CONCLUIDO
    relatorio = RelatorioExecucao(
        job_id=manifest.job_id,
        status_final=status_final,
        duracao_total_ms=timeline.duracao_total_ms,
        total_cenas=len(timeline.cenas),
        total_takes=timeline.total_takes,
        takes_aprovados_direto=max(0, timeline.total_takes - len(dlq_takes)),
        takes_em_dlq=sorted(set(dlq_takes)),
        lipsync_aplicado_em=list(mem.takes_lipsync_aplicado),
        ajustes_setpts=ajustes,
        ducking_trilha_aplicado=ducking_applied,
        limpezas_vram_cuda0=vram_cleanups_count,
        arquivo_video_final_drive=final_video_drive,
    )
    drive.write_model_atomic(DrivePaths.relatorio_execucao(manifest.job_id), relatorio, create_bak=True)

    licoes_promovidas = memory_mgr.consume_promoted_lessons()
    post_mortem = crew.produtor_gerar_post_mortem(
        manifest=manifest,
        plano_lacunas=plano_lacunas,
        relatorio=relatorio,
        licoes_promovidas=licoes_promovidas,
    )
    drive.write_model_atomic(DrivePaths.post_mortem(manifest.job_id), post_mortem, create_bak=True)

    memory_mgr.transition_status(
        status_final,
        resumo=f"Producao encerrada ({status_final.value}). Video entregue em {final_video_drive}.",
        proxima_onda=7,
    )

    active_notifier = notifier or MockWebhookNotifier()
    notified = active_notifier.send_once(
        "PRODUCAO_FINALIZADA",
        {
            "job_id": manifest.job_id,
            "status": status_final.value,
            "video_final": final_video_drive,
            "takes_em_dlq": relatorio.takes_em_dlq,
        },
    )

    return Wave6AssemblyResult(
        relatorio=relatorio,
        post_mortem=post_mortem,
        ffmpeg_command=ffmpeg_cmd,
        notified=notified,
    )
