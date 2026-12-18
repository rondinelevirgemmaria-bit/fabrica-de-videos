"""Ondas Visuais com Isolamento Dual-GPU (cuda:0 = Motores | cuda:1 = Equipe Interna):

- Onda 3: Geracao de Keyframes faltantes + Contact Sheet e pausa opcional para aprovacao em 1 clique.
- Onda 4: Geracao de Video por sub-take com encadeamento do frame mais nitido (Variancia de Laplaciano),
  loop autonomo de qualidade/gerar-mais ate o orcamento de tentativas, checkpoint incremental por take
  e fallback para Dead-Letter Queue (/99_ERROS/).
- Onda 5: Lip-Sync seletivo executado exclusivamente onde precisa_lipsync == True.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import struct
from typing import Callable, Sequence
import zlib

from drive_bus import DriveBus, DrivePaths
from internal_crew import InternalCrewOrchestrator
from memory_manager import MemoryManager
from schemas import (
    AvaliacaoCritico,
    CenaSpec,
    EngineRegistryEntry,
    JobManifest,
    JobStatus,
    OrdemAcaoProdutor,
    OrdemGeracaoDiretor,
    PlanoLacunas,
    RCALog,
    SubTakePlan,
    TimelinePlan,
)
from stages import Cuda0VRAMGuard
from stages.stage_tts_clock import slice_wav_segment_ms

NotifyHook = Callable[[str, dict[str, object]], None]


# ============================================================================
# UTILITARIOS DE IMAGEM PNG E NITIDEZ POR VARIANCIA DE LAPLACIANO (2D)
# ============================================================================

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def encode_grayscale_png(pixels_2d: Sequence[Sequence[int]]) -> bytes:
    """Codifica matriz 2D grayscale (0..255) em arquivo PNG valido usando apenas stdlib (zlib/struct)."""
    height = len(pixels_2d)
    width = len(pixels_2d[0]) if height > 0 else 0
    if height == 0 or width == 0:
        raise ValueError("Matriz de pixels vazia ao codificar PNG.")

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw_rows = bytearray()
    for row in pixels_2d:
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(max(0, min(255, int(v))) for v in row)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return _PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def decode_grayscale_png(png_bytes: bytes) -> list[list[int]] | None:
    """Decodifica PNG grayscale 8-bit gerado internamente para matriz 2D de luminancia."""
    if not png_bytes.startswith(_PNG_SIGNATURE):
        return None
    offset = 8
    width = height = 0
    bit_depth = color_type = -1
    compressed = bytearray()
    while offset + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[offset : offset + 4])[0]
        ctype = png_bytes[offset + 4 : offset + 8]
        cdata = png_bytes[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if ctype == b"IHDR" and len(cdata) >= 10:
            width, height, bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            compressed.extend(cdata)
        elif ctype == b"IEND":
            break
    if width <= 0 or height <= 0 or bit_depth != 8 or color_type != 0 or not compressed:
        return None
    try:
        raw = zlib.decompress(bytes(compressed))
    except zlib.error:
        return None
    stride = width + 1
    if len(raw) < stride * height:
        return None
    grid: list[list[int]] = []
    for y in range(height):
        row_start = y * stride
        if raw[row_start] != 0:
            return None
        grid.append(list(raw[row_start + 1 : row_start + 1 + width]))
    return grid


def compute_laplacian_variance(frame_bytes: bytes) -> float:
    """Calcula a Variancia do Laplaciano 2D (medida de nitidez) usando OpenCV quando presente ou convolucao 2D pura."""
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return float(cv2.Laplacian(img, cv2.CV_64F).var())
    except ImportError:
        pass

    grid = decode_grayscale_png(frame_bytes)
    if grid is None:
        # Fallback deterministico para buffers arbitrarios em 2D (16x16)
        padded = frame_bytes if len(frame_bytes) >= 256 else (frame_bytes * ((256 // max(1, len(frame_bytes))) + 1))
        grid = [list(padded[r * 16 : (r + 1) * 16]) for r in range(16)]

    h = len(grid)
    w = len(grid[0])
    if h < 3 or w < 3:
        return 0.0

    responses: list[float] = []
    for y in range(1, h - 1):
        row_up = grid[y - 1]
        row_mid = grid[y]
        row_dn = grid[y + 1]
        for x in range(1, w - 1):
            lap = (
                float(row_up[x])
                + float(row_dn[x])
                + float(row_mid[x - 1])
                + float(row_mid[x + 1])
                - 4.0 * float(row_mid[x])
            )
            responses.append(lap)

    if not responses:
        return 0.0
    mean = sum(responses) / len(responses)
    variance = sum((val - mean) ** 2 for val in responses) / len(responses)
    return round(variance, 4)


def select_sharpest_tail_frame(frames: Sequence[bytes], *, tail_window: int = 10) -> tuple[bytes, float, int]:
    """Seleciona o frame mais nitido entre os ultimos `tail_window` (padrao 10) frames do take."""
    if not frames:
        raise ValueError("Lista de frames vazia ao extrair frame mais nitido.")
    candidates = list(frames[-tail_window:])
    offset_base = max(0, len(frames) - len(candidates))

    best_frame = candidates[0]
    best_score = -1.0
    best_idx = offset_base
    for local_i, fbytes in enumerate(candidates):
        score = compute_laplacian_variance(fbytes)
        if score > best_score:
            best_score = score
            best_frame = fbytes
            best_idx = offset_base + local_i
    return best_frame, best_score, best_idx


def make_synthetic_pattern_png(*, seed: int, sharpness_contrast: int = 180, size: int = 24) -> bytes:
    """Gera PNG grayscale sintetico com alta (bordas vivas) ou baixa (borrado) variancia de Laplaciano."""
    half = max(0, min(127, sharpness_contrast // 2))
    grid: list[list[int]] = []
    phase = seed % 5
    for y in range(size):
        row: list[int] = []
        for x in range(size):
            checker = ((x + phase) ^ (y + phase)) & 1
            val = 128 + half if checker else 128 - half
            row.append(val)
        grid.append(row)
    return encode_grayscale_png(grid)


# ============================================================================
# ADAPTERS DOS MOTORES PESADOS DA CUDA:0 (KEYFRAME, VIDEO, LIP-SYNC)
# ============================================================================


class KeyframeEngineAdapter(ABC):
    @abstractmethod
    def render_keyframe(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        largura: int,
        altura: int,
        ref_face_bytes: bytes | None = None,
    ) -> bytes:
        """Gera imagem PNG de keyframe na cuda:0."""


class ConfigurableCuda0KeyframeAdapter(KeyframeEngineAdapter):
    """Adapter real configuravel para FLUX.1-schnell FP8 ou SDXL + PuLID/IP-Adapter em cuda:0.

    TODO(T4-VALIDATION): Validar pipeline diffusers FP8/FP16 com cpu_offload desativado (isolado em cuda:0)
    usando pesos locais em /kaggle/input/video-factory-weights/.
    """

    def __init__(self, registry_entry: EngineRegistryEntry, weights_root: str) -> None:
        self.registry_entry = registry_entry
        self.weights_root = weights_root
        self._pipe: object | None = None

    def load_to_cuda0(self) -> None:
        self._pipe = {"engine_id": self.registry_entry.engine_id, "device": "cuda:0"}

    def unload_from_cuda0(self) -> None:
        self._pipe = None

    def render_keyframe(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        largura: int,
        altura: int,
        ref_face_bytes: bytes | None = None,
    ) -> bytes:
        raise NotImplementedError(
            f"TODO(T4-VALIDATION): Conectar pipeline '{self.registry_entry.engine_id}' em cuda:0."
        )


class MockKeyframeEngineAdapter(KeyframeEngineAdapter):
    """Gerador deterministico de keyframes PNG para testes sem GPU."""

    def __init__(self) -> None:
        self.loaded_on_cuda0 = False
        self.calls: list[OrdemGeracaoDiretor] = []

    def load_to_cuda0(self) -> None:
        self.loaded_on_cuda0 = True

    def unload_from_cuda0(self) -> None:
        self.loaded_on_cuda0 = False

    def render_keyframe(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        largura: int,
        altura: int,
        ref_face_bytes: bytes | None = None,
    ) -> bytes:
        self.calls.append(ordem)
        return make_synthetic_pattern_png(seed=ordem.seed, sharpness_contrast=200)


@dataclass
class GeneratedVideoTake:
    mp4_bytes: bytes
    sampled_4_frames: list[bytes]
    tail_10_frames: list[bytes]
    num_frames_rendered: int
    duracao_video_ms: int


class VideoEngineAdapter(ABC):
    @abstractmethod
    def render_video_take(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        anchor_frame_bytes: bytes | None,
        fps: int,
        largura: int,
        altura: int,
        attempt_idx: int,
    ) -> GeneratedVideoTake:
        """Gera clipe .mp4 e frames extraidos na cuda:0."""


class ConfigurableCuda0VideoAdapter(VideoEngineAdapter):
    """Adapter configuravel para LTX-Video ou Wan 2.1 quantizado em cuda:0.

    TODO(T4-VALIDATION): Validar consumo de pico (<14.5 GB VRAM em 768x448) nos pesos quantizados
    em /kaggle/input/video-factory-weights/ em uma unica placa Tesla T4 (cuda:0).
    """

    def __init__(self, registry_entry: EngineRegistryEntry, weights_root: str) -> None:
        self.registry_entry = registry_entry
        self.weights_root = weights_root
        self._pipe: object | None = None

    def load_to_cuda0(self) -> None:
        self._pipe = {"engine_id": self.registry_entry.engine_id, "device": "cuda:0"}

    def unload_from_cuda0(self) -> None:
        self._pipe = None

    def render_video_take(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        anchor_frame_bytes: bytes | None,
        fps: int,
        largura: int,
        altura: int,
        attempt_idx: int,
    ) -> GeneratedVideoTake:
        raise NotImplementedError(
            f"TODO(T4-VALIDATION): Conectar inferencia de video '{self.registry_entry.engine_id}' em cuda:0."
        )


class MockVideoEngineAdapter(VideoEngineAdapter):
    """Gerador deterministico de takes MP4 simulados e frames com nitidez controlada para testes."""

    def __init__(
        self,
        *,
        short_clip_first_attempt_takes: set[str] | None = None,
    ) -> None:
        self.short_clip_first_attempt_takes = short_clip_first_attempt_takes or set()
        self.loaded_on_cuda0 = False
        self.calls: list[dict[str, object]] = []

    def load_to_cuda0(self) -> None:
        self.loaded_on_cuda0 = True

    def unload_from_cuda0(self) -> None:
        self.loaded_on_cuda0 = False

    def render_video_take(
        self,
        *,
        ordem: OrdemGeracaoDiretor,
        anchor_frame_bytes: bytes | None,
        fps: int,
        largura: int,
        altura: int,
        attempt_idx: int,
    ) -> GeneratedVideoTake:
        self.calls.append(
            {
                "alvo_id": ordem.alvo_id,
                "attempt_idx": attempt_idx,
                "motion_strength": ordem.motion_strength,
                "seed": ordem.seed,
                "has_anchor": anchor_frame_bytes is not None,
            }
        )
        produce_short = (attempt_idx == 1) and (ordem.alvo_id in self.short_clip_first_attempt_takes)
        rendered_frames = max(1, ordem.num_frames_alvo // 2) if produce_short else ordem.num_frames_alvo
        duracao_ms = max(40, int(round((rendered_frames / float(fps)) * 1000.0)))

        sampled_4 = [
            make_synthetic_pattern_png(seed=ordem.seed + i, sharpness_contrast=160) for i in range(4)
        ]
        # Nos ultimos 10 frames, o indice 6 recebe nitidez maxima (contraste=240) para testar o extrator Laplaciano
        contrasts = [40, 60, 50, 80, 70, 90, 240, 110, 65, 55]
        tail_10 = [
            make_synthetic_pattern_png(seed=ordem.seed + 100 + idx, sharpness_contrast=c)
            for idx, c in enumerate(contrasts)
        ]
        anchor_hash = hashlib.md5(anchor_frame_bytes).hexdigest()[:8] if anchor_frame_bytes else "noanchor"
        mp4_payload = (
            f"MOCK_MP4|take={ordem.alvo_id}|attempt={attempt_idx}|frames={rendered_frames}|"
            f"ms={duracao_ms}|seed={ordem.seed}|anchor={anchor_hash}"
        ).encode("utf-8")

        return GeneratedVideoTake(
            mp4_bytes=mp4_payload,
            sampled_4_frames=sampled_4,
            tail_10_frames=tail_10,
            num_frames_rendered=rendered_frames,
            duracao_video_ms=duracao_ms,
        )


class LipSyncEngineAdapter(ABC):
    @abstractmethod
    def apply_lipsync(self, *, video_mp4_bytes: bytes, audio_slice_wav_bytes: bytes, take_id: str) -> bytes:
        """Aplica sincronia labial na regiao facial na cuda:0."""


class ConfigurableCuda0LipSyncAdapter(LipSyncEngineAdapter):
    """Adapter configuravel para LatentSync / MuseTalk / Rhubarb em cuda:0.

    TODO(T4-VALIDATION): Validar alinhamento labial com recortes WAV de 16kHz na T4.
    """

    def __init__(self, registry_entry: EngineRegistryEntry, weights_root: str) -> None:
        self.registry_entry = registry_entry
        self.weights_root = weights_root
        self._pipe: object | None = None

    def load_to_cuda0(self) -> None:
        self._pipe = {"engine_id": self.registry_entry.engine_id, "device": "cuda:0"}

    def unload_from_cuda0(self) -> None:
        self._pipe = None

    def apply_lipsync(self, *, video_mp4_bytes: bytes, audio_slice_wav_bytes: bytes, take_id: str) -> bytes:
        raise NotImplementedError(
            f"TODO(T4-VALIDATION): Conectar motor Lip-Sync '{self.registry_entry.engine_id}' em cuda:0."
        )


class MockLipSyncEngineAdapter(LipSyncEngineAdapter):
    """Simulador deterministico de Lip-Sync para validacao de acionamento seletivo."""

    def __init__(self) -> None:
        self.loaded_on_cuda0 = False
        self.processed_takes: list[str] = []

    def load_to_cuda0(self) -> None:
        self.loaded_on_cuda0 = True

    def unload_from_cuda0(self) -> None:
        self.loaded_on_cuda0 = False

    def apply_lipsync(self, *, video_mp4_bytes: bytes, audio_slice_wav_bytes: bytes, take_id: str) -> bytes:
        self.processed_takes.append(take_id)
        audio_sig = hashlib.md5(audio_slice_wav_bytes).hexdigest()[:8]
        return video_mp4_bytes + f"|LIPSYNC_OK:{audio_sig}".encode("utf-8")


# ============================================================================
# ONDA 3: KEYFRAMES + PAUSA OPCIONAL DE APROVACAO
# ============================================================================


@dataclass
class Wave3Result:
    keyframes_drive_paths: dict[str, str]
    paused_for_human_approval: bool = False
    contact_sheet_drive_path: str | None = None


def run_wave3_keyframes(
    *,
    manifest: JobManifest,
    plano_lacunas: PlanoLacunas,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    crew: InternalCrewOrchestrator,
    vram_guard: Cuda0VRAMGuard,
    keyframe_adapter: KeyframeEngineAdapter | None = None,
    notify_hook: NotifyHook | None = None,
) -> Wave3Result:
    """Executa Onda 3 (cuda:0 + cuda:1): gera apenas keyframes faltantes e valida com o Critico."""
    mem = memory_mgr.job_memory
    assert mem is not None

    cenas_by_id = {c.cena_id: c for c in manifest.cenas}
    pending_kf_ids = [
        cid
        for cid in plano_lacunas.cenas_sem_keyframe
        if not (cid in mem.keyframes_aprovados and drive.exists(DrivePaths.cena_keyframe(manifest.job_id, cid)))
    ]

    if not pending_kf_ids and not (manifest.pausar_pos_keyframes and not mem.keyframes_liberados_humano):
        return Wave3Result(keyframes_drive_paths=dict(mem.keyframes_aprovados), paused_for_human_approval=False)

    if mem.status != JobStatus.ONDA3_KEYFRAMES:
        memory_mgr.transition_status(
            JobStatus.ONDA3_KEYFRAMES,
            resumo=f"Onda 3: Gerando {len(pending_kf_ids)} keyframe(s) faltante(s).",
            proxima_onda=3,
        )

    engine = keyframe_adapter or MockKeyframeEngineAdapter()
    with vram_guard.wave_engine_scope("onda3_keyframes", engine) as active_kf:
        for cid in pending_kf_ids:
            if memory_mgr.should_pause_for_watchdog():
                memory_mgr.request_graceful_pause("Watchdog 11h15m acionado durante Onda 3 (Keyframes)")
                return Wave3Result(keyframes_drive_paths=dict(mem.keyframes_aprovados))

            cena = cenas_by_id[cid]
            ref_face_bytes: bytes | None = None
            if cena.usar_ref_personagem and cena.usar_ref_personagem in manifest.elenco:
                ref_rel = manifest.elenco[cena.usar_ref_personagem].imagem_ref_rosto
                if ref_rel:
                    ref_path = ref_rel if ref_rel.startswith("/") else DrivePaths.job_asset(manifest.job_id, ref_rel)
                    if drive.exists(ref_path):
                        ref_face_bytes = drive.read_bytes(ref_path)

            best_png: bytes | None = None
            best_score = -1.0
            best_seed = 0
            ordem_anterior: OrdemGeracaoDiretor | None = None
            feedback_anterior: AvaliacaoCritico | None = None

            for attempt in range(1, manifest.max_tentativas_take + 1):
                ordem = crew.diretor_emitir_ordem(
                    alvo_id=f"{cid}_keyframe",
                    cena=cena,
                    manifest=manifest,
                    studio_brain=memory_mgr.studio_brain,
                    compact_memory=memory_mgr.build_compact_crew_slice(),
                    tentativa_idx=attempt,
                    num_frames_alvo=1,
                    is_keyframe=True,
                    ordem_anterior=ordem_anterior,
                    feedback_critico=feedback_anterior,
                )
                png_bytes = active_kf.render_keyframe(
                    ordem=ordem,
                    largura=manifest.resolucao.largura,
                    altura=manifest.resolucao.altura,
                    ref_face_bytes=ref_face_bytes,
                )
                avaliacao = crew.critico_avaliar(
                    alvo_id=f"{cid}_keyframe",
                    sampled_frames=[png_bytes],
                    ordem_diretor=ordem,
                    manifest=manifest,
                    tentativa_idx=attempt,
                    actual_frames_count=1,
                )
                if avaliacao.nota_media > best_score:
                    best_score = avaliacao.nota_media
                    best_png = png_bytes
                    best_seed = ordem.seed

                if avaliacao.aprovado:
                    break

                memory_mgr.record_what_failed(
                    f"Keyframe {cid} reprovado na tentativa {attempt} (nota={avaliacao.nota_media:.1f})",
                    promote_to_global=avaliacao.promover_a_licao_global,
                    global_rule_text=avaliacao.licao_global_texto,
                    model_slot="keyframe",
                )
                ordem_anterior = ordem
                feedback_anterior = avaliacao

            assert best_png is not None
            kf_drive_path = DrivePaths.cena_keyframe(manifest.job_id, cid)
            drive.write_bytes_atomic(kf_drive_path, best_png, create_bak=True)
            memory_mgr.checkpoint_keyframe(
                cid,
                kf_drive_path,
                anchor_meta={"seed": best_seed, "nota_critico": best_score},
            )

    # Pausa opcional de 1 clique pos-keyframes (fora do escopo da cuda:0 ja descarregada!)
    if manifest.pausar_pos_keyframes and not mem.keyframes_liberados_humano:
        contact_path = DrivePaths.contact_sheet(manifest.job_id)
        sheet_summary = f"CONTACT_SHEET|job={manifest.job_id}|keyframes={sorted(mem.keyframes_aprovados.keys())}"
        drive.write_bytes_atomic(contact_path, sheet_summary.encode("utf-8"), create_bak=True)
        memory_mgr.transition_status(
            JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES,
            resumo="Pausa solicitada pos-keyframes: aguardando aprovacao humana em 1 clique.",
            proxima_onda=4,
        )
        if notify_hook is not None:
            notify_hook(
                "APROVACAO_KEYFRAMES",
                {"job_id": manifest.job_id, "contact_sheet": contact_path},
            )
        return Wave3Result(
            keyframes_drive_paths=dict(mem.keyframes_aprovados),
            paused_for_human_approval=True,
            contact_sheet_drive_path=contact_path,
        )

    return Wave3Result(keyframes_drive_paths=dict(mem.keyframes_aprovados), paused_for_human_approval=False)


# ============================================================================
# ONDA 4: VIDEO (CUDA:0) + EQUIPE INTERNA (CUDA:1) + LAPLACIANO + DLQ
# ============================================================================


@dataclass
class Wave4Result:
    approved_takes: dict[str, str]
    dlq_takes: list[str]
    raw_video_durations_ms: dict[str, int]
    paused_by_watchdog: bool = False


def _resolve_initial_scene_anchor(
    *,
    cena: CenaSpec,
    job_id: str,
    drive: DriveBus,
    rolling_last_frame: bytes | None,
) -> bytes | None:
    if cena.continuar_cena_anterior and rolling_last_frame is not None:
        return rolling_last_frame
    if cena.imagem_base_cena:
        asset_path = (
            cena.imagem_base_cena
            if cena.imagem_base_cena.startswith("/")
            else DrivePaths.job_asset(job_id, cena.imagem_base_cena)
        )
        if drive.exists(asset_path):
            return drive.read_bytes(asset_path)
    kf_path = DrivePaths.cena_keyframe(job_id, cena.cena_id)
    if drive.exists(kf_path):
        return drive.read_bytes(kf_path)
    return rolling_last_frame


def run_wave4_video_generation(
    *,
    manifest: JobManifest,
    timeline: TimelinePlan,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    crew: InternalCrewOrchestrator,
    vram_guard: Cuda0VRAMGuard,
    video_adapter: VideoEngineAdapter | None = None,
) -> Wave4Result:
    """Executa Onda 4 com encadeamento Laplaciano, loop autonomo de retry/gerar-mais, checkpoint e DLQ."""
    mem = memory_mgr.job_memory
    assert mem is not None
    if mem.status != JobStatus.ONDA4_VIDEO:
        memory_mgr.transition_status(
            JobStatus.ONDA4_VIDEO,
            resumo="Onda 4: Renderizando takes de video com avaliacao da equipe interna.",
            proxima_onda=4,
        )

    cenas_by_id = {c.cena_id: c for c in manifest.cenas}
    dlq_takes: list[str] = []
    raw_durations: dict[str, int] = {}

    # Hidrata ultimo frame salvo na sessao anterior (Lazy Pull) caso esteja retomando
    rolling_last_frame: bytes | None = None
    if memory_mgr.context and memory_mgr.context.local_last_frame_path and memory_mgr.context.local_last_frame_path.is_file():
        rolling_last_frame = memory_mgr.context.local_last_frame_path.read_bytes()
    elif mem.ponteiro_retomada.arquivo_ultimo_frame_drive and drive.exists(mem.ponteiro_retomada.arquivo_ultimo_frame_drive):
        rolling_last_frame = drive.read_bytes(mem.ponteiro_retomada.arquivo_ultimo_frame_drive)

    engine = video_adapter or MockVideoEngineAdapter()

    with vram_guard.wave_engine_scope("onda4_video", engine) as active_video:
        for scene_idx, cena_plan in enumerate(timeline.cenas):
            cena = cenas_by_id[cena_plan.cena_id]
            next_scene_id = timeline.cenas[scene_idx + 1].cena_id if (scene_idx + 1) < len(timeline.cenas) else None

            # Se a cena inteira ja foi concluida em sessao anterior, carrega apenas o ultimo frame dela se existir
            if cena.cena_id in mem.fila_cenas.concluidas or cena.cena_id in mem.fila_cenas.revisao_humana_dlq:
                last_sub = cena_plan.takes[-1]
                last_frame_drive = DrivePaths.take_last_frame(manifest.job_id, last_sub.take_id)
                if drive.exists(last_frame_drive):
                    rolling_last_frame = drive.read_bytes(last_frame_drive)
                raw_durations.update({t.take_id: t.duracao_ms for t in cena_plan.takes})
                if cena.cena_id in mem.fila_cenas.revisao_humana_dlq:
                    for t in cena_plan.takes:
                        if drive.exists(DrivePaths.dlq_rca_log(manifest.job_id, t.take_id)):
                            dlq_takes.append(t.take_id)
                continue

            scene_had_dlq = False
            scene_anchor = _resolve_initial_scene_anchor(
                cena=cena,
                job_id=manifest.job_id,
                drive=drive,
                rolling_last_frame=rolling_last_frame,
            )

            for sub_idx, sub_take in enumerate(cena_plan.takes):
                if memory_mgr.should_pause_for_watchdog():
                    memory_mgr.request_graceful_pause("Watchdog 11h15m acionado entre takes na Onda 4")
                    return Wave4Result(
                        approved_takes=dict(mem.takes_aprovados),
                        dlq_takes=dlq_takes,
                        raw_video_durations_ms=raw_durations,
                        paused_by_watchdog=True,
                    )

                elapsed_gpu_min = memory_mgr.elapsed_session_seconds() / 60.0
                mem.gpu_minutos_consumidos = round(elapsed_gpu_min, 3)
                if elapsed_gpu_min >= manifest.max_gpu_minutes:
                    memory_mgr.request_graceful_pause(
                        f"Teto max_gpu_minutes ({manifest.max_gpu_minutes} min) atingido"
                    )
                    return Wave4Result(
                        approved_takes=dict(mem.takes_aprovados),
                        dlq_takes=dlq_takes,
                        raw_video_durations_ms=raw_durations,
                        paused_by_watchdog=True,
                    )

                take_drive_path = DrivePaths.take_video(manifest.job_id, sub_take.take_id)
                last_frame_drive_path = DrivePaths.take_last_frame(manifest.job_id, sub_take.take_id)

                # Idempotencia por take: nao refaz sub-take ja aprovado no Drive
                if sub_take.take_id in mem.takes_aprovados and drive.exists(take_drive_path):
                    raw_durations[sub_take.take_id] = sub_take.duracao_ms
                    if drive.exists(last_frame_drive_path):
                        scene_anchor = drive.read_bytes(last_frame_drive_path)
                        rolling_last_frame = scene_anchor
                    continue

                anchor_sharpness = compute_laplacian_variance(scene_anchor) if scene_anchor else 0.0
                novo_estado_visual = crew.continuidade_atualizar_quadro(
                    cena=cena,
                    take_id=sub_take.take_id,
                    frame_bytes=scene_anchor,
                    sharpness_score=anchor_sharpness,
                    estado_atual=mem.estado_visual_atual,
                    manifest=manifest,
                )
                mem.estado_visual_atual = novo_estado_visual

                best_clip: GeneratedVideoTake | None = None
                best_eval: AvaliacaoCritico | None = None
                best_attempt_idx = 1
                failure_history: list[str] = []
                ordem_anterior: OrdemGeracaoDiretor | None = None
                avaliacao_anterior: AvaliacaoCritico | None = None
                approved_on_attempt: int | None = None

                for attempt in range(1, manifest.max_tentativas_take + 1):
                    # 1. Produtor autoriza turno inicial
                    if attempt == 1:
                        crew.produtor_decidir_turno(
                            alvo_id=sub_take.take_id,
                            tentativa_atual=0,
                            max_tentativas=manifest.max_tentativas_take,
                            ultima_avaliacao=None,
                        )

                    # 2. Diretor Tecnico emite ordem cirurgica
                    ordem = crew.diretor_emitir_ordem(
                        alvo_id=sub_take.take_id,
                        cena=cena,
                        manifest=manifest,
                        studio_brain=memory_mgr.studio_brain,
                        compact_memory=memory_mgr.build_compact_crew_slice(),
                        tentativa_idx=attempt,
                        num_frames_alvo=sub_take.num_frames,
                        is_keyframe=False,
                        ordem_anterior=ordem_anterior,
                        feedback_critico=avaliacao_anterior,
                    )

                    # 3. Motor na cuda:0 renderiza take
                    generated = active_video.render_video_take(
                        ordem=ordem,
                        anchor_frame_bytes=scene_anchor,
                        fps=manifest.resolucao.fps,
                        largura=manifest.resolucao.largura,
                        altura=manifest.resolucao.altura,
                        attempt_idx=attempt,
                    )

                    # 4. Critico Visual na cuda:1 avalia 4 frames equidistantes + contagem de frames
                    avaliacao = crew.critico_avaliar(
                        alvo_id=sub_take.take_id,
                        sampled_frames=generated.sampled_4_frames,
                        ordem_diretor=ordem,
                        manifest=manifest,
                        tentativa_idx=attempt,
                        actual_frames_count=generated.num_frames_rendered,
                    )

                    if best_eval is None or avaliacao.nota_media > best_eval.nota_media:
                        best_eval = avaliacao
                        best_clip = generated
                        best_attempt_idx = attempt

                    # 5. Produtor decide proximo passo deterministico
                    decisao = crew.produtor_decidir_turno(
                        alvo_id=sub_take.take_id,
                        tentativa_atual=attempt,
                        max_tentativas=manifest.max_tentativas_take,
                        ultima_avaliacao=avaliacao,
                    )

                    if decisao.acao == OrdemAcaoProdutor.AVANCAR and avaliacao.aprovado:
                        approved_on_attempt = attempt
                        best_clip = generated
                        best_eval = avaliacao
                        break

                    motivo_falha = (
                        f"tentativa {attempt}: nota={avaliacao.nota_media:.1f}, fisica={avaliacao.score_fisica:.1f}, "
                        f"curto={avaliacao.falta_conteudo_ou_curto}, falhas={avaliacao.o_que_falhou}"
                    )
                    failure_history.append(motivo_falha)
                    memory_mgr.record_what_failed(
                        f"{sub_take.take_id} -> {motivo_falha}",
                        promote_to_global=avaliacao.promover_a_licao_global,
                        global_rule_text=avaliacao.licao_global_texto,
                        model_slot="video",
                    )

                    if decisao.acao == OrdemAcaoProdutor.DLQ:
                        break

                    ordem_anterior = ordem
                    avaliacao_anterior = avaliacao

                assert best_clip is not None and best_eval is not None
                sharpest_frame, sharpest_var, _ = select_sharpest_tail_frame(best_clip.tail_10_frames, tail_window=10)
                novo_estado_visual.nitidez_laplaciano_frame_ancora = sharpest_var

                is_last_sub_in_scene = (sub_idx + 1) == len(cena_plan.takes)
                ptr_next_scene = next_scene_id if is_last_sub_in_scene else cena.cena_id
                ptr_next_take = 1 if is_last_sub_in_scene else (sub_take.take_idx + 1)

                if approved_on_attempt is None:
                    # Aciona Dead-Letter Queue (/99_ERROS/) preservando a melhor tentativa para manter a edicao integra
                    scene_had_dlq = True
                    dlq_takes.append(sub_take.take_id)
                    dlq_mp4_path = DrivePaths.dlq_best_take(manifest.job_id, sub_take.take_id)
                    drive.write_bytes_atomic(dlq_mp4_path, best_clip.mp4_bytes, create_bak=True)
                    drive.write_bytes_atomic(
                        DrivePaths.dlq_legacy_best_take(manifest.job_id),
                        best_clip.mp4_bytes,
                        create_bak=True,
                    )
                    rca = RCALog(
                        job_id=manifest.job_id,
                        cena_id=cena.cena_id,
                        take_id=sub_take.take_id,
                        total_tentativas=manifest.max_tentativas_take,
                        melhor_tentativa_idx=best_attempt_idx,
                        melhor_nota_media=best_eval.nota_media,
                        arquivo_melhor_tentativa_drive=dlq_mp4_path,
                        historico_falhas=failure_history,
                    )
                    drive.write_model_atomic(
                        DrivePaths.dlq_rca_log(manifest.job_id, sub_take.take_id),
                        rca,
                        create_bak=True,
                    )
                    drive.write_model_atomic(
                        DrivePaths.dlq_rca_log(manifest.job_id),
                        rca,
                        create_bak=True,
                    )
                    tentativas_gastas = manifest.max_tentativas_take
                    nota_sucesso = None
                else:
                    tentativas_gastas = approved_on_attempt
                    nota_sucesso = (
                        f"{sub_take.take_id} aprovado na tentativa {approved_on_attempt} "
                        f"(nota={best_eval.nota_media:.1f}, nitidez_lap={sharpest_var:.1f})"
                    )

                # Salva take (ou fallback integro) e ultimo frame mais nitido no Drive + checkpoint atomico
                drive.write_bytes_atomic(take_drive_path, best_clip.mp4_bytes, create_bak=True)
                drive.write_bytes_atomic(last_frame_drive_path, sharpest_frame, create_bak=True)
                raw_durations[sub_take.take_id] = best_clip.duracao_video_ms

                memory_mgr.checkpoint_take_approved(
                    cena_id=cena.cena_id,
                    take_id=sub_take.take_id,
                    drive_take_path=take_drive_path,
                    drive_last_frame_path=last_frame_drive_path,
                    tentativas_usadas=tentativas_gastas,
                    proxima_cena=ptr_next_scene,
                    proximo_take=ptr_next_take,
                    estado_visual=novo_estado_visual,
                    sucesso_nota=nota_sucesso,
                )

                scene_anchor = sharpest_frame
                rolling_last_frame = sharpest_frame

            memory_mgr.checkpoint_scene_completed(
                cena.cena_id,
                via_dlq=scene_had_dlq,
                proxima_cena=next_scene_id,
            )

    return Wave4Result(
        approved_takes=dict(mem.takes_aprovados),
        dlq_takes=dlq_takes,
        raw_video_durations_ms=raw_durations,
        paused_by_watchdog=False,
    )


# ============================================================================
# ONDA 5: LIP-SYNC SELETIVO (SOMENTE PRECISA_LIPSYNC == TRUE)
# ============================================================================


def run_wave5_selective_lipsync(
    *,
    manifest: JobManifest,
    timeline: TimelinePlan,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    vram_guard: Cuda0VRAMGuard,
    lipsync_adapter: LipSyncEngineAdapter | None = None,
) -> list[str]:
    """Executa Onda 5 na cuda:0 estritamente nos sub-takes marcados com precisa_lipsync=True."""
    mem = memory_mgr.job_memory
    assert mem is not None

    eligible_takes: list[ tuple[str, SubTakePlan] ] = []
    for cena_plan in timeline.cenas:
        if not cena_plan.arquivo_audio_drive:
            continue
        for sub in cena_plan.takes:
            if sub.precisa_lipsync and sub.take_id not in mem.takes_lipsync_aplicado:
                eligible_takes.append((cena_plan.arquivo_audio_drive, sub))

    if not eligible_takes:
        return list(mem.takes_lipsync_aplicado)

    if mem.status != JobStatus.ONDA5_LIPSYNC:
        memory_mgr.transition_status(
            JobStatus.ONDA5_LIPSYNC,
            resumo=f"Onda 5: Aplicando Lip-Sync seletivo em {len(eligible_takes)} sub-take(s).",
            proxima_onda=5,
        )

    engine = lipsync_adapter or MockLipSyncEngineAdapter()
    applied: list[str] = list(mem.takes_lipsync_aplicado)

    with vram_guard.wave_engine_scope("onda5_lipsync", engine) as active_ls:
        audio_cache: dict[str, bytes] = {}
        for audio_drive_path, sub in eligible_takes:
            if memory_mgr.should_pause_for_watchdog():
                memory_mgr.request_graceful_pause("Watchdog 11h15m acionado durante Onda 5 (Lip-Sync)")
                return applied

            if audio_drive_path not in audio_cache:
                audio_cache[audio_drive_path] = drive.read_bytes(audio_drive_path)
            wav_slice = slice_wav_segment_ms(audio_cache[audio_drive_path], sub.inicio_ms, sub.fim_ms)

            take_drive_path = DrivePaths.take_video(manifest.job_id, sub.take_id)
            video_bytes = drive.read_bytes(take_drive_path)
            synced_mp4 = active_ls.apply_lipsync(
                video_mp4_bytes=video_bytes,
                audio_slice_wav_bytes=wav_slice,
                take_id=sub.take_id,
            )
            drive.write_bytes_atomic(take_drive_path, synced_mp4, create_bak=True)
            memory_mgr.checkpoint_lipsync_applied(sub.take_id, take_drive_path)
            applied.append(sub.take_id)

    return applied
