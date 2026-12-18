"""Onda 1 (Sintese de Vozes + Normalizacao -14 LUFS) e Onda 2 (Relogio Mestre de Audio).

Principio central: O audio nasce primeiro e governa matematicamente a linha do tempo.
A duracao real em milissegundos de cada .wav define quantos sub-takes e quantos frames
serao gerados na Onda 4.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import array
import io
import math
from pathlib import Path
import subprocess
import tempfile
import wave

from drive_bus import DriveBus, DrivePaths
from memory_manager import MemoryManager
from schemas import (
    CenaSpec,
    CenaTimeline,
    EngineRegistryEntry,
    JobManifest,
    JobStatus,
    SubTakePlan,
    TimelinePlan,
    build_take_idempotency_key,
)
from stages import Cuda0VRAMGuard


class SilentAudioError(RuntimeError):
    """Disparado quando o TTS produz silencio total ou arquivo corrompido."""


def measure_wav_rms_dbfs(wav_bytes: bytes) -> float:
    """Mede nivel RMS aproximado em dBFS (proxy deterministico de LUFS em PCM 16-bit)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise SilentAudioError("Formato WAV esperado em PCM 16-bit (sampwidth=2).")
        nframes = wf.getnframes()
        if nframes == 0:
            return -120.0
        raw = wf.readframes(nframes)
    samples = array.array("h")
    samples.frombytes(raw)
    if not samples:
        return -120.0
    sum_sq = sum(float(s) * float(s) for s in samples)
    rms = math.sqrt(sum_sq / len(samples))
    if rms < 1.0:
        return -120.0
    return 20.0 * math.log10(rms / 32767.0)


def normalize_wav_to_target_lufs(wav_bytes: bytes, target_lufs: float = -14.0) -> bytes:
    """Normaliza PCM 16-bit para -14 LUFS equivalentes com limiter anti-clipping e valida ausencia de silencio."""
    current_db = measure_wav_rms_dbfs(wav_bytes)
    if current_db <= -90.0:
        raise SilentAudioError(f"Audio sintetizado contem silencio total (nivel={current_db:.1f} dBFS).")

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        params = wf.getparams()
        raw = wf.readframes(wf.getnframes())

    samples = array.array("h")
    samples.frombytes(raw)

    gain_db = target_lufs - current_db
    gain = 10.0 ** (gain_db / 20.0)
    out_samples = array.array(
        "h",
        (max(-32767, min(32767, int(round(s * gain)))) for s in samples),
    )

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf_out:
        wf_out.setparams(params)
        wf_out.writeframes(out_samples.tobytes())
    return buf.getvalue()


def slice_wav_segment_ms(wav_bytes: bytes, inicio_ms: int, fim_ms: int) -> bytes:
    """Recorta segmento exato [inicio_ms, fim_ms] de um arquivo WAV PCM para o Lip-Sync da Onda 5."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        rate = wf.getframerate()
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()

        start_frame = max(0, min(total_frames, int(round((inicio_ms / 1000.0) * rate))))
        end_frame = max(start_frame + 1, min(total_frames, int(round((fim_ms / 1000.0) * rate))))
        wf.setpos(start_frame)
        raw_slice = wf.readframes(end_frame - start_frame)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(nchannels)
        out.setsampwidth(sampwidth)
        out.setframerate(rate)
        out.writeframes(raw_slice)
    return buf.getvalue()


class TTSAdapter(ABC):
    """Contrato para motores de sintese de voz executados na cuda:0."""

    @abstractmethod
    def synthesize_wav(
        self,
        *,
        texto: str,
        voz_ref: str | None,
        emocao: str | None,
        attempt: int = 1,
    ) -> bytes:
        """Sintetiza texto em bytes WAV mono/stereo PCM 16-bit."""


class ConfigurableCuda0TTSAdapter(TTSAdapter):
    """Adapter configuravel para motor TTS (Qwen3-TTS ou Chatterbox) em cuda:0 no Kaggle.

    TODO(T4-VALIDATION): Validar carregamento offline dos pesos em /kaggle/input/video-factory-weights/
    e latencia de clonagem zero-shot na GPU T4 (cuda:0).
    """

    def __init__(self, registry_entry: EngineRegistryEntry, weights_root: str) -> None:
        self.registry_entry = registry_entry
        self.weights_root = weights_root
        self._pipe: object | None = None

    def load_to_cuda0(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("PyTorch ausente fora do Kaggle; utilize MockTTSAdapter nos testes.") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("GPU cuda:0 indisponivel para ConfigurableCuda0TTSAdapter.")
        self._pipe = {"engine_id": self.registry_entry.engine_id, "device": "cuda:0"}

    def unload_from_cuda0(self) -> None:
        self._pipe = None

    def synthesize_wav(
        self,
        *,
        texto: str,
        voz_ref: str | None,
        emocao: str | None,
        attempt: int = 1,
    ) -> bytes:
        raise NotImplementedError(
            f"TODO(T4-VALIDATION): Conectar inferencia real de '{self.registry_entry.engine_id}' em cuda:0."
        )


class MockTTSAdapter(TTSAdapter):
    """Motor TTS deterministico (sem GPU) que sintetiza onda senoidal modulada em WAV PCM 16-bit valido."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        seconds_per_word: float = 0.45,
        min_duration_sec: float = 1.2,
        fixed_durations_by_text: dict[str, float] | None = None,
        fail_silent_first_attempt_for: set[str] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.seconds_per_word = seconds_per_word
        self.min_duration_sec = min_duration_sec
        self.fixed_durations_by_text = fixed_durations_by_text or {}
        self.fail_silent_first_attempt_for = fail_silent_first_attempt_for or set()
        self.loaded_on_cuda0 = False
        self.calls: list[dict[str, object]] = []

    def load_to_cuda0(self) -> None:
        self.loaded_on_cuda0 = True

    def unload_from_cuda0(self) -> None:
        self.loaded_on_cuda0 = False

    def synthesize_wav(
        self,
        *,
        texto: str,
        voz_ref: str | None,
        emocao: str | None,
        attempt: int = 1,
    ) -> bytes:
        self.calls.append({"texto": texto, "voz_ref": voz_ref, "emocao": emocao, "attempt": attempt})
        if texto in self.fixed_durations_by_text:
            duration_sec = self.fixed_durations_by_text[texto]
        else:
            words = [w for w in texto.strip().split() if w]
            duration_sec = max(self.min_duration_sec, round(len(words) * self.seconds_per_word, 3))

        num_samples = max(1, int(round(duration_sec * self.sample_rate)))
        produce_silence = (attempt == 1) and (texto in self.fail_silent_first_attempt_for)

        if produce_silence:
            samples = array.array("h", [0] * num_samples)
        else:
            freq_hz = 220.0 + (len(texto) % 90)
            amplitude = 5200.0
            two_pi_f = 2.0 * math.pi * freq_hz / self.sample_rate
            samples = array.array(
                "h",
                (int(amplitude * math.sin(two_pi_f * i)) for i in range(num_samples)),
            )

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(samples.tobytes())
        return buf.getvalue()


class AudioClockProbe(ABC):
    """Interface do Relogio Mestre para medir duracao exata em milissegundos."""

    @abstractmethod
    def probe_duration_ms(self, audio_bytes: bytes) -> int:
        """Retorna duracao exata do arquivo de audio em milissegundos."""


class WaveAndFfprobeAudioClock(AudioClockProbe):
    """Mede WAV nativamente via modulo wave do Python e recorre ao ffprobe para outros containers."""

    def probe_duration_ms(self, audio_bytes: bytes) -> int:
        if audio_bytes[:4] == b"RIFF":
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                if rate <= 0 or frames <= 0:
                    raise SilentAudioError("WAV sem frames validos para medicao do Relogio Mestre.")
                return max(1, int(round((frames / float(rate)) * 1000.0)))

        with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as tmp:
            Path(tmp.name).write_bytes(audio_bytes)
            proc = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    tmp.name,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            sec = float(proc.stdout.strip())
            return max(1, int(round(sec * 1000.0)))


def calculate_scene_takes_from_duration(
    *,
    job_id: str,
    cena: CenaSpec,
    duracao_audio_ms: int,
    duracao_max_take_seg: float,
    fps: int,
    arquivo_audio_drive: str | None,
) -> CenaTimeline:
    """Calcula matematicamente N = teto(D / duracao_max_take_seg) e particiona sub-takes ao milissegundo."""
    if duracao_audio_ms <= 0:
        raise ValueError(f"Duracao de audio invalida ({duracao_audio_ms} ms) na cena {cena.cena_id}")

    duracao_seg = duracao_audio_ms / 1000.0
    max_take_ms = duracao_max_take_seg * 1000.0
    # Usa tolerancia de ponto flutuante (1e-9) para evitar que divisoes exatas gerem +1 take fantasma
    num_takes = max(1, math.ceil((duracao_audio_ms / max_take_ms) - 1e-9))

    base_slice_ms = duracao_audio_ms // num_takes
    remainder_ms = duracao_audio_ms % num_takes

    sub_takes: list[SubTakePlan] = []
    cursor_ms = 0
    for idx in range(1, num_takes + 1):
        slice_ms = base_slice_ms + (1 if idx <= remainder_ms else 0)
        fim_ms = cursor_ms + slice_ms
        num_frames = max(1, int(round((slice_ms / 1000.0) * fps)))
        take_id = f"{cena.cena_id}_t{idx}"
        sub_takes.append(
            SubTakePlan(
                take_id=take_id,
                cena_id=cena.cena_id,
                take_idx=idx,
                inicio_ms=cursor_ms,
                fim_ms=fim_ms,
                duracao_ms=slice_ms,
                num_frames=num_frames,
                precisa_lipsync=cena.precisa_lipsync,
                idempotency_key=build_take_idempotency_key(job_id, cena.cena_id, idx),
            )
        )
        cursor_ms = fim_ms

    return CenaTimeline(
        cena_id=cena.cena_id,
        arquivo_audio_drive=arquivo_audio_drive,
        duracao_audio_ms=duracao_audio_ms,
        duracao_audio_seg=round(duracao_seg, 3),
        num_takes=num_takes,
        takes=sub_takes,
    )


def run_wave1_tts(
    *,
    manifest: JobManifest,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    vram_guard: Cuda0VRAMGuard,
    tts_adapter: TTSAdapter | None = None,
) -> dict[str, str]:
    """Executa Onda 1 na cuda:0: sintetiza falas, normaliza -14 LUFS, valida silencio e limpa VRAM."""
    mem = memory_mgr.job_memory
    assert mem is not None
    if mem.status in (JobStatus.TRIAGEM_LACUNAS, JobStatus.PAUSADO_LIMITE_12H):
        memory_mgr.transition_status(
            JobStatus.ONDA1_VOZES,
            resumo="Onda 1: Sintetizando vozes e normalizando para -14 LUFS.",
            proxima_onda=1,
        )

    engine = tts_adapter or MockTTSAdapter()
    generated_paths: dict[str, str] = dict(mem.audios_gerados)

    with vram_guard.wave_engine_scope("onda1_tts", engine) as active_tts:
        for cena in manifest.cenas:
            if memory_mgr.should_pause_for_watchdog():
                memory_mgr.request_graceful_pause("Watchdog 11h15m acionado durante Onda 1 (TTS)")
                return generated_paths

            texto = (cena.texto_fala or "").strip()
            if not texto:
                continue

            audio_drive_path = DrivePaths.cena_audio(manifest.job_id, cena.cena_id)
            # Idempotencia: pula audio ja sintetizado e persistido no Drive
            if cena.cena_id in generated_paths and drive.exists(audio_drive_path):
                continue

            voz_ref: str | None = None
            if cena.falante and cena.falante in manifest.elenco:
                voz_ref = manifest.elenco[cena.falante].voz_ref

            normalized_wav: bytes | None = None
            last_err: Exception | None = None
            for attempt in range(1, manifest.max_tentativas_take + 1):
                try:
                    raw_wav = active_tts.synthesize_wav(
                        texto=texto,
                        voz_ref=voz_ref,
                        emocao=cena.emocao_voz,
                        attempt=attempt,
                    )
                    normalized_wav = normalize_wav_to_target_lufs(raw_wav, target_lufs=-14.0)
                    break
                except SilentAudioError as exc:
                    last_err = exc
                    memory_mgr.record_what_failed(
                        f"Onda 1 ({cena.cena_id} tentativa {attempt}): silencio detectado no TTS; regerando.",
                        flush=True,
                    )

            if normalized_wav is None:
                raise SilentAudioError(
                    f"Falha ao sintetizar voz valida para {cena.cena_id} apos {manifest.max_tentativas_take} tentativas: {last_err}"
                )

            drive.write_bytes_atomic(audio_drive_path, normalized_wav, create_bak=True)
            memory_mgr.checkpoint_audio(cena.cena_id, audio_drive_path)
            generated_paths[cena.cena_id] = audio_drive_path

    return generated_paths


def run_wave2_master_clock(
    *,
    manifest: JobManifest,
    drive: DriveBus,
    memory_mgr: MemoryManager,
    clock_probe: AudioClockProbe | None = None,
) -> TimelinePlan:
    """Executa Onda 2 na CPU: mede duracao real de cada .wav e grava timeline_plan.json."""
    mem = memory_mgr.job_memory
    assert mem is not None
    if mem.status != JobStatus.ONDA2_RELOGIO:
        memory_mgr.transition_status(
            JobStatus.ONDA2_RELOGIO,
            resumo="Onda 2: Calculando plano matematico de takes pelo Relogio Mestre de audio.",
            proxima_onda=2,
        )

    probe = clock_probe or WaveAndFfprobeAudioClock()
    cenas_timeline: list[CenaTimeline] = []
    duracao_total_ms = 0
    total_takes = 0

    for cena in manifest.cenas:
        texto = (cena.texto_fala or "").strip()
        audio_drive_path: str | None = None
        if texto:
            audio_drive_path = DrivePaths.cena_audio(manifest.job_id, cena.cena_id)
            audio_bytes = drive.read_bytes(audio_drive_path)
            duracao_ms = probe.probe_duration_ms(audio_bytes)
        else:
            duracao_ms = max(100, int(round((cena.duracao_fixa_seg or 3.0) * 1000.0)))

        cena_plan = calculate_scene_takes_from_duration(
            job_id=manifest.job_id,
            cena=cena,
            duracao_audio_ms=duracao_ms,
            duracao_max_take_seg=manifest.duracao_max_take_seg,
            fps=manifest.resolucao.fps,
            arquivo_audio_drive=audio_drive_path,
        )
        cenas_timeline.append(cena_plan)
        duracao_total_ms += cena_plan.duracao_audio_ms
        total_takes += cena_plan.num_takes

    timeline = TimelinePlan(
        job_id=manifest.job_id,
        fps=manifest.resolucao.fps,
        duracao_max_take_seg=manifest.duracao_max_take_seg,
        duracao_total_ms=duracao_total_ms,
        total_takes=total_takes,
        cenas=cenas_timeline,
    )
    drive.write_model_atomic(DrivePaths.timeline_plan(manifest.job_id), timeline, create_bak=True)
    return timeline
