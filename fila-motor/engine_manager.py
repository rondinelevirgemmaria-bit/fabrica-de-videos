"""Gerenciador de Motor Unico na GPU, Cache Local de Pesos e Adapters Um-por-Vez.

Regras duras atendidas:
- UM motor pesado por vez na GPU (imagem OU video OU voz OU lipsync): nunca 2 simultaneos.
- Pesos ja em cache local: nunca baixar de novo (DownloadProhibitedError se tentar baixar).
- Troca de motor = descarregar atual (unload + gc.collect + liberar VRAM) e so entao carregar o proximo.
- Ondas sequenciais descarregando VRAM entre etapas.
- Adapters/datasets privados montados um por vez, sem download.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import gc
import hashlib
import io
import math
from pathlib import Path
import struct
import threading
from typing import Any, Callable
import wave

from stages import Cuda0VRAMGuard
from stages.stage_visual_video import make_synthetic_pattern_png


class EngineKind(str, Enum):
    """Tipos canonicos de motor pesado gerenciado na GPU."""

    IMAGEM = "imagem"
    VIDEO = "video"
    VOZ = "voz"
    LIPSYNC = "lipsync"


class EngineManagerError(RuntimeError):
    """Erro base do gerenciador de motores pesados."""


class EngineOverlapError(EngineManagerError):
    """Disparado se houver tentativa de manter 2 motores pesados simultaneos na GPU."""


class WeightsCacheMissError(EngineManagerError):
    """Disparado quando o peso esperado nao existe no cache local montado."""


class DownloadProhibitedError(EngineManagerError):
    """Disparado quando qualquer codigo tenta baixar pesos/adapters em tempo de execucao."""


class AdapterOverlapError(EngineManagerError):
    """Disparado se houver tentativa de montar 2 adapters/datasets simultaneos."""


# ============================================================================
# CACHE LOCAL DE PESOS (ZERO DOWNLOAD)
# ============================================================================


class LocalWeightsCache:
    """Resolve pesos exclusivamente a partir do cache local (ex.: /kaggle/input/video-factory-weights).

    Nunca executa download de rede. Qualquer tentativa de download dispara DownloadProhibitedError.
    """

    def __init__(
        self,
        cache_root: str | Path,
        *,
        allow_download: bool = False,
    ) -> None:
        if allow_download:
            raise DownloadProhibitedError(
                "Download de pesos em runtime e estritamente proibido (allow_download deve ser False)."
            )
        self.cache_root = Path(cache_root).resolve()
        self.allow_download = False
        self.download_attempts: int = 0
        self.blocked_download_attempts: int = 0
        self.cache_hits: list[str] = []

    def _safe_resolve(self, relpath: str) -> Path:
        cleaned = relpath.strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            raise WeightsCacheMissError(f"Caminho de peso invalido no cache local: {relpath!r}")
        target = (self.cache_root / cleaned).resolve()
        if self.cache_root not in (target, *target.parents):
            raise WeightsCacheMissError(f"Acesso fora do cache local bloqueado: {relpath!r}")
        return target

    def has_weights(self, relpath: str) -> bool:
        try:
            return self._safe_resolve(relpath).exists()
        except WeightsCacheMissError:
            return False

    def resolve_weights_path(self, relpath: str) -> Path:
        """Retorna caminho local ja existente em cache; falha sem baixar se ausente."""
        target = self._safe_resolve(relpath)
        if not target.exists():
            raise WeightsCacheMissError(
                f"Peso '{relpath}' ausente no cache local '{self.cache_root}'. "
                "Download em runtime e proibido; monte o Dataset privado pre-baixado."
            )
        self.cache_hits.append(relpath)
        return target

    def download_weights(self, relpath: str, source_url: str = "") -> Path:
        """Bloqueia explicitamente qualquer tentativa de download de modelo."""
        self.blocked_download_attempts += 1
        raise DownloadProhibitedError(
            f"Tentativa de download bloqueada para '{relpath}' (url={source_url!r}). "
            "Pesos devem existir previamente no cache local."
        )

    def seed_mock_weights(self, relpaths: list[str]) -> None:
        """Cria marcadores leves locais apenas para ambientes de teste/simulacao offline."""
        self.cache_root.mkdir(parents=True, exist_ok=True)
        for rel in relpaths:
            target = self._safe_resolve(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_text(f"mock-weights-cached:{rel}\n", encoding="utf-8")


# ============================================================================
# INTERFACE DE ADAPTERS / DATASETS PRIVADOS (UM POR VEZ, SEM DOWNLOAD)
# ============================================================================


@dataclass
class DatasetAdapterSpec:
    """Especificacao de adapter/LoRA/dataset privado carregavel um por vez."""

    adapter_id: str
    adapter_type: str  # ex.: "lora", "pulid", "voice_ref", "dataset_privado"
    weights_relpath: str
    compatible_kind: EngineKind | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Contrato de adapter/dataset privado montado um por vez na GPU/RAM."""

    spec: DatasetAdapterSpec
    is_mounted: bool = False

    @abstractmethod
    def mount(self, local_path: Path) -> dict[str, Any]:
        """Monta adapter/dataset a partir do cache local e retorna contexto."""

    @abstractmethod
    def unmount(self) -> None:
        """Desmonta adapter/dataset liberando memoria."""


class MockDatasetAdapter(DatasetAdapter):
    """Adapter mock para testes de troca de LoRA/dataset um-por-vez sem download."""

    def __init__(self, spec: DatasetAdapterSpec) -> None:
        self.spec = spec
        self.is_mounted = False
        self.mount_count = 0
        self.unmount_count = 0
        self.mounted_path: Path | None = None

    def mount(self, local_path: Path) -> dict[str, Any]:
        self.mounted_path = local_path
        self.is_mounted = True
        self.mount_count += 1
        return {
            "adapter_id": self.spec.adapter_id,
            "adapter_type": self.spec.adapter_type,
            "local_path": str(local_path),
        }

    def unmount(self) -> None:
        self.is_mounted = False
        self.unmount_count += 1


class SingleAdapterManager:
    """Garante que no maximo UM adapter/dataset privado fique montado por vez."""

    def __init__(self, weights_cache: LocalWeightsCache) -> None:
        self.weights_cache = weights_cache
        self._active: DatasetAdapter | None = None
        self.max_simultaneous_adapters: int = 0
        self.history: list[str] = []
        self._lock = threading.RLock()

    @property
    def active_adapter(self) -> DatasetAdapter | None:
        with self._lock:
            return self._active

    def mount_one(self, adapter: DatasetAdapter) -> dict[str, Any]:
        """Desmonta adapter anterior (se houver) antes de montar o novo a partir do cache local."""
        with self._lock:
            if self._active is not None and self._active.spec.adapter_id == adapter.spec.adapter_id and self._active.is_mounted:
                return {
                    "adapter_id": adapter.spec.adapter_id,
                    "adapter_type": adapter.spec.adapter_type,
                    "reused": True,
                }
            if self._active is not None:
                self.unmount_current()

            local_path = self.weights_cache.resolve_weights_path(adapter.spec.weights_relpath)
            ctx = adapter.mount(local_path)
            self._active = adapter
            self.max_simultaneous_adapters = max(self.max_simultaneous_adapters, 1)
            self.history.append(f"ADAPTER_MOUNT:{adapter.spec.adapter_id}")
            return ctx

    def unmount_current(self) -> bool:
        with self._lock:
            if self._active is None:
                return False
            old_id = self._active.spec.adapter_id
            try:
                self._active.unmount()
            finally:
                self._active = None
                self.history.append(f"ADAPTER_UNMOUNT:{old_id}")
            return True


# ============================================================================
# INTERFACE DE MOTOR PESADO + IMPLEMENTACOES MOCK
# ============================================================================


class HeavyEngine(ABC):
    """Contrato base para motor pesado na GPU (imagem, video, voz ou lipsync)."""

    kind: EngineKind
    engine_id: str
    weights_relpath: str
    estimated_vram_gb: float

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Retorna True se os pesos estiverem carregados na GPU."""

    @abstractmethod
    def load(self, weights_path: Path) -> None:
        """Carrega pesos do cache local para a GPU."""

    @abstractmethod
    def unload(self) -> None:
        """Descarrega pesos da GPU."""

    @abstractmethod
    def execute(
        self,
        payload: dict[str, Any],
        *,
        adapter_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Executa inferencia com o motor carregado e retorna artefatos + metadados."""


class _BaseMockHeavyEngine(HeavyEngine):
    """Base comum para motores pesados mock com telemetria de load/unload."""

    def __init__(
        self,
        *,
        kind: EngineKind,
        engine_id: str,
        weights_relpath: str,
        estimated_vram_gb: float,
    ) -> None:
        self.kind = kind
        self.engine_id = engine_id
        self.weights_relpath = weights_relpath
        self.estimated_vram_gb = estimated_vram_gb
        self._loaded = False
        self.load_count = 0
        self.unload_count = 0
        self.execute_count = 0
        self.last_weights_path: Path | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, weights_path: Path) -> None:
        if not weights_path.exists():
            raise WeightsCacheMissError(f"Peso nao encontrado em disco: {weights_path}")
        self.last_weights_path = weights_path
        self._loaded = True
        self.load_count += 1

    def unload(self) -> None:
        self._loaded = False
        self.unload_count += 1


class MockImageEngine(_BaseMockHeavyEngine):
    """Motor mock de geracao de imagem (ex.: FLUX/SDXL) a partir do cache local."""

    def __init__(
        self,
        *,
        engine_id: str = "mock-flux-schnell-fp8",
        weights_relpath: str = "image/default_keyframe",
        estimated_vram_gb: float = 11.5,
    ) -> None:
        super().__init__(
            kind=EngineKind.IMAGEM,
            engine_id=engine_id,
            weights_relpath=weights_relpath,
            estimated_vram_gb=estimated_vram_gb,
        )

    def execute(
        self,
        payload: dict[str, Any],
        *,
        adapter_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._loaded:
            raise EngineManagerError("MockImageEngine nao esta carregado na GPU.")
        self.execute_count += 1
        prompt = str(payload.get("prompt") or "cinematic frame")
        seed = int(payload.get("seed", 42))
        contrast = int(payload.get("sharpness_contrast", 210))
        png_bytes = make_synthetic_pattern_png(seed=seed, sharpness_contrast=contrast)
        return {
            "artifact_name": str(payload.get("output_name") or "imagem_gerada.png"),
            "artifact_bytes": png_bytes,
            "mime_type": "image/png",
            "metadata": {
                "engine_id": self.engine_id,
                "prompt": prompt,
                "seed": seed,
                "adapter": adapter_context,
            },
        }


class MockVideoEngine(_BaseMockHeavyEngine):
    """Motor mock de geracao de video (ex.: Wan 2.1 / LTX-Video) a partir do cache local."""

    def __init__(
        self,
        *,
        engine_id: str = "mock-wan21-i2v-gguf",
        weights_relpath: str = "video/default_video",
        estimated_vram_gb: float = 13.5,
    ) -> None:
        super().__init__(
            kind=EngineKind.VIDEO,
            engine_id=engine_id,
            weights_relpath=weights_relpath,
            estimated_vram_gb=estimated_vram_gb,
        )

    def execute(
        self,
        payload: dict[str, Any],
        *,
        adapter_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._loaded:
            raise EngineManagerError("MockVideoEngine nao esta carregado na GPU.")
        self.execute_count += 1
        prompt = str(payload.get("prompt") or "subtle camera motion")
        fps = int(payload.get("fps", 24))
        duration_sec = float(payload.get("duration_sec", 4.0))
        anchor_hash = hashlib.sha256(
            payload.get("anchor_image_bytes", b"no-anchor")
        ).hexdigest()[:12]
        mp4_stub = (
            f"MOCK_WAN_MP4|engine={self.engine_id}|fps={fps}|dur={duration_sec}"
            f"|anchor={anchor_hash}|prompt={prompt[:40]}"
        ).encode("utf-8")
        return {
            "artifact_name": str(payload.get("output_name") or "video_gerado.mp4"),
            "artifact_bytes": mp4_stub,
            "mime_type": "video/mp4",
            "metadata": {
                "engine_id": self.engine_id,
                "fps": fps,
                "duration_sec": duration_sec,
                "anchor_hash": anchor_hash,
                "adapter": adapter_context,
            },
        }


class MockVoiceEngine(_BaseMockHeavyEngine):
    """Motor mock de sintese de voz (ex.: Chatterbox/Qwen3-TTS) a partir do cache local."""

    def __init__(
        self,
        *,
        engine_id: str = "mock-chatterbox-tts",
        weights_relpath: str = "tts/default_tts",
        estimated_vram_gb: float = 4.5,
    ) -> None:
        super().__init__(
            kind=EngineKind.VOZ,
            engine_id=engine_id,
            weights_relpath=weights_relpath,
            estimated_vram_gb=estimated_vram_gb,
        )

    @staticmethod
    def _synth_wav_bytes(text: str, sample_rate: int = 16000) -> bytes:
        duration_sec = max(0.5, min(8.0, len(text.split()) * 0.25))
        n_samples = int(duration_sec * sample_rate)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(n_samples):
                sample = int(8000 * math.sin(2.0 * math.pi * 220.0 * (i / sample_rate)))
                frames.extend(struct.pack("<h", sample))
            wf.writeframes(bytes(frames))
        return buf.getvalue()

    def execute(
        self,
        payload: dict[str, Any],
        *,
        adapter_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._loaded:
            raise EngineManagerError("MockVoiceEngine nao esta carregado na GPU.")
        self.execute_count += 1
        text = str(payload.get("texto") or payload.get("prompt") or "Ola fabrica.")
        voice_id = str(payload.get("voz") or "narrador")
        wav_bytes = self._synth_wav_bytes(text)
        return {
            "artifact_name": str(payload.get("output_name") or "voz_gerada.wav"),
            "artifact_bytes": wav_bytes,
            "mime_type": "audio/wav",
            "metadata": {
                "engine_id": self.engine_id,
                "voz": voice_id,
                "chars": len(text),
                "adapter": adapter_context,
            },
        }


# ============================================================================
# GERENCIADOR DE MOTOR UNICO NA GPU (UNLOAD -> VRAM CLEAR -> LOAD)
# ============================================================================


def release_gpu_vram() -> None:
    """Executa coleta de lixo Python e libera cache CUDA quando torch+GPU estiver disponivel."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            with torch.cuda.device(0):
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
    except ImportError:
        pass


class SingleGPUEngineManager:
    """Controla estritamente UM motor pesado por vez na GPU com cache local e limpeza de VRAM.

    Invariantes garantidas:
    1. No maximo 1 `HeavyEngine` com `is_loaded == True` em qualquer instante.
    2. Troca de motor sempre executa: `unload(atual)` -> `release_gpu_vram()` -> `load(novo)`.
    3. Pesos sempre resolvidos via `LocalWeightsCache` (zero download).
    4. Adapters/datasets privados montados um por vez via `SingleAdapterManager`.
    """

    def __init__(
        self,
        *,
        weights_cache: LocalWeightsCache,
        engines: dict[EngineKind, HeavyEngine] | None = None,
        vram_guard: Cuda0VRAMGuard | None = None,
        vram_release_hook: Callable[[], None] | None = None,
    ) -> None:
        self.weights_cache = weights_cache
        self.engines: dict[EngineKind, HeavyEngine] = dict(engines or {})
        self.vram_guard = vram_guard or Cuda0VRAMGuard()
        self._vram_release_hook = vram_release_hook or release_gpu_vram
        self.adapter_manager = SingleAdapterManager(weights_cache)

        self._active_kind: EngineKind | None = None
        self._lock = threading.RLock()
        self.vram_release_count: int = 0
        self.max_simultaneous_loaded: int = 0
        self.event_history: list[str] = []

    @classmethod
    def build_mock_default(cls, cache_root: str | Path) -> SingleGPUEngineManager:
        """Constroi gerenciador pronto com motores mock (imagem/video/voz) e cache local semeado."""
        cache = LocalWeightsCache(cache_root, allow_download=False)
        img = MockImageEngine()
        vid = MockVideoEngine()
        voz = MockVoiceEngine()
        cache.seed_mock_weights([img.weights_relpath, vid.weights_relpath, voz.weights_relpath])
        return cls(
            weights_cache=cache,
            engines={
                EngineKind.IMAGEM: img,
                EngineKind.VIDEO: vid,
                EngineKind.VOZ: voz,
            },
        )

    def register_engine(self, engine: HeavyEngine) -> None:
        with self._lock:
            self.engines[engine.kind] = engine

    @property
    def active_kind(self) -> EngineKind | None:
        with self._lock:
            return self._active_kind

    @property
    def active_engine(self) -> HeavyEngine | None:
        with self._lock:
            if self._active_kind is None:
                return None
            return self.engines.get(self._active_kind)

    def loaded_engines(self) -> list[HeavyEngine]:
        with self._lock:
            return [eng for eng in self.engines.values() if eng.is_loaded]

    def _assert_no_overlap(self) -> None:
        loaded = self.loaded_engines()
        self.max_simultaneous_loaded = max(self.max_simultaneous_loaded, len(loaded))
        if len(loaded) > 1:
            names = [f"{e.kind.value}:{e.engine_id}" for e in loaded]
            raise EngineOverlapError(
                f"Violacao critica: mais de um motor pesado carregado na GPU simultaneamente: {names}"
            )

    def _clear_vram(self) -> None:
        self._vram_release_hook()
        self.vram_release_count += 1
        self.vram_guard.cleanup_count += 1
        self.vram_guard.history.append("VRAM_CLEAR")
        self.event_history.append("VRAM_CLEAR")

    def unload_current(self) -> bool:
        """Descarrega motor ativo (e adapter ativo) liberando VRAM."""
        with self._lock:
            self.adapter_manager.unmount_current()
            if self._active_kind is None:
                return False
            current = self.engines[self._active_kind]
            old_kind = self._active_kind
            try:
                if current.is_loaded:
                    current.unload()
            finally:
                self._active_kind = None
                self.vram_guard.active_wave = None
                self.vram_guard.active_engine_name = None
                self.event_history.append(f"UNLOAD:{old_kind.value}:{current.engine_id}")
                self._clear_vram()
                self._assert_no_overlap()
            return True

    def switch_to(self, kind: EngineKind | str) -> HeavyEngine:
        """Garante que apenas o motor `kind` esteja carregado na GPU (unload -> VRAM clear -> load)."""
        target_kind = kind if isinstance(kind, EngineKind) else EngineKind(str(kind).lower())
        with self._lock:
            if target_kind not in self.engines:
                raise EngineManagerError(f"Motor nao registrado para tipo '{target_kind.value}'.")

            target = self.engines[target_kind]
            if self._active_kind == target_kind and target.is_loaded:
                self._assert_no_overlap()
                return target

            # Troca obrigatoria: descarrega motor anterior + libera VRAM antes de carregar o novo
            if self._active_kind is not None:
                self.unload_current()

            # Verifica tambem se algum outro motor ficou carregado por fora
            stray_loaded = [e for e in self.loaded_engines() if e is not target]
            if stray_loaded:
                raise EngineOverlapError(
                    f"Motor nao gerenciado ainda carregado na GPU: {[e.engine_id for e in stray_loaded]}"
                )

            weights_path = self.weights_cache.resolve_weights_path(target.weights_relpath)
            target.load(weights_path)
            self._active_kind = target_kind
            self.vram_guard.active_wave = f"motor_{target_kind.value}"
            self.vram_guard.active_engine_name = target.engine_id
            self.event_history.append(f"LOAD:{target_kind.value}:{target.engine_id}")
            self._assert_no_overlap()
            return target

    def run_wave(
        self,
        kind: EngineKind | str,
        payload: dict[str, Any],
        *,
        adapter: DatasetAdapter | None = None,
        unload_after: bool = True,
    ) -> dict[str, Any]:
        """Executa uma onda sequencial: carrega motor -> monta adapter (se houver) -> roda -> descarrega VRAM."""
        target_kind = kind if isinstance(kind, EngineKind) else EngineKind(str(kind).lower())
        with self._lock:
            engine = self.switch_to(target_kind)
            adapter_ctx: dict[str, Any] | None = None
            try:
                if adapter is not None:
                    if (
                        adapter.spec.compatible_kind is not None
                        and adapter.spec.compatible_kind != target_kind
                    ):
                        raise EngineManagerError(
                            f"Adapter '{adapter.spec.adapter_id}' incompativel com motor '{target_kind.value}'."
                        )
                    adapter_ctx = self.adapter_manager.mount_one(adapter)
                self._assert_no_overlap()
                return engine.execute(payload, adapter_context=adapter_ctx)
            finally:
                if adapter is not None:
                    self.adapter_manager.unmount_current()
                if unload_after:
                    self.unload_current()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_kind": self._active_kind.value if self._active_kind else None,
                "active_engine_id": self.active_engine.engine_id if self.active_engine else None,
                "loaded_count": len(self.loaded_engines()),
                "max_simultaneous_loaded": self.max_simultaneous_loaded,
                "vram_release_count": self.vram_release_count,
                "download_attempts": self.weights_cache.download_attempts,
                "blocked_download_attempts": self.weights_cache.blocked_download_attempts,
                "active_adapter": (
                    self.adapter_manager.active_adapter.spec.adapter_id
                    if self.adapter_manager.active_adapter
                    else None
                ),
                "max_simultaneous_adapters": self.adapter_manager.max_simultaneous_adapters,
            }
