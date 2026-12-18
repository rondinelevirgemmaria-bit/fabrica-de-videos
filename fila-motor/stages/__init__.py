"""Infraestrutura compartilhada das 6 ondas de execucao e guarda de isolamento de VRAM na cuda:0."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
from typing import Any, Iterator


class VRAMOverlapError(RuntimeError):
    """Disparado caso uma onda tente carregar motor na cuda:0 sem descarregar o anterior."""


@dataclass
class Cuda0VRAMGuard:
    """Garante isolamento estrito de VRAM na cuda:0: no maximo 1 motor pesado por onda."""

    active_wave: str | None = None
    active_engine_name: str | None = None
    cleanup_count: int = 0
    history: list[str] = field(default_factory=list)

    @contextmanager
    def wave_engine_scope(self, wave_name: str, engine_obj: Any) -> Iterator[Any]:
        if self.active_wave is not None:
            raise VRAMOverlapError(
                f"Violacao de VRAM cuda:0: onda '{wave_name}' iniciada enquanto '{self.active_wave}' ainda estava ativa!"
            )
        engine_name = engine_obj.__class__.__name__
        self.active_wave = wave_name
        self.active_engine_name = engine_name
        self.history.append(f"LOAD:{wave_name}:{engine_name}")
        try:
            if hasattr(engine_obj, "load_to_cuda0"):
                engine_obj.load_to_cuda0()
            yield engine_obj
        finally:
            try:
                if hasattr(engine_obj, "unload_from_cuda0"):
                    engine_obj.unload_from_cuda0()
            finally:
                del engine_obj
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
                self.history.append(f"UNLOAD:{wave_name}:{engine_name}")
                self.active_wave = None
                self.active_engine_name = None
                self.cleanup_count += 1
