"""Contrato de submissão de tarefas ao kernel do Kaggle.

O motor não conhece credencial nenhuma: quem chama injeta um cliente
que já sabe autenticar (cofre seguro fora, Kaggle Secrets dentro).
Aqui só validamos a tarefa antes de gastar GPU — regra aprendida no
render deformado de 16/12: validar antes, animar depois.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

DEFAULT_FRAMES = 65
KERNEL_PREFIX = "fabrica-"


class ModelType(StrEnum):
    """Motores que rodam dentro do kernel, um por vez (fila única)."""

    FLUX_IMG2IMG = "flux_img2img"  # keyframe a partir da imagem-base oficial
    WAN_I2V = "wan_i2v"  # anima o keyframe aprovado no QC


@dataclass(frozen=True, slots=True)
class GenerationTask:
    """Uma parte do vídeo. Frames seguem a regra do Wan: múltiplo de 4 + 1."""

    task_id: str
    model: ModelType
    prompt: str
    input_image_path: str | None = None
    frames: int = DEFAULT_FRAMES
    fps: int = 16

    def validate(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id vazio não entra na fila")
        if self.fps <= 0:
            raise ValueError("fps precisa ser positivo")
        if not self.prompt.strip():
            raise ValueError("prompt vazio não entra na fila")
        if self.model is ModelType.WAN_I2V and not self.input_image_path:
            raise ValueError("Wan I2V exige o keyframe aprovado como entrada")
        if self.frames < 1 or self.frames % 4 != 1:
            raise ValueError("frames do Wan precisam ser múltiplo de 4 + 1 (ex.: 65, 81)")


class KaggleClient(Protocol):
    """Superfície mínima do cliente Kaggle usada pela fábrica."""

    def submit_job(self, kernel_name: str, params: dict[str, Any]) -> str:
        """Envia o kernel (kernels push) e devolve o slug do job."""
        ...


class VideoEngine:
    """Valida e enfileira a tarefa; execução pesada é do kernel."""

    def __init__(self, kaggle_client: KaggleClient) -> None:
        self._client = kaggle_client

    def process_task(self, task: GenerationTask) -> dict[str, str]:
        """Valida a tarefa e enfileira no kernel; retorna task_id, status e job_id."""
        task.validate()
        job_id = self._client.submit_job(
            kernel_name=f"{KERNEL_PREFIX}{task.model.value}",
            params={
                "prompt": task.prompt,
                "model": task.model.value,
                "frames": task.frames,
                "fps": task.fps,
                "checkpoint_por_parte": True,
                **({"image": task.input_image_path} if task.input_image_path else {}),
            },
        )
        return {"task_id": task.task_id, "status": "QUEUED", "job_id": job_id}
