"""Estresse do contrato de submissão (skill auditoria-codigo-senior).

Só biblioteca padrão: python3 -m unittest tests.test_stress_engine
Zero rede, zero GPU — cliente falso conta chamadas.
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fabrica_videos.engine import GenerationTask, ModelType, VideoEngine


class ClienteFalso:
    def __init__(self, falhar: bool = False) -> None:
        self.chamadas = 0
        self.falhar = falhar

    def submit_job(self, kernel_name: str, params: dict) -> str:
        self.chamadas += 1
        if self.falhar:
            raise ConnectionError("kaggle fora do ar")
        return f"usuario/{kernel_name}"


class EstresseEngine(unittest.TestCase):
    def test_volume_10_mil_tarefas_validas(self) -> None:
        cliente = ClienteFalso()
        engine = VideoEngine(cliente)
        inicio = time.perf_counter()
        for i in range(10_000):
            r = engine.process_task(
                GenerationTask(f"p{i}", ModelType.WAN_I2V, "acena", "base.png")
            )
            self.assertEqual(r["status"], "QUEUED")
        self.assertEqual(cliente.chamadas, 10_000)
        self.assertLess(time.perf_counter() - inicio, 5.0)

    def test_dado_sujo_falha_alto_sem_gastar_gpu(self) -> None:
        cliente = ClienteFalso()
        engine = VideoEngine(cliente)
        sujas = [
            GenerationTask("", ModelType.FLUX_IMG2IMG, "acena"),
            GenerationTask("  ", ModelType.FLUX_IMG2IMG, "acena"),
            GenerationTask("p1", ModelType.FLUX_IMG2IMG, "   "),
            GenerationTask("p1", ModelType.WAN_I2V, "acena"),  # sem keyframe
            GenerationTask("p1", ModelType.WAN_I2V, "acena", "base.png", frames=64),
            GenerationTask("p1", ModelType.WAN_I2V, "acena", "base.png", frames=0),
            GenerationTask("p1", ModelType.WAN_I2V, "acena", "base.png", frames=-3),
            GenerationTask("p1", ModelType.FLUX_IMG2IMG, "acena", fps=-1),
        ]
        for tarefa in sujas:
            with self.assertRaises(ValueError):
                engine.process_task(tarefa)
        self.assertEqual(cliente.chamadas, 0)

    def test_falha_de_rede_propaga_sem_disfarce(self) -> None:
        engine = VideoEngine(ClienteFalso(falhar=True))
        with self.assertRaises(ConnectionError):
            engine.process_task(
                GenerationTask("p1", ModelType.FLUX_IMG2IMG, "igreja ao fundo")
            )


if __name__ == "__main__":
    unittest.main()
