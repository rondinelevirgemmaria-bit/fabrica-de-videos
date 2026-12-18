"""Testes do contrato de submissão — mock, zero rede, zero GPU."""

from unittest.mock import MagicMock

import pytest

from fabrica_videos.engine import GenerationTask, ModelType, VideoEngine


@pytest.fixture()
def client() -> MagicMock:
    mock = MagicMock()
    mock.submit_job.return_value = "usuario/fabrica-wan_i2v"
    return mock


def test_wan_sem_keyframe_nao_gasta_gpu(client: MagicMock) -> None:
    engine = VideoEngine(client)
    task = GenerationTask("p1", ModelType.WAN_I2V, "sorri e acena")
    with pytest.raises(ValueError, match="keyframe"):
        engine.process_task(task)
    client.submit_job.assert_not_called()


def test_frames_fora_da_regra_do_wan(client: MagicMock) -> None:
    engine = VideoEngine(client)
    task = GenerationTask("p1", ModelType.WAN_I2V, "acena", "base.png", frames=64)
    with pytest.raises(ValueError, match="múltiplo de 4"):
        engine.process_task(task)


def test_tarefa_valida_entra_na_fila_com_checkpoint(client: MagicMock) -> None:
    engine = VideoEngine(client)
    task = GenerationTask("p1", ModelType.WAN_I2V, "acena", "base.png")
    result = engine.process_task(task)
    assert result["status"] == "QUEUED"
    params = client.submit_job.call_args.kwargs["params"]
    assert params["checkpoint_por_parte"] is True
    assert params["frames"] == 65


def test_flux_sem_keyframe_entra_na_fila(client: MagicMock) -> None:
    engine = VideoEngine(client)
    result = engine.process_task(GenerationTask("p2", ModelType.FLUX_IMG2IMG, "igreja ao fundo"))
    assert result["status"] == "QUEUED"
    assert "image" not in client.submit_job.call_args.kwargs["params"]


def test_task_id_e_fps_invalidos_nao_gastam_gpu(client: MagicMock) -> None:
    engine = VideoEngine(client)
    with pytest.raises(ValueError, match="task_id"):
        engine.process_task(GenerationTask(" ", ModelType.FLUX_IMG2IMG, "acena"))
    with pytest.raises(ValueError, match="fps"):
        engine.process_task(GenerationTask("p3", ModelType.FLUX_IMG2IMG, "acena", fps=0))
    client.submit_job.assert_not_called()
