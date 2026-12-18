"""Fila unica do motor com dono, idempotencia, lock unico, checkpoint, QC pre-Wan e DLQ.

Implementa o desenho de `smurf-fila.md` e `smurf-nota.txt`:
- Contrato simples (`MotorJobRequest`) para qualquer agente pedir imagem, video ou voz.
- Idempotencia por hash canonico do payload (`payload_hash`): mesmo pedido nunca roda 2x.
- Ordenacao por prioridade + horario suave do agente + fura-fila auditado (prazo/pagante).
- Lock unico no Drive (`session_lock.json`) com heartbeat: apenas 1 job por vez na GPU.
- Execucao em ondas sequenciais descarregando VRAM entre etapas (via `SingleGPUEngineManager`).
- Camada de QC/correcao de imagem obrigatoria antes do motor de video (Wan).
- Checkpoint atomico por etapa para retomada sem refazer trabalho pronto.
- Output na pasta do job + aviso ao agente dono; falha vai para DLQ sem travar a fila.
- Consulta de status por `job_id` (posicao na fila, etapa, %, tempo).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import time
from typing import Any, Callable
import uuid

from drive_bus import DriveBus, DrivePaths, LockConflictError
from engine_manager import (
    DatasetAdapter,
    EngineKind,
    SingleGPUEngineManager,
)
from image_qc import ImageQCFailedError, PreVideoQCGate
from schemas import ContractModel, Field, utc_now_iso


OwnerNotifyCallback = Callable[[str, dict[str, Any]], None]


class MotorJobTipo(str, Enum):
    IMAGEM = "imagem"
    VIDEO = "video"
    VOZ = "voz"


class MotorJobStatus(str, Enum):
    ENFILEIRADO = "ENFILEIRADO"
    RODANDO = "RODANDO"
    PAUSADO = "PAUSADO"
    CONCLUIDO = "CONCLUIDO"
    DLQ = "DLQ"
    CANCELADO = "CANCELADO"


# ============================================================================
# CONTRATOS JSON DA FILA UNICA (CONTRATO SIMPLES PARA AGENTES DA EQUIPE)
# ============================================================================


def compute_payload_hash(
    *,
    agente_dono: str,
    tipo: MotorJobTipo | str,
    payload: dict[str, Any],
) -> str:
    """Calcula hash SHA-256 canonico para garantir idempotencia (nunca rodar 2x)."""
    tipo_str = tipo.value if isinstance(tipo, MotorJobTipo) else str(tipo).strip().lower()
    canonical = json.dumps(
        {
            "agente_dono": agente_dono.strip().lower(),
            "tipo": tipo_str,
            "payload": payload,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MotorJobRequest(ContractModel):
    """Contrato simples de pedido de imagem/video/voz enviado por um agente da equipe."""

    agente_dono: str = Field(min_length=2, max_length=80)
    tipo: MotorJobTipo
    payload: dict[str, Any] = Field(default_factory=dict)
    job_id: str | None = None
    prioridade: int = Field(default=5, ge=1, le=10)
    prazo_iso: str | None = None
    pagante: bool = False
    fura_fila_motivo: str | None = None
    horario_agente_slot: str | None = None
    adapter_id: str | None = None


class MotorJobRecord(ContractModel):
    """Registro persistido de um job na fila unica do motor."""

    job_id: str = Field(min_length=3, max_length=120)
    agente_dono: str = Field(min_length=2, max_length=80)
    tipo: MotorJobTipo
    payload: dict[str, Any] = Field(default_factory=dict)
    payload_hash: str = Field(min_length=16)
    prioridade: int = Field(default=5, ge=1, le=10)
    prazo_iso: str | None = None
    pagante: bool = False
    fura_fila_motivo: str | None = None
    horario_agente_slot: str | None = None
    adapter_id: str | None = None

    status: MotorJobStatus = MotorJobStatus.ENFILEIRADO
    etapa: str = "enfileirado"
    percentual: float = Field(default=0.0, ge=0.0, le=100.0)
    etapas_concluidas: list[str] = Field(default_factory=list)
    artifacts_parciais: dict[str, str] = Field(default_factory=dict)
    output_paths: list[str] = Field(default_factory=list)
    dlq_path: str | None = None
    erro: str | None = None

    criado_em_epoch: float = Field(default_factory=time.time)
    iniciado_em_epoch: float | None = None
    finalizado_em_epoch: float | None = None
    atualizado_em: str = Field(default_factory=utc_now_iso)
    tentativas: int = Field(default=0, ge=0)


class FuraFilaAuditEntry(ContractModel):
    """Registro de auditoria quando um pedido pagante/prazo fura a fila."""

    job_id: str
    agente_dono: str
    motivo: str
    prioridade_efetiva: int
    registrado_em: str = Field(default_factory=utc_now_iso)


class MotorQueueIndex(ContractModel):
    """Indice atomico da fila unica salvo em /00_CONTROLE/motor_queue_index.json."""

    versao: str = "1.0.0"
    jobs: dict[str, MotorJobRecord] = Field(default_factory=dict)
    hash_to_job_id: dict[str, str] = Field(default_factory=dict)
    fura_fila_log: list[FuraFilaAuditEntry] = Field(default_factory=list)
    atualizado_em: str = Field(default_factory=utc_now_iso)


class MotorJobCheckpoint(ContractModel):
    """Checkpoint atomico por etapa salvo em /01_FILA/{job_id}/motor_checkpoint.json."""

    job_id: str
    agente_dono: str
    tipo: MotorJobTipo
    status: MotorJobStatus
    etapa_atual: str
    percentual: float = Field(ge=0.0, le=100.0)
    etapas_concluidas: list[str] = Field(default_factory=list)
    artifacts_parciais: dict[str, str] = Field(default_factory=dict)
    ultimo_heartbeat_epoch: float
    atualizado_em: str = Field(default_factory=utc_now_iso)


class MotorDLQRecord(ContractModel):
    """Registro estruturado de falha enviado para /99_ERROS/{job_id}/motor_dlq.json."""

    job_id: str
    agente_dono: str
    tipo: MotorJobTipo
    etapa_falha: str
    erro: str
    tentativas: int
    qc_report: dict[str, Any] | None = None
    registrado_em: str = Field(default_factory=utc_now_iso)


# ============================================================================
# CAMINHOS NO BARRAMENTO DRIVE PARA A FILA UNICA
# ============================================================================


class MotorQueuePaths:
    INDEX = f"{DrivePaths.CONTROLE}/motor_queue_index.json"

    @classmethod
    def request_file(cls, job_id: str) -> str:
        return f"{DrivePaths.FILA}/{job_id}/motor_request.json"

    @classmethod
    def checkpoint_file(cls, job_id: str) -> str:
        return f"{DrivePaths.FILA}/{job_id}/motor_checkpoint.json"

    @classmethod
    def status_file(cls, job_id: str) -> str:
        return f"{DrivePaths.FILA}/{job_id}/status.json"

    @classmethod
    def output_file(cls, job_id: str, filename: str) -> str:
        return f"{DrivePaths.FILA}/{job_id}/output/{filename}"

    @classmethod
    def owner_notification_file(cls, job_id: str) -> str:
        return f"{DrivePaths.FILA}/{job_id}/output/owner_notification.json"

    @classmethod
    def dlq_file(cls, job_id: str) -> str:
        return f"{DrivePaths.ERROS_DLQ}/{job_id}/motor_dlq.json"


# ============================================================================
# FILA UNICA + WORKER DO MOTOR
# ============================================================================


@dataclass
class EnqueueResult:
    job: MotorJobRecord
    deduplicated: bool
    posicao_fila: int | None


@dataclass
class ProcessResult:
    job_id: str
    agente_dono: str
    tipo: MotorJobTipo
    status: MotorJobStatus
    output_paths: list[str] = field(default_factory=list)
    dlq_path: str | None = None
    erro: str | None = None
    etapas_executadas_nesta_rodada: list[str] = field(default_factory=list)
    notified_owner: bool = False


def _parse_iso_epoch(iso_str: str | None) -> float:
    if not iso_str:
        return float("inf")
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return float("inf")


class MotorJobQueue:
    """Fila unica persistida no Drive com idempotencia, prioridade, lock unico e status por job_id."""

    def __init__(
        self,
        *,
        drive: DriveBus,
        engine_manager: SingleGPUEngineManager,
        pre_video_qc: PreVideoQCGate | None = None,
        owner_notifier: OwnerNotifyCallback | None = None,
        adapters_registry: dict[str, DatasetAdapter] | None = None,
        worker_id: str = "motor-worker-01",
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.drive = drive
        self.engine_manager = engine_manager
        self.pre_video_qc = pre_video_qc or PreVideoQCGate()
        self.owner_notifier = owner_notifier
        self.adapters_registry: dict[str, DatasetAdapter] = dict(adapters_registry or {})
        self.worker_id = worker_id
        self._time_fn = time_fn
        self.notifications_sent: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # PERSISTENCIA DO INDICE E STATUS
    # ------------------------------------------------------------------

    def _load_index(self) -> MotorQueueIndex:
        if self.drive.exists(MotorQueuePaths.INDEX) or self.drive.exists(f"{MotorQueuePaths.INDEX}.bak"):
            return self.drive.read_model(MotorQueuePaths.INDEX, MotorQueueIndex)
        idx = MotorQueueIndex()
        self.drive.write_model_atomic(MotorQueuePaths.INDEX, idx, create_bak=False)
        return idx

    def _save_index(self, index: MotorQueueIndex) -> None:
        index.atualizado_em = utc_now_iso()
        self.drive.write_model_atomic(MotorQueuePaths.INDEX, index, create_bak=True)

    def _sort_key(self, job: MotorJobRecord) -> tuple[int, int, float, str, float]:
        # Menor chave = roda primeiro:
        # 1) pagante=True fura a fila (0 vs 1)
        # 2) prioridade explicita (1..10)
        # 3) prazo_iso mais proximo
        # 4) horario_agente_slot (prioridade suave)
        # 5) FIFO por criado_em_epoch
        pagante_rank = 0 if job.pagante else 1
        deadline_epoch = _parse_iso_epoch(job.prazo_iso)
        slot_key = job.horario_agente_slot or "99:99"
        return (pagante_rank, job.prioridade, deadline_epoch, slot_key, job.criado_em_epoch)

    def _ordered_pending_ids(self, index: MotorQueueIndex) -> list[str]:
        pending = [
            j
            for j in index.jobs.values()
            if j.status in (MotorJobStatus.ENFILEIRADO, MotorJobStatus.PAUSADO)
        ]
        pending.sort(key=self._sort_key)
        return [j.job_id for j in pending]

    def _write_status_snapshot(self, index: MotorQueueIndex, job: MotorJobRecord) -> dict[str, Any]:
        status_dict = self._build_status_dict(index, job)
        self.drive.write_text_atomic(
            MotorQueuePaths.status_file(job.job_id),
            json.dumps(status_dict, ensure_ascii=False, indent=2),
            create_bak=True,
        )
        return status_dict

    def _build_status_dict(self, index: MotorQueueIndex, job: MotorJobRecord) -> dict[str, Any]:
        pending_ids = self._ordered_pending_ids(index)
        if job.status == MotorJobStatus.RODANDO:
            posicao: int | None = 0
        elif job.job_id in pending_ids:
            posicao = pending_ids.index(job.job_id) + 1
        else:
            posicao = None

        now = self._time_fn()
        if job.iniciado_em_epoch is None:
            elapsed = 0.0
        elif job.finalizado_em_epoch is not None:
            elapsed = max(0.0, job.finalizado_em_epoch - job.iniciado_em_epoch)
        else:
            elapsed = max(0.0, now - job.iniciado_em_epoch)

        return {
            "job_id": job.job_id,
            "agente_dono": job.agente_dono,
            "tipo": job.tipo.value,
            "status": job.status.value,
            "posicao_fila": posicao,
            "etapa": job.etapa,
            "percentual": round(job.percentual, 1),
            "tempo_decorrido_seg": round(elapsed, 2),
            "prioridade": job.prioridade,
            "pagante": job.pagante,
            "prazo_iso": job.prazo_iso,
            "payload_hash": job.payload_hash,
            "etapas_concluidas": list(job.etapas_concluidas),
            "output_paths": list(job.output_paths),
            "dlq_path": job.dlq_path,
            "erro": job.erro,
            "atualizado_em": job.atualizado_em,
        }

    # ------------------------------------------------------------------
    # ENTRADA NA FILA (COM IDEMPOTENCIA POR HASH DO PAYLOAD)
    # ------------------------------------------------------------------

    def enqueue(self, request: MotorJobRequest | dict[str, Any]) -> EnqueueResult:
        """Enfileira pedido com idempotencia: se mesmo payload_hash ja existir, retorna job existente."""
        req = MotorJobRequest.model_validate(request)
        index = self._load_index()
        payload_hash = compute_payload_hash(
            agente_dono=req.agente_dono,
            tipo=req.tipo,
            payload=req.payload,
        )

        # Idempotencia: mesmo pedido nunca e enfileirado nem executado 2x
        existing_id = index.hash_to_job_id.get(payload_hash)
        if existing_id and existing_id in index.jobs:
            existing_job = index.jobs[existing_id]
            pending_ids = self._ordered_pending_ids(index)
            pos = (
                pending_ids.index(existing_id) + 1
                if existing_id in pending_ids
                else (0 if existing_job.status == MotorJobStatus.RODANDO else None)
            )
            return EnqueueResult(job=existing_job, deduplicated=True, posicao_fila=pos)

        job_id = (req.job_id or f"mjob-{req.tipo.value}-{uuid.uuid4().hex[:10]}").strip()
        if job_id in index.jobs:
            raise ValueError(f"job_id '{job_id}' ja existe na fila com outro payload.")

        now = self._time_fn()
        record = MotorJobRecord(
            job_id=job_id,
            agente_dono=req.agente_dono.strip(),
            tipo=req.tipo,
            payload=dict(req.payload),
            payload_hash=payload_hash,
            prioridade=req.prioridade,
            prazo_iso=req.prazo_iso,
            pagante=req.pagante,
            fura_fila_motivo=req.fura_fila_motivo,
            horario_agente_slot=req.horario_agente_slot,
            adapter_id=req.adapter_id,
            status=MotorJobStatus.ENFILEIRADO,
            etapa="enfileirado",
            percentual=0.0,
            criado_em_epoch=now,
        )
        index.jobs[job_id] = record
        index.hash_to_job_id[payload_hash] = job_id

        if req.pagante or req.fura_fila_motivo or (req.prazo_iso and req.prioridade <= 2):
            motivo = req.fura_fila_motivo or (
                "pedido_pagante" if req.pagante else f"prazo_urgente:{req.prazo_iso}"
            )
            index.fura_fila_log.append(
                FuraFilaAuditEntry(
                    job_id=job_id,
                    agente_dono=record.agente_dono,
                    motivo=motivo,
                    prioridade_efetiva=0 if req.pagante else req.prioridade,
                )
            )

        self.drive.write_model_atomic(MotorQueuePaths.request_file(job_id), record, create_bak=True)
        self._save_index(index)
        status_snap = self._write_status_snapshot(index, record)
        return EnqueueResult(
            job=record,
            deduplicated=False,
            posicao_fila=status_snap["posicao_fila"],
        )

    # ------------------------------------------------------------------
    # CONSULTAS DE STATUS E FILA
    # ------------------------------------------------------------------

    def get_status(self, job_id: str) -> dict[str, Any]:
        index = self._load_index()
        if job_id not in index.jobs:
            raise KeyError(f"Job '{job_id}' nao encontrado na fila unica do motor.")
        return self._build_status_dict(index, index.jobs[job_id])

    def list_queue(self) -> list[dict[str, Any]]:
        index = self._load_index()
        ordered_pending = self._ordered_pending_ids(index)
        rest = [
            jid
            for jid in sorted(index.jobs.keys())
            if jid not in ordered_pending
        ]
        return [self._build_status_dict(index, index.jobs[jid]) for jid in [*ordered_pending, *rest]]

    # ------------------------------------------------------------------
    # CHECKPOINT + NOTIFICACAO AO DONO
    # ------------------------------------------------------------------

    def _save_checkpoint(
        self,
        index: MotorQueueIndex,
        job: MotorJobRecord,
        *,
        etapa_atual: str,
        percentual: float,
    ) -> None:
        job.etapa = etapa_atual
        job.percentual = min(100.0, max(0.0, float(percentual)))
        job.atualizado_em = utc_now_iso()
        now = self._time_fn()

        ckpt = MotorJobCheckpoint(
            job_id=job.job_id,
            agente_dono=job.agente_dono,
            tipo=job.tipo,
            status=job.status,
            etapa_atual=etapa_atual,
            percentual=job.percentual,
            etapas_concluidas=list(job.etapas_concluidas),
            artifacts_parciais=dict(job.artifacts_parciais),
            ultimo_heartbeat_epoch=now,
        )
        self.drive.write_model_atomic(MotorQueuePaths.checkpoint_file(job.job_id), ckpt, create_bak=True)
        self._save_index(index)
        self._write_status_snapshot(index, job)

    def _notify_owner(self, job: MotorJobRecord) -> bool:
        payload = {
            "job_id": job.job_id,
            "agente_dono": job.agente_dono,
            "tipo": job.tipo.value,
            "status": job.status.value,
            "output_paths": list(job.output_paths),
            "dlq_path": job.dlq_path,
            "erro": job.erro,
            "atualizado_em": utc_now_iso(),
        }
        self.drive.write_text_atomic(
            MotorQueuePaths.owner_notification_file(job.job_id),
            json.dumps(payload, ensure_ascii=False, indent=2),
            create_bak=True,
        )
        self.notifications_sent.append(payload)
        if self.owner_notifier is not None:
            self.owner_notifier(job.agente_dono, payload)
        return True

    # ------------------------------------------------------------------
    # EXECUCAO DE UM JOB (LOCK UNICO + ONDAS SEQUENCIAIS + QC + DLQ)
    # ------------------------------------------------------------------

    def _resolve_adapter(self, adapter_id: str | None) -> DatasetAdapter | None:
        if not adapter_id:
            return None
        if adapter_id not in self.adapters_registry:
            raise ValueError(f"Adapter '{adapter_id}' nao registrado no motor.")
        return self.adapters_registry[adapter_id]

    def _plan_steps(self, job: MotorJobRecord) -> list[str]:
        if job.tipo == MotorJobTipo.VOZ:
            return ["preparar", "gerar_voz", "entregar_output"]
        if job.tipo == MotorJobTipo.IMAGEM:
            return ["preparar", "gerar_imagem", "qc_imagem", "entregar_output"]
        # VIDEO: sempre passa por qc_pre_video antes do Wan!
        has_anchor = bool(
            job.payload.get("anchor_image_b64")
            or job.payload.get("anchor_image_drive_path")
        )
        if has_anchor:
            return ["preparar", "qc_pre_video", "gerar_video", "entregar_output"]
        return ["preparar", "gerar_keyframe", "qc_pre_video", "gerar_video", "entregar_output"]

    def _load_anchor_bytes(self, job: MotorJobRecord) -> bytes:
        if "keyframe_drive_path" in job.artifacts_parciais:
            return self.drive.read_bytes(job.artifacts_parciais["keyframe_drive_path"])
        if job.payload.get("anchor_image_drive_path"):
            return self.drive.read_bytes(str(job.payload["anchor_image_drive_path"]))
        if job.payload.get("anchor_image_b64"):
            return base64.b64decode(str(job.payload["anchor_image_b64"]).encode("utf-8"))
        raise ValueError("Nenhuma imagem base/keyframe disponivel para validacao pre-video.")

    def process_next(
        self,
        *,
        stop_after_step: str | None = None,
        unload_between_waves: bool = True,
    ) -> ProcessResult | None:
        """Pega o proximo job prioritario da fila, adquire lock unico e executa em ondas sequenciais.

        `stop_after_step` permite simular pausa/interrupcao controlada em testes de checkpoint/retomada.
        """
        index = self._load_index()
        pending_ids = self._ordered_pending_ids(index)
        if not pending_ids:
            return None

        job_id = pending_ids[0]
        return self.process_job(
            job_id,
            stop_after_step=stop_after_step,
            unload_between_waves=unload_between_waves,
        )

    def process_job(
        self,
        job_id: str,
        *,
        stop_after_step: str | None = None,
        unload_between_waves: bool = True,
    ) -> ProcessResult:
        """Executa ou retoma um job especifico com lock unico, heartbeat, checkpoint e DLQ."""
        index = self._load_index()
        if job_id not in index.jobs:
            raise KeyError(f"Job '{job_id}' nao encontrado na fila.")
        job = index.jobs[job_id]

        # Idempotencia de execucao: job concluido nunca roda 2x
        if job.status == MotorJobStatus.CONCLUIDO:
            return ProcessResult(
                job_id=job.job_id,
                agente_dono=job.agente_dono,
                tipo=job.tipo,
                status=job.status,
                output_paths=list(job.output_paths),
                etapas_executadas_nesta_rodada=[],
                notified_owner=False,
            )

        # Lock unico: apenas 1 job por vez na placa
        self.drive.acquire_lock(
            job_id=job.job_id,
            owner_id=self.worker_id,
            mode="BATCH",
        )

        # Restaura checkpoint anterior se existir (retomada idempotente)
        ckpt_path = MotorQueuePaths.checkpoint_file(job.job_id)
        if self.drive.exists(ckpt_path) or self.drive.exists(f"{ckpt_path}.bak"):
            saved_ckpt = self.drive.read_model(ckpt_path, MotorJobCheckpoint)
            for done_step in saved_ckpt.etapas_concluidas:
                if done_step not in job.etapas_concluidas:
                    job.etapas_concluidas.append(done_step)
            job.artifacts_parciais.update(saved_ckpt.artifacts_parciais)

        steps = self._plan_steps(job)
        executed_now: list[str] = []
        current_step = "preparar"

        try:
            job.status = MotorJobStatus.RODANDO
            if job.iniciado_em_epoch is None:
                job.iniciado_em_epoch = self._time_fn()
            job.tentativas += 1
            self._save_checkpoint(index, job, etapa_atual=job.etapa, percentual=job.percentual)

            adapter = self._resolve_adapter(job.adapter_id)
            total_steps = len(steps)

            for idx_step, step in enumerate(steps, start=1):
                current_step = step
                if step in job.etapas_concluidas:
                    continue

                # Heartbeat antes de iniciar cada etapa pesada
                self.drive.refresh_heartbeat(self.worker_id)
                pct_start = round(((idx_step - 1) / total_steps) * 100.0, 1)
                self._save_checkpoint(index, job, etapa_atual=step, percentual=pct_start)

                if step == "preparar":
                    pass

                elif step == "gerar_voz":
                    res = self.engine_manager.run_wave(
                        EngineKind.VOZ,
                        job.payload,
                        adapter=adapter,
                        unload_after=unload_between_waves,
                    )
                    out_path = MotorQueuePaths.output_file(job.job_id, res["artifact_name"])
                    self.drive.write_bytes_atomic(out_path, res["artifact_bytes"], create_bak=True)
                    job.artifacts_parciais["primary_output"] = out_path

                elif step == "gerar_imagem":
                    res = self.engine_manager.run_wave(
                        EngineKind.IMAGEM,
                        job.payload,
                        adapter=adapter,
                        unload_after=unload_between_waves,
                    )
                    out_path = MotorQueuePaths.output_file(job.job_id, res["artifact_name"])
                    self.drive.write_bytes_atomic(out_path, res["artifact_bytes"], create_bak=True)
                    job.artifacts_parciais["primary_output"] = out_path

                elif step == "qc_imagem":
                    img_path = job.artifacts_parciais["primary_output"]
                    img_bytes = self.drive.read_bytes(img_path)
                    qc_res = self.pre_video_qc.evaluate_and_prepare(
                        img_bytes,
                        context={"job_id": job.job_id, "tipo": "imagem"},
                        raise_on_failure=True,
                    )
                    if qc_res.corrections_applied > 0:
                        self.drive.write_bytes_atomic(img_path, qc_res.final_image_bytes, create_bak=True)
                    qc_path = MotorQueuePaths.output_file(job.job_id, "image_qc_report.json")
                    self.drive.write_text_atomic(
                        qc_path,
                        json.dumps(qc_res.to_dict(), ensure_ascii=False, indent=2),
                        create_bak=True,
                    )
                    job.artifacts_parciais["qc_report"] = qc_path

                elif step == "gerar_keyframe":
                    # Onda de imagem -> descarrega VRAM antes de passar para QC/Wan
                    res = self.engine_manager.run_wave(
                        EngineKind.IMAGEM,
                        job.payload,
                        adapter=None,
                        unload_after=True,
                    )
                    kf_path = MotorQueuePaths.output_file(job.job_id, "keyframe_pre_wan.png")
                    self.drive.write_bytes_atomic(kf_path, res["artifact_bytes"], create_bak=True)
                    job.artifacts_parciais["keyframe_drive_path"] = kf_path

                elif step == "qc_pre_video":
                    # Camada obrigatoria de QC/correcao ANTES de carregar o Wan
                    anchor_bytes = self._load_anchor_bytes(job)
                    qc_res = self.pre_video_qc.evaluate_and_prepare(
                        anchor_bytes,
                        context={"job_id": job.job_id, "tipo": "video"},
                        raise_on_failure=True,
                    )
                    approved_kf_path = MotorQueuePaths.output_file(job.job_id, "keyframe_qc_aprovado.png")
                    self.drive.write_bytes_atomic(
                        approved_kf_path,
                        qc_res.final_image_bytes,
                        create_bak=True,
                    )
                    qc_report_path = MotorQueuePaths.output_file(job.job_id, "pre_video_qc_report.json")
                    self.drive.write_text_atomic(
                        qc_report_path,
                        json.dumps(qc_res.to_dict(), ensure_ascii=False, indent=2),
                        create_bak=True,
                    )
                    job.artifacts_parciais["approved_anchor_path"] = approved_kf_path
                    job.artifacts_parciais["qc_report"] = qc_report_path

                elif step == "gerar_video":
                    approved_anchor_path = job.artifacts_parciais["approved_anchor_path"]
                    approved_anchor_bytes = self.drive.read_bytes(approved_anchor_path)
                    video_payload = dict(job.payload)
                    video_payload["anchor_image_bytes"] = approved_anchor_bytes
                    res = self.engine_manager.run_wave(
                        EngineKind.VIDEO,
                        video_payload,
                        adapter=adapter,
                        unload_after=unload_between_waves,
                    )
                    out_path = MotorQueuePaths.output_file(job.job_id, res["artifact_name"])
                    self.drive.write_bytes_atomic(out_path, res["artifact_bytes"], create_bak=True)
                    job.artifacts_parciais["primary_output"] = out_path

                elif step == "entregar_output":
                    outputs: list[str] = []
                    for key in ("primary_output", "approved_anchor_path", "qc_report"):
                        p = job.artifacts_parciais.get(key)
                        if p and p not in outputs:
                            outputs.append(p)
                    manifest_path = MotorQueuePaths.output_file(job.job_id, "result_manifest.json")
                    manifest_payload = {
                        "job_id": job.job_id,
                        "agente_dono": job.agente_dono,
                        "tipo": job.tipo.value,
                        "outputs": outputs,
                        "payload_hash": job.payload_hash,
                        "concluido_em": utc_now_iso(),
                    }
                    self.drive.write_text_atomic(
                        manifest_path,
                        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
                        create_bak=True,
                    )
                    outputs.append(manifest_path)
                    job.output_paths = outputs

                job.etapas_concluidas.append(step)
                executed_now.append(step)
                pct_done = round((idx_step / total_steps) * 100.0, 1)
                self._save_checkpoint(index, job, etapa_atual=step, percentual=pct_done)

                if stop_after_step is not None and step == stop_after_step and idx_step < total_steps:
                    job.status = MotorJobStatus.PAUSADO
                    self._save_checkpoint(index, job, etapa_atual=f"pausado_apos_{step}", percentual=pct_done)
                    return ProcessResult(
                        job_id=job.job_id,
                        agente_dono=job.agente_dono,
                        tipo=job.tipo,
                        status=job.status,
                        output_paths=list(job.output_paths),
                        etapas_executadas_nesta_rodada=executed_now,
                        notified_owner=False,
                    )

            job.status = MotorJobStatus.CONCLUIDO
            job.finalizado_em_epoch = self._time_fn()
            self._save_checkpoint(index, job, etapa_atual="concluido", percentual=100.0)
            notified = self._notify_owner(job)
            return ProcessResult(
                job_id=job.job_id,
                agente_dono=job.agente_dono,
                tipo=job.tipo,
                status=job.status,
                output_paths=list(job.output_paths),
                etapas_executadas_nesta_rodada=executed_now,
                notified_owner=notified,
            )

        except Exception as exc:
            # Falha -> DLQ sem travar a fila
            qc_dict = exc.result.to_dict() if isinstance(exc, ImageQCFailedError) else None
            dlq_rec = MotorDLQRecord(
                job_id=job.job_id,
                agente_dono=job.agente_dono,
                tipo=job.tipo,
                etapa_falha=current_step,
                erro=str(exc),
                tentativas=job.tentativas,
                qc_report=qc_dict,
            )
            dlq_path = MotorQueuePaths.dlq_file(job.job_id)
            self.drive.write_model_atomic(dlq_path, dlq_rec, create_bak=True)

            job.status = MotorJobStatus.DLQ
            job.dlq_path = dlq_path
            job.erro = str(exc)
            job.finalizado_em_epoch = self._time_fn()
            self._save_checkpoint(index, job, etapa_atual=f"dlq:{current_step}", percentual=job.percentual)
            notified = self._notify_owner(job)
            return ProcessResult(
                job_id=job.job_id,
                agente_dono=job.agente_dono,
                tipo=job.tipo,
                status=job.status,
                output_paths=list(job.output_paths),
                dlq_path=dlq_path,
                erro=str(exc),
                etapas_executadas_nesta_rodada=executed_now,
                notified_owner=notified,
            )

        finally:
            try:
                if unload_between_waves:
                    self.engine_manager.unload_current()
            finally:
                try:
                    self.drive.release_lock(self.worker_id)
                except LockConflictError:
                    pass

    def process_all(self, *, unload_between_waves: bool = True) -> list[ProcessResult]:
        """Processa sequencialmente toda a fila pendente (um job por vez); DLQ nao trava o proximo."""
        results: list[ProcessResult] = []
        while True:
            res = self.process_next(unload_between_waves=unload_between_waves)
            if res is None:
                break
            results.append(res)
        return results
