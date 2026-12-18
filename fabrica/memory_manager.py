"""Gerenciador de Memoria Persistente em 3 Camadas e Sobrevivencia (Watchdog 11h15m).

Responsabilidades:
1. Hidratacao preguicosa no boot (StudioBrain + JobMemory + ultimo frame via Lazy Pull).
2. Checkpoint incremental atomico (.bak) a cada cena/take aprovado e transicao de estado.
3. Compactacao automatica (Rolling Summary) acima de 15 itens em o_que_deu_certo ou
   o_que_deu_errado_e_evitar -> consolida em 5-8 regras objetivas e arquiva bruto em archive_log.jsonl.
4. Promocao de aprendizados recorrentes para studio_brain.json.
5. Watchdog de 11h15m (40.500s) + handlers de SIGTERM e atexit para flush limpo sem perda de trabalho.
"""

from __future__ import annotations

import atexit
from pathlib import Path
import signal
import time
from typing import Any, Callable

from drive_bus import DriveBus, DrivePaths, LazyPullContext
from schemas import (
    CenaStatus,
    EstadoVisualAtual,
    FilaCenasMemory,
    JobManifest,
    JobMemory,
    JobStateMachine,
    JobStatus,
    PonteiroRetomada,
    StudioBrain,
    utc_now_iso,
)

CompactorFn = Callable[[list[str], str], list[str]]


def default_rule_compactor(items: list[str], category: str) -> list[str]:
    """Consolidador deterministico que sintetiza >15 itens em 5 a 8 regras objetivas sem duplicatas."""
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in items:
        norm = " ".join(raw.strip().split())
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            deduped.append(norm)

    if len(deduped) <= 8:
        if len(deduped) >= 5:
            return deduped
        # Se muitos itens eram identicos, preserva os unicos mais resumo de frequencia
        padded = list(deduped)
        padded.append(f"[{category}] Padrao consolidado a partir de {len(items)} observacoes da sessao")
        return padded[:8]

    # Agrupa deterministicamente em 6 buckets equilibrados (entre 5 e 8 regras)
    target_buckets = 6
    rules: list[str] = []
    chunk_size = max(1, (len(deduped) + target_buckets - 1) // target_buckets)
    for idx in range(0, len(deduped), chunk_size):
        chunk = deduped[idx : idx + chunk_size]
        if len(chunk) == 1:
            rules.append(chunk[0][:180])
        else:
            lead = chunk[0][:110]
            tail = chunk[-1][:65]
            rules.append(f"{lead} (+{len(chunk) - 1} correlatos, ex.: {tail})")
    return rules[:8]


class MemoryManager:
    """Coordena studio_brain.json, job_memory.json, archive_log.jsonl e Watchdog de sessao."""

    WATCHDOG_LIMIT_SECONDS = 11 * 3600 + 15 * 60  # 11h15m = 40.500s
    ROLLING_SUMMARY_THRESHOLD = 15

    def __init__(
        self,
        drive: DriveBus,
        *,
        owner_id: str,
        staging_dir: str | Path,
        watchdog_limit_seconds: float = WATCHDOG_LIMIT_SECONDS,
        time_fn: Callable[[], float] = time.time,
        compactor_fn: CompactorFn | None = None,
        register_signal_handlers: bool = False,
    ) -> None:
        self.drive = drive
        self.owner_id = owner_id
        self.staging_dir = Path(staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.watchdog_limit_seconds = watchdog_limit_seconds
        self._time_fn = time_fn
        self._session_start_epoch = self._time_fn()
        self._compactor_fn = compactor_fn or default_rule_compactor

        self.context: LazyPullContext | None = None
        self.studio_brain: StudioBrain = StudioBrain()
        self.manifest: JobManifest | None = None
        self.job_memory: JobMemory | None = None
        self._pending_universal_lessons: list[str] = []
        self._shutdown_requested = False
        self._cleanly_closed = False

        if register_signal_handlers:
            self.install_lifecycle_handlers()

    # ------------------------------------------------------------------
    # BOOT E HIDRATACAO
    # ------------------------------------------------------------------

    def boot_job(self, job_id: str) -> LazyPullContext:
        """Hidrata sessao via Lazy Pull e inicializa ou retoma JobMemory."""
        self._cleanly_closed = False
        self._shutdown_requested = False
        ctx = self.drive.lazy_pull_job_context(job_id, self.staging_dir)
        self.context = ctx
        self.studio_brain = ctx.studio_brain
        self.manifest = ctx.manifest

        if ctx.job_memory is not None:
            self.job_memory = ctx.job_memory
        else:
            scene_ids = [c.cena_id for c in ctx.manifest.cenas]
            self.job_memory = JobMemory(
                job_id=job_id,
                status=JobStatus.RECEBIDO,
                resumo_executivo_atual="Job hidratado no boot; pronto para iniciar.",
                fila_cenas=FilaCenasMemory(pendentes=scene_ids),
                estados_cenas={cid: CenaStatus.PENDENTE for cid in scene_ids},
                ponteiro_retomada=PonteiroRetomada(
                    proxima_onda=0,
                    proxima_cena=scene_ids[0] if scene_ids else None,
                    proximo_take=1,
                ),
            )
            self.flush_job_memory()
            ctx.job_memory = self.job_memory
        return ctx

    def sync_manifest_scenes(self, manifest: JobManifest) -> None:
        """Atualiza fila_cenas quando o gap_analyzer gera cenas novas a partir de briefing_bruto."""
        self.manifest = manifest
        mem = self._require_memory()
        existing_known = (
            set(mem.fila_cenas.concluidas)
            | set(mem.fila_cenas.pendentes)
            | set(mem.fila_cenas.revisao_humana_dlq)
            | ({mem.fila_cenas.em_andamento} if mem.fila_cenas.em_andamento else set())
        )
        for cena in manifest.cenas:
            if cena.cena_id not in existing_known:
                mem.fila_cenas.pendentes.append(cena.cena_id)
            if cena.cena_id not in mem.estados_cenas:
                mem.estados_cenas[cena.cena_id] = CenaStatus.PENDENTE
        if mem.ponteiro_retomada.proxima_cena is None and manifest.cenas:
            mem.ponteiro_retomada.proxima_cena = manifest.cenas[0].cena_id
        self.flush_job_memory()

    # ------------------------------------------------------------------
    # TRANSICOES DE ESTADO E CHECKPOINTS ATOMICOS
    # ------------------------------------------------------------------

    def transition_status(self, target: JobStatus, *, resumo: str | None = None, proxima_onda: int | None = None) -> None:
        mem = self._require_memory()
        JobStateMachine.validate_transition(mem.status, target)
        mem.status = target
        if resumo:
            mem.resumo_executivo_atual = resumo
        if proxima_onda is not None:
            mem.ponteiro_retomada.proxima_onda = proxima_onda
        self.flush_job_memory()

    def checkpoint_audio(self, cena_id: str, drive_audio_path: str) -> None:
        mem = self._require_memory()
        mem.audios_gerados[cena_id] = drive_audio_path
        if mem.estados_cenas.get(cena_id) == CenaStatus.PENDENTE:
            mem.estados_cenas[cena_id] = CenaStatus.AUDIO_PRONTO
        self.flush_job_memory()

    def checkpoint_keyframe(self, cena_id: str, drive_keyframe_path: str, *, anchor_meta: dict[str, Any] | None = None) -> None:
        mem = self._require_memory()
        mem.keyframes_aprovados[cena_id] = drive_keyframe_path
        mem.estados_cenas[cena_id] = CenaStatus.KEYFRAME_PRONTO
        if anchor_meta:
            mem.ancoras_visuais_travadas[cena_id] = anchor_meta
        self.flush_job_memory()

    def checkpoint_take_approved(
        self,
        *,
        cena_id: str,
        take_id: str,
        drive_take_path: str,
        drive_last_frame_path: str | None,
        tentativas_usadas: int,
        proxima_cena: str | None,
        proximo_take: int,
        estado_visual: EstadoVisualAtual | None = None,
        sucesso_nota: str | None = None,
    ) -> None:
        mem = self._require_memory()
        mem.takes_aprovados[take_id] = drive_take_path
        mem.tentativas_por_take[take_id] = tentativas_usadas
        mem.fila_cenas.em_andamento = cena_id
        if cena_id in mem.fila_cenas.pendentes:
            mem.fila_cenas.pendentes.remove(cena_id)
        mem.estados_cenas[cena_id] = CenaStatus.EM_ANDAMENTO
        if estado_visual is not None:
            mem.estado_visual_atual = estado_visual
        if drive_last_frame_path is not None:
            mem.ponteiro_retomada.arquivo_ultimo_frame_drive = drive_last_frame_path
        mem.ponteiro_retomada.proxima_cena = proxima_cena
        mem.ponteiro_retomada.proximo_take = proximo_take
        if sucesso_nota:
            self.record_what_worked(sucesso_nota, flush=False)
        self.maybe_compact_memory(flush=False)
        self.flush_job_memory()

    def checkpoint_scene_completed(self, cena_id: str, *, via_dlq: bool = False, proxima_cena: str | None = None) -> None:
        mem = self._require_memory()
        if cena_id in mem.fila_cenas.pendentes:
            mem.fila_cenas.pendentes.remove(cena_id)
        if mem.fila_cenas.em_andamento == cena_id:
            mem.fila_cenas.em_andamento = None

        if via_dlq:
            if cena_id not in mem.fila_cenas.revisao_humana_dlq:
                mem.fila_cenas.revisao_humana_dlq.append(cena_id)
            mem.estados_cenas[cena_id] = CenaStatus.REVISAO_HUMANA_DLQ
        else:
            if cena_id not in mem.fila_cenas.concluidas:
                mem.fila_cenas.concluidas.append(cena_id)
            mem.estados_cenas[cena_id] = CenaStatus.CONCLUIDA

        mem.ponteiro_retomada.proxima_cena = proxima_cena
        mem.ponteiro_retomada.proximo_take = 1
        mem.resumo_executivo_atual = (
            f"Cena {cena_id} finalizada ({'DLQ' if via_dlq else 'APROVADA'}). "
            f"Concluidas={len(mem.fila_cenas.concluidas)}, Pendentes={len(mem.fila_cenas.pendentes)}."
        )
        self.flush_job_memory()

    def checkpoint_lipsync_applied(self, take_id: str, drive_take_path: str) -> None:
        mem = self._require_memory()
        mem.takes_aprovados[take_id] = drive_take_path
        if take_id not in mem.takes_lipsync_aplicado:
            mem.takes_lipsync_aplicado.append(take_id)
        self.flush_job_memory()

    # ------------------------------------------------------------------
    # REGISTRO DE APRENDIZADOS, COMPACTACAO ROLLING SUMMARY E PROMOCAO
    # ------------------------------------------------------------------

    def record_what_worked(self, note: str, *, flush: bool = True) -> None:
        mem = self._require_memory()
        mem.o_que_deu_certo.append(note.strip())
        self.maybe_compact_memory(flush=False)
        if flush:
            self.flush_job_memory()

    def record_what_failed(
        self,
        note: str,
        *,
        promote_to_global: bool = False,
        global_rule_text: str | None = None,
        model_slot: str = "video",
        flush: bool = True,
    ) -> None:
        mem = self._require_memory()
        mem.o_que_deu_errado_e_evitar.append(note.strip())
        if promote_to_global:
            lesson = (global_rule_text or note).strip()
            self.promote_lesson_to_studio_brain(lesson, model_slot=model_slot)
        self.maybe_compact_memory(flush=False)
        if flush:
            self.flush_job_memory()

    def maybe_compact_memory(self, *, flush: bool = True) -> bool:
        """Compacta listas acima de 15 itens em 5 a 8 regras e arquiva historico em archive_log.jsonl."""
        mem = self._require_memory()
        compacted = False

        if len(mem.o_que_deu_certo) > self.ROLLING_SUMMARY_THRESHOLD:
            raw_items = list(mem.o_que_deu_certo)
            mem.o_que_deu_certo = self._compactor_fn(raw_items, "o_que_deu_certo")
            self.drive.append_jsonl(
                DrivePaths.archive_log(mem.job_id),
                {
                    "timestamp": utc_now_iso(),
                    "campo": "o_que_deu_certo",
                    "itens_arquivados": raw_items,
                    "regras_consolidadas": mem.o_que_deu_certo,
                },
            )
            compacted = True

        if len(mem.o_que_deu_errado_e_evitar) > self.ROLLING_SUMMARY_THRESHOLD:
            raw_err = list(mem.o_que_deu_errado_e_evitar)
            mem.o_que_deu_errado_e_evitar = self._compactor_fn(raw_err, "o_que_deu_errado_e_evitar")
            self.drive.append_jsonl(
                DrivePaths.archive_log(mem.job_id),
                {
                    "timestamp": utc_now_iso(),
                    "campo": "o_que_deu_errado_e_evitar",
                    "itens_arquivados": raw_err,
                    "regras_consolidadas": mem.o_que_deu_errado_e_evitar,
                },
            )
            compacted = True

        if compacted:
            mem.compactacoes_realizadas += 1
            if flush:
                self.flush_job_memory()
        return compacted

    def promote_lesson_to_studio_brain(self, lesson: str, *, model_slot: str = "video") -> bool:
        cleaned = lesson.strip()
        if not cleaned:
            return False
        changed = False
        if cleaned not in self.studio_brain.licoes_universais:
            self.studio_brain.licoes_universais.append(cleaned)
            changed = True
        slot_rules = self.studio_brain.regras_por_modelo.setdefault(model_slot, [])
        if cleaned not in slot_rules:
            slot_rules.append(cleaned)
            changed = True
        if changed:
            self._pending_universal_lessons.append(cleaned)
            self.flush_studio_brain()
        return changed

    def build_compact_crew_slice(self) -> dict[str, Any]:
        """Retorna fatia enxuta (<1.500 tokens) para injetar na cuda:1 sem estourar contexto."""
        mem = self._require_memory()
        return {
            "resumo": mem.resumo_executivo_atual[:300],
            "estado_visual": mem.estado_visual_atual.model_dump(),
            "o_que_deu_certo": mem.o_que_deu_certo[-8:],
            "o_que_evitar": mem.o_que_deu_errado_e_evitar[-8:],
            "regras_studio_video": self.studio_brain.regras_por_modelo.get("video", [])[-6:],
            "licoes_universais": self.studio_brain.licoes_universais[-6:],
        }

    # ------------------------------------------------------------------
    # PERSISTENCIA ATOMICA E WATCHDOG DE 11H15M / SIGTERM / ATEXIT
    # ------------------------------------------------------------------

    def flush_job_memory(self) -> None:
        mem = self._require_memory()
        mem.atualizado_em = utc_now_iso()
        self.drive.write_model_atomic(DrivePaths.job_memory(mem.job_id), mem, create_bak=True)

    def flush_studio_brain(self) -> None:
        self.studio_brain.atualizado_em = utc_now_iso()
        self.drive.write_model_atomic(DrivePaths.STUDIO_BRAIN, self.studio_brain, create_bak=True)

    def elapsed_session_seconds(self) -> float:
        return max(0.0, self._time_fn() - self._session_start_epoch)

    def should_pause_for_watchdog(self) -> bool:
        return self._shutdown_requested or (self.elapsed_session_seconds() >= self.watchdog_limit_seconds)

    def request_graceful_pause(self, reason: str = "Limite preventivo Watchdog 11h15m atingido") -> None:
        """Executa flush completo, marca PAUSADO_LIMITE_12H e libera session_lock.json."""
        self._shutdown_requested = True
        if self._cleanly_closed:
            return
        if self.job_memory is not None:
            if self.job_memory.status not in (
                JobStatus.CONCLUIDO,
                JobStatus.CONCLUIDO_COM_DLQ,
                JobStatus.ERRO_FATAL,
                JobStatus.PAUSADO_LIMITE_12H,
            ):
                self.job_memory.status = JobStatus.PAUSADO_LIMITE_12H
                self.job_memory.resumo_executivo_atual = f"Sessao pausada com seguranca: {reason}"
            self.flush_job_memory()
        self.flush_studio_brain()
        try:
            self.drive.release_lock(self.owner_id)
        except Exception:
            pass
        self._cleanly_closed = True

    def mark_clean_completion(self) -> None:
        """Finaliza ciclo normal liberando lock sem sobrescrever status CONCLUIDO."""
        if self.job_memory is not None:
            self.flush_job_memory()
        self.flush_studio_brain()
        try:
            self.drive.release_lock(self.owner_id)
        except Exception:
            pass
        self._cleanly_closed = True

    def install_lifecycle_handlers(self) -> None:
        atexit.register(self._atexit_handler)
        try:
            signal.signal(signal.SIGTERM, self._sigterm_handler)
        except (ValueError, OSError):
            # Ignorado caso chamado fora da main thread
            pass

    def _sigterm_handler(self, signum: int, frame: Any) -> None:
        self.request_graceful_pause(reason=f"Sinal SIGTERM ({signum}) recebido pelo kernel Kaggle")

    def _atexit_handler(self) -> None:
        if not self._cleanly_closed and self.job_memory is not None:
            self.request_graceful_pause(reason="Encerramento de processo (atexit)")

    def consume_promoted_lessons(self) -> list[str]:
        out = list(self._pending_universal_lessons)
        return out

    def _require_memory(self) -> JobMemory:
        if self.job_memory is None:
            raise RuntimeError("JobMemory ainda nao inicializada. Chame boot_job(job_id) primeiro.")
        return self.job_memory
