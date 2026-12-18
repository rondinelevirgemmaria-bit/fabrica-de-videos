"""Barramento de estado e persistencia no Google Drive (Fonte Unica da Verdade).

Implementa:
- Leitura segura de segredos via variaveis de ambiente ou Kaggle Secrets (zero segredo hardcoded)
- Interface DriveBackend com LocalDriveBackend (testes/execucao offline) e GoogleDriveServiceAccountBackend
- Escrita atomica (.tmp -> destino) com backup previo (.bak) e recuperacao automatica contra corrupcao
- Trava distribuida session_lock.json com TTL de 10 min e heartbeat de 5 min
- Hidratacao preguicosa (Lazy Pull): baixa apenas metadados + ultimo frame necessario para retomar
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, TypeVar

from schemas import (
    ContractModel,
    JobManifest,
    JobMemory,
    KaggleEndpointInfo,
    PlanoLacunas,
    SessionLock,
    StudioBrain,
    TimelinePlan,
    ValidationError,
)

TContract = TypeVar("TContract", bound=ContractModel)


class DriveError(RuntimeError):
    """Erro base de operacao no barramento Drive."""


class LockConflictError(DriveError):
    """Disparado quando outra sessao ativa detem session_lock.json dentro do TTL."""


class SecretNotFoundError(DriveError):
    """Disparado quando um segredo obrigatorio nao foi configurado no ambiente/Kaggle."""


def get_secret(name: str, *, required: bool = False, default: str | None = None) -> str | None:
    """Busca segredo em os.environ ou no UserSecretsClient do Kaggle sem jamais expor tokens no codigo."""
    val = os.environ.get(name)
    if val is not None and val.strip():
        return val.strip()
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        client = UserSecretsClient()
        secret_val = client.get_secret(name)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass

    if required and not default:
        raise SecretNotFoundError(
            f"Segredo obrigatorio '{name}' ausente em variaveis de ambiente e Kaggle Secrets."
        )
    return default


def normalize_drive_path(drive_path: str) -> str:
    """Normaliza caminhos logicos do Drive (ex.: '/01_FILA/job1/job_manifest.json')."""
    cleaned = "/" + "/".join(part for part in drive_path.replace("\\", "/").split("/") if part and part != ".")
    if ".." in cleaned.split("/"):
        raise DriveError(f"Path traversal proibido no barramento Drive: {drive_path!r}")
    return cleaned


class DrivePaths:
    """Mapa canonico da estrutura de pastas no Google Drive (Secao 3 da Arquitetura Mestre)."""

    CONTROLE = "/00_CONTROLE"
    MEMORIA_STUDIO = "/00_MEMORIA_STUDIO"
    FILA = "/01_FILA"
    AUDIO = "/02_AUDIO"
    KEYFRAMES = "/03_KEYFRAMES"
    TAKES_APROVADOS = "/04_TAKES_APROVADOS"
    FINAL = "/05_FINAL"
    ERROS_DLQ = "/99_ERROS"

    SESSION_LOCK = f"{CONTROLE}/session_lock.json"
    KAGGLE_ENDPOINT = f"{CONTROLE}/kaggle_endpoint.json"
    STUDIO_BRAIN = f"{MEMORIA_STUDIO}/studio_brain.json"
    VOZES_CATALOGO = f"{MEMORIA_STUDIO}/vozes_padrao_catalogo.json"

    @classmethod
    def job_fila_dir(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}"

    @classmethod
    def job_manifest(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}/job_manifest.json"

    @classmethod
    def plano_lacunas(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}/plano_lacunas.json"

    @classmethod
    def timeline_plan(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}/timeline_plan.json"

    @classmethod
    def job_asset(cls, job_id: str, asset_relpath: str) -> str:
        rel = asset_relpath.lstrip("/")
        if rel.startswith("assets/"):
            return f"{cls.FILA}/{job_id}/{rel}"
        return f"{cls.FILA}/{job_id}/assets/{rel}"

    @classmethod
    def job_memory(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}/memory/job_memory.json"

    @classmethod
    def archive_log(cls, job_id: str) -> str:
        return f"{cls.FILA}/{job_id}/memory/archive_log.jsonl"

    @classmethod
    def cena_audio(cls, job_id: str, cena_id: str) -> str:
        return f"{cls.AUDIO}/{job_id}/{cena_id}.wav"

    @classmethod
    def cena_keyframe(cls, job_id: str, cena_id: str) -> str:
        return f"{cls.KEYFRAMES}/{job_id}/{cena_id}_keyframe.png"

    @classmethod
    def contact_sheet(cls, job_id: str) -> str:
        return f"{cls.KEYFRAMES}/{job_id}/contact_sheet.jpg"

    @classmethod
    def take_video(cls, job_id: str, take_id: str) -> str:
        return f"{cls.TAKES_APROVADOS}/{job_id}/{take_id}.mp4"

    @classmethod
    def take_last_frame(cls, job_id: str, take_id: str) -> str:
        return f"{cls.TAKES_APROVADOS}/{job_id}/{take_id}_last_frame.png"

    @classmethod
    def video_final(cls, job_id: str) -> str:
        return f"{cls.FINAL}/{job_id}/video_final.mp4"

    @classmethod
    def relatorio_execucao(cls, job_id: str) -> str:
        return f"{cls.FINAL}/{job_id}/relatorio_execucao.json"

    @classmethod
    def post_mortem(cls, job_id: str) -> str:
        return f"{cls.FINAL}/{job_id}/post_mortem_producao.json"

    @classmethod
    def dlq_best_take(cls, job_id: str, take_id: str) -> str:
        return f"{cls.ERROS_DLQ}/{job_id}/{take_id}_melhor_tentativa.mp4"

    @classmethod
    def dlq_legacy_best_take(cls, job_id: str) -> str:
        return f"{cls.ERROS_DLQ}/{job_id}/melhor_tentativa.mp4"

    @classmethod
    def dlq_rca_log(cls, job_id: str, take_id: str | None = None) -> str:
        if take_id:
            return f"{cls.ERROS_DLQ}/{job_id}/{take_id}_rca_log.json"
        return f"{cls.ERROS_DLQ}/{job_id}/rca_log.json"


class DriveBackend(ABC):
    """Contrato abstrato de armazenamento para isolar API do Google Drive."""

    @abstractmethod
    def exists(self, drive_path: str) -> bool:
        """Retorna True se o arquivo ou diretorio existe."""

    @abstractmethod
    def read_bytes(self, drive_path: str) -> bytes:
        """Baixa os bytes completos do arquivo."""

    @abstractmethod
    def write_bytes_raw(self, drive_path: str, data: bytes) -> None:
        """Grava bytes de forma atomica no backend."""

    @abstractmethod
    def copy_file(self, src_drive_path: str, dst_drive_path: str) -> None:
        """Copia arquivo dentro do Drive."""

    @abstractmethod
    def delete_file(self, drive_path: str) -> None:
        """Remove arquivo se existir."""

    @abstractmethod
    def list_dir(self, drive_dir: str) -> list[str]:
        """Lista nomes imediatos (arquivos ou subpastas) dentro de drive_dir."""


class LocalDriveBackend(DriveBackend):
    """Implementacao local em disco do Drive para testes, simulacao offline e validacao sem rede."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.read_log: list[str] = []
        self.write_log: list[str] = []
        self._lock = threading.RLock()
        self.ensure_base_folders()

    def ensure_base_folders(self) -> None:
        for folder in (
            DrivePaths.CONTROLE,
            DrivePaths.MEMORIA_STUDIO,
            DrivePaths.FILA,
            DrivePaths.AUDIO,
            DrivePaths.KEYFRAMES,
            DrivePaths.TAKES_APROVADOS,
            DrivePaths.FINAL,
            DrivePaths.ERROS_DLQ,
        ):
            self._resolve(folder).mkdir(parents=True, exist_ok=True)

    def _resolve(self, drive_path: str) -> Path:
        norm = normalize_drive_path(drive_path)
        target = (self.root_dir / norm.lstrip("/")).resolve()
        if self.root_dir not in (target, *target.parents):
            raise DriveError(f"Acesso fora da raiz do Drive bloqueado: {drive_path}")
        return target

    def exists(self, drive_path: str) -> bool:
        return self._resolve(drive_path).exists()

    def read_bytes(self, drive_path: str) -> bytes:
        norm = normalize_drive_path(drive_path)
        target = self._resolve(norm)
        if not target.is_file():
            raise FileNotFoundError(f"Arquivo inexistente no Drive: {norm}")
        with self._lock:
            self.read_log.append(norm)
            return target.read_bytes()

    def write_bytes_raw(self, drive_path: str, data: bytes) -> None:
        norm = normalize_drive_path(drive_path)
        target = self._resolve(norm)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
            with open(tmp_path, "wb") as fp:
                fp.write(data)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, target)
            self.write_log.append(norm)

    def copy_file(self, src_drive_path: str, dst_drive_path: str) -> None:
        src = self._resolve(src_drive_path)
        if not src.is_file():
            raise FileNotFoundError(f"Origem inexistente para copia: {src_drive_path}")
        with self._lock:
            payload = src.read_bytes()
        self.write_bytes_raw(dst_drive_path, payload)

    def delete_file(self, drive_path: str) -> None:
        target = self._resolve(drive_path)
        with self._lock:
            if target.is_file():
                target.unlink()

    def list_dir(self, drive_dir: str) -> list[str]:
        target = self._resolve(drive_dir)
        if not target.is_dir():
            return []
        return sorted(p.name for p in target.iterdir() if not p.name.startswith("."))


class GoogleDriveServiceAccountBackend(DriveBackend):
    """Adapter real para Google Drive v3 autenticado via Service Account (GDRIVE_SERVICE_ACCOUNT_B64).

    Importa bibliotecas Google apenas sob demanda no Kaggle; jamais e instanciado em testes offline.
    """

    SCOPES = ("https://www.googleapis.com/auth/drive",)

    def __init__(
        self,
        root_folder_id: str,
        *,
        service_account_b64: str | None = None,
        drive_service: Any | None = None,
    ) -> None:
        if not root_folder_id or not root_folder_id.strip():
            raise DriveError("root_folder_id da pasta Fabrica_Video_Autonoma e obrigatorio.")
        self.root_folder_id = root_folder_id.strip()
        self._folder_cache: dict[str, str] = {"/": self.root_folder_id}
        if drive_service is not None:
            self._service = drive_service
        else:
            b64_payload = service_account_b64 or get_secret("GDRIVE_SERVICE_ACCOUNT_B64", required=True)
            assert b64_payload is not None
            self._service = self._build_service_from_b64(b64_payload)

    @classmethod
    def _build_service_from_b64(cls, b64_payload: str) -> Any:
        try:
            raw_json = base64.b64decode(b64_payload.encode("utf-8")).decode("utf-8")
            sa_info = json.loads(raw_json)
        except Exception as exc:
            raise DriveError("Falha ao decodificar GDRIVE_SERVICE_ACCOUNT_B64.") from exc
        try:
            from google.oauth2 import service_account  # type: ignore[import-not-found]
            from googleapiclient.discovery import build  # type: ignore[import-not-found]
        except ImportError as exc:
            raise DriveError(
                "google-api-python-client / google-auth nao instalados. Instale a partir de video-factory-wheels."
            ) from exc
        creds = service_account.Credentials.from_service_account_info(sa_info, scopes=list(cls.SCOPES))
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def _find_child_id(self, parent_id: str, name: str, *, mime_type: str | None = None) -> str | None:
        safe_name = name.replace("'", "\\'")
        query = f"'{parent_id}' in parents and name = '{safe_name}' and trashed = false"
        if mime_type:
            query += f" and mimeType = '{mime_type}'"
        resp = self._service.files().list(q=query, fields="files(id, name)", pageSize=2).execute()
        files = resp.get("files", [])
        return files[0]["id"] if files else None

    def _ensure_folder_id(self, folder_path: str) -> str:
        norm = normalize_drive_path(folder_path)
        if norm in self._folder_cache:
            return self._folder_cache[norm]
        parts = [p for p in norm.split("/") if p]
        curr_path = ""
        parent_id = self.root_folder_id
        folder_mime = "application/vnd.google-apps.folder"
        for part in parts:
            curr_path = f"{curr_path}/{part}"
            if curr_path in self._folder_cache:
                parent_id = self._folder_cache[curr_path]
                continue
            found_id = self._find_child_id(parent_id, part, mime_type=folder_mime)
            if not found_id:
                created = (
                    self._service.files()
                    .create(body={"name": part, "mimeType": folder_mime, "parents": [parent_id]}, fields="id")
                    .execute()
                )
                found_id = created["id"]
            self._folder_cache[curr_path] = found_id
            parent_id = found_id
        return parent_id

    def _resolve_parent_and_name(self, drive_path: str, *, create_dirs: bool) -> tuple[str | None, str]:
        norm = normalize_drive_path(drive_path)
        parts = [p for p in norm.split("/") if p]
        if not parts:
            return None, ""
        name = parts[-1]
        parent_parts = parts[:-1]
        if not parent_parts:
            return self.root_folder_id, name
        parent_path = "/" + "/".join(parent_parts)
        if create_dirs:
            return self._ensure_folder_id(parent_path), name
        parent_id = self.root_folder_id
        for part in parent_parts:
            found = self._find_child_id(parent_id, part, mime_type="application/vnd.google-apps.folder")
            if not found:
                return None, name
            parent_id = found
        return parent_id, name

    def exists(self, drive_path: str) -> bool:
        parent_id, name = self._resolve_parent_and_name(drive_path, create_dirs=False)
        if not parent_id or not name:
            return False
        return self._find_child_id(parent_id, name) is not None

    def read_bytes(self, drive_path: str) -> bytes:
        parent_id, name = self._resolve_parent_and_name(drive_path, create_dirs=False)
        if not parent_id:
            raise FileNotFoundError(drive_path)
        file_id = self._find_child_id(parent_id, name)
        if not file_id:
            raise FileNotFoundError(drive_path)
        data = self._service.files().get_media(fileId=file_id).execute()
        return bytes(data)

    def write_bytes_raw(self, drive_path: str, data: bytes) -> None:
        import io
        from googleapiclient.http import MediaIoBaseUpload  # type: ignore[import-not-found]

        parent_id, name = self._resolve_parent_and_name(drive_path, create_dirs=True)
        assert parent_id is not None
        media = MediaIoBaseUpload(io.BytesIO(data), mimetype="application/octet-stream", resumable=False)
        existing_id = self._find_child_id(parent_id, name)
        if existing_id:
            self._service.files().update(fileId=existing_id, media_body=media).execute()
        else:
            self._service.files().create(body={"name": name, "parents": [parent_id]}, media_body=media).execute()

    def copy_file(self, src_drive_path: str, dst_drive_path: str) -> None:
        payload = self.read_bytes(src_drive_path)
        self.write_bytes_raw(dst_drive_path, payload)

    def delete_file(self, drive_path: str) -> None:
        parent_id, name = self._resolve_parent_and_name(drive_path, create_dirs=False)
        if not parent_id:
            return
        file_id = self._find_child_id(parent_id, name)
        if file_id:
            self._service.files().delete(fileId=file_id).execute()

    def list_dir(self, drive_dir: str) -> list[str]:
        norm = normalize_drive_path(drive_dir)
        if norm == "/":
            folder_id = self.root_folder_id
        else:
            parent_id, name = self._resolve_parent_and_name(norm, create_dirs=False)
            if not parent_id:
                return []
            folder_id = self._find_child_id(parent_id, name, mime_type="application/vnd.google-apps.folder")
            if not folder_id:
                return []
        resp = (
            self._service.files()
            .list(q=f"'{folder_id}' in parents and trashed = false", fields="files(name)", pageSize=500)
            .execute()
        )
        return sorted(item["name"] for item in resp.get("files", []))


@dataclass
class LazyPullContext:
    """Pacote enxuto hidratado no boot da sessao sem baixar videos antigos ja aprovados."""

    job_id: str
    manifest: JobManifest
    studio_brain: StudioBrain
    job_memory: JobMemory | None = None
    plano_lacunas: PlanoLacunas | None = None
    timeline_plan: TimelinePlan | None = None
    local_last_frame_path: Path | None = None
    pulled_drive_paths: list[str] = field(default_factory=list)


class DriveBus:
    """Fachada resiliente do Google Drive: escrita atomica .bak, lock com heartbeat e Lazy Pull."""

    DEFAULT_LOCK_TTL_SEC = 600  # 10 min
    DEFAULT_HEARTBEAT_SEC = 300  # 5 min

    def __init__(
        self,
        backend: DriveBackend,
        *,
        time_fn: Callable[[], float] = time.time,
    ) -> None:
        self.backend = backend
        self._time_fn = time_fn
        self._hb_stop_event: threading.Event | None = None
        self._hb_thread: threading.Thread | None = None
        self._active_owner_id: str | None = None

    # ------------------------------------------------------------------
    # ESCRITA ATOMICA COM BACKUP (.bak) E RECUPERACAO DE CORRUPCAO
    # ------------------------------------------------------------------

    def write_bytes_atomic(self, drive_path: str, data: bytes, *, create_bak: bool = True) -> None:
        norm = normalize_drive_path(drive_path)
        if create_bak and self.backend.exists(norm):
            self.backend.copy_file(norm, f"{norm}.bak")
        self.backend.write_bytes_raw(norm, data)

    def write_text_atomic(self, drive_path: str, text: str, *, create_bak: bool = True) -> None:
        self.write_bytes_atomic(drive_path, text.encode("utf-8"), create_bak=create_bak)

    def append_jsonl(self, drive_path: str, record: dict[str, Any]) -> None:
        norm = normalize_drive_path(drive_path)
        existing = b""
        if self.backend.exists(norm):
            existing = self.backend.read_bytes(norm)
            if existing and not existing.endswith(b"\n"):
                existing += b"\n"
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        self.write_bytes_atomic(norm, existing + line, create_bak=True)

    def write_model_atomic(self, drive_path: str, model: ContractModel, *, create_bak: bool = True) -> None:
        payload = model.model_dump_json(indent=2).encode("utf-8")
        self.write_bytes_atomic(drive_path, payload, create_bak=create_bak)

    def read_model(self, drive_path: str, model_cls: type[TContract], *, fallback_to_bak: bool = True) -> TContract:
        norm = normalize_drive_path(drive_path)
        bak_path = f"{norm}.bak"
        primary_error: Exception | None = None
        if self.backend.exists(norm):
            try:
                raw = self.backend.read_bytes(norm)
                return model_cls.model_validate_json(raw)
            except (ValidationError, UnicodeDecodeError, OSError) as exc:
                primary_error = exc

        if fallback_to_bak and self.backend.exists(bak_path):
            raw_bak = self.backend.read_bytes(bak_path)
            recovered = model_cls.model_validate_json(raw_bak)
            # Restaura arquivo principal a partir do backup integro
            self.backend.write_bytes_raw(norm, raw_bak)
            return recovered

        if primary_error is not None:
            raise primary_error
        raise FileNotFoundError(f"Contrato inexistente no Drive: {norm}")

    def exists(self, drive_path: str) -> bool:
        return self.backend.exists(normalize_drive_path(drive_path))

    def read_bytes(self, drive_path: str) -> bytes:
        return self.backend.read_bytes(normalize_drive_path(drive_path))

    def list_pending_jobs(self) -> list[str]:
        return self.backend.list_dir(DrivePaths.FILA)

    # ------------------------------------------------------------------
    # TRAVA DE SESSAO (session_lock.json) COM HEARTBEAT
    # ------------------------------------------------------------------

    def get_current_lock(self) -> SessionLock | None:
        if not self.exists(DrivePaths.SESSION_LOCK):
            return None
        try:
            return self.read_model(DrivePaths.SESSION_LOCK, SessionLock, fallback_to_bak=True)
        except Exception:
            return None

    def is_lock_active(self, lock: SessionLock) -> bool:
        elapsed = self._time_fn() - lock.heartbeat_epoch
        return elapsed < lock.ttl_seconds

    def acquire_lock(
        self,
        *,
        job_id: str,
        owner_id: str,
        ttl_seconds: int = DEFAULT_LOCK_TTL_SEC,
        heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_SEC,
        start_heartbeat_thread: bool = False,
        mode: str = "BATCH",
    ) -> SessionLock:
        current = self.get_current_lock()
        now = self._time_fn()
        if current is not None and current.owner_id != owner_id and self.is_lock_active(current):
            remaining = round(current.ttl_seconds - (now - current.heartbeat_epoch), 1)
            raise LockConflictError(
                f"Sessao bloqueada por '{current.owner_id}' no job '{current.job_id}' "
                f"(heartbeat ativo; expira em {remaining}s)."
            )

        acquired_at = current.acquired_at_epoch if (current and current.owner_id == owner_id) else now
        lock_mode = "SERVER" if mode == "SERVER" else "BATCH"
        new_lock = SessionLock(
            owner_id=owner_id,
            job_id=job_id,
            acquired_at_epoch=acquired_at,
            heartbeat_epoch=now,
            ttl_seconds=ttl_seconds,
            mode=lock_mode,
        )
        self.write_model_atomic(DrivePaths.SESSION_LOCK, new_lock, create_bak=True)
        self._active_owner_id = owner_id

        if start_heartbeat_thread:
            self._start_heartbeat_daemon(owner_id, heartbeat_interval_seconds)
        return new_lock

    def refresh_heartbeat(self, owner_id: str | None = None) -> SessionLock:
        target_owner = owner_id or self._active_owner_id
        if not target_owner:
            raise DriveError("Nenhum owner_id informado para atualizar heartbeat.")
        current = self.get_current_lock()
        if current is None or current.owner_id != target_owner:
            raise LockConflictError(
                f"Impossivel renovar heartbeat: trava ausente ou tomada por outra sessao (esperado={target_owner})."
            )
        updated = SessionLock(
            owner_id=current.owner_id,
            job_id=current.job_id,
            acquired_at_epoch=current.acquired_at_epoch,
            heartbeat_epoch=self._time_fn(),
            ttl_seconds=current.ttl_seconds,
            mode=current.mode,
        )
        self.write_model_atomic(DrivePaths.SESSION_LOCK, updated, create_bak=True)
        return updated

    def _start_heartbeat_daemon(self, owner_id: str, interval_sec: float) -> None:
        self._stop_heartbeat_daemon()
        stop_evt = threading.Event()
        self._hb_stop_event = stop_evt

        def _loop() -> None:
            while not stop_evt.wait(interval_sec):
                try:
                    self.refresh_heartbeat(owner_id)
                except Exception:
                    break

        thread = threading.Thread(target=_loop, name=f"drive-lock-hb-{owner_id}", daemon=True)
        self._hb_thread = thread
        thread.start()

    def _stop_heartbeat_daemon(self) -> None:
        if self._hb_stop_event is not None:
            self._hb_stop_event.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=1.0)
        self._hb_stop_event = None
        self._hb_thread = None

    def release_lock(self, owner_id: str | None = None) -> bool:
        target_owner = owner_id or self._active_owner_id
        self._stop_heartbeat_daemon()
        current = self.get_current_lock()
        if current is None:
            self._active_owner_id = None
            return False
        if target_owner and current.owner_id != target_owner and self.is_lock_active(current):
            raise LockConflictError(
                f"Tentativa de liberar trava pertencente a outro owner ativo: {current.owner_id}"
            )
        self.backend.delete_file(DrivePaths.SESSION_LOCK)
        self.backend.delete_file(f"{DrivePaths.SESSION_LOCK}.bak")
        if self._active_owner_id == target_owner:
            self._active_owner_id = None
        return True

    # ------------------------------------------------------------------
    # PUBLICACAO DE ENDPOINT (MODO SERVER)
    # ------------------------------------------------------------------

    def publish_endpoint(self, info: KaggleEndpointInfo) -> None:
        self.write_model_atomic(DrivePaths.KAGGLE_ENDPOINT, info, create_bak=True)

    # ------------------------------------------------------------------
    # HIDRATACAO PREGUICOSA (LAZY PULL)
    # ------------------------------------------------------------------

    def lazy_pull_job_context(self, job_id: str, local_staging_dir: str | Path) -> LazyPullContext:
        """Baixa apenas memorias, metadados JSON e o unico ultimo frame necessario para continuar.

        Videos .mp4 ja aprovados em /04_TAKES_APROVADOS/ permanecem intocados no Drive.
        """
        staging = Path(local_staging_dir)
        staging.mkdir(parents=True, exist_ok=True)
        pulled: list[str] = []

        if self.exists(DrivePaths.STUDIO_BRAIN) or self.exists(f"{DrivePaths.STUDIO_BRAIN}.bak"):
            studio_brain = self.read_model(DrivePaths.STUDIO_BRAIN, StudioBrain)
            pulled.append(DrivePaths.STUDIO_BRAIN)
        else:
            studio_brain = StudioBrain()
            self.write_model_atomic(DrivePaths.STUDIO_BRAIN, studio_brain, create_bak=False)

        manifest_path = DrivePaths.job_manifest(job_id)
        manifest = self.read_model(manifest_path, JobManifest)
        pulled.append(manifest_path)

        mem_path = DrivePaths.job_memory(job_id)
        job_memory: JobMemory | None = None
        if self.exists(mem_path) or self.exists(f"{mem_path}.bak"):
            job_memory = self.read_model(mem_path, JobMemory)
            pulled.append(mem_path)

        lacunas_path = DrivePaths.plano_lacunas(job_id)
        plano_lacunas: PlanoLacunas | None = None
        if self.exists(lacunas_path):
            plano_lacunas = self.read_model(lacunas_path, PlanoLacunas)
            pulled.append(lacunas_path)

        timeline_path = DrivePaths.timeline_plan(job_id)
        timeline_plan: TimelinePlan | None = None
        if self.exists(timeline_path):
            timeline_plan = self.read_model(timeline_path, TimelinePlan)
            pulled.append(timeline_path)

        local_last_frame: Path | None = None
        if job_memory and job_memory.ponteiro_retomada.arquivo_ultimo_frame_drive:
            frame_drive = job_memory.ponteiro_retomada.arquivo_ultimo_frame_drive
            if self.exists(frame_drive):
                frame_bytes = self.read_bytes(frame_drive)
                pulled.append(normalize_drive_path(frame_drive))
                local_last_frame = staging / Path(frame_drive).name
                local_last_frame.write_bytes(frame_bytes)

        return LazyPullContext(
            job_id=job_id,
            manifest=manifest,
            studio_brain=studio_brain,
            job_memory=job_memory,
            plano_lacunas=plano_lacunas,
            timeline_plan=timeline_plan,
            local_last_frame_path=local_last_frame,
            pulled_drive_paths=pulled,
        )
