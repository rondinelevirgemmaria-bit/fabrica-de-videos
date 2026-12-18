"""Quota-aware, AUP-compliant LLM Router for Fábrica Autônoma de Vídeo (Kaggle).

Architecture:
- Primary API: Groq (OpenAI-compatible chat/vision completions).
- Secondary API Fallback: Gemma 4 via Google Gemini API (`generateContent` with `x-goog-api-key`).
- Final Resident Fallback: Injectable `LocalModelAdapter` (preloaded/resident in memory,
  health-checked, never unloaded between calls) with atomic `CheckpointStore` preservation
  and idempotent resume (zero duplicate step execution or duplicate quota commits).
- Runtime stays 100% stdlib-only Python 3.11+ with zero external runtime dependencies.

Compliance rules enforced:
- Groq's Acceptable Use Policy prohibits orchestrating multiple accounts or
  organizations to bypass rate limits (e.g. pooling 4 free accounts for 400 RPD).
- Multiple Groq keys are supported ONLY within the SAME `org_id`, rotated via
  health- and quota-weighted round-robin while sharing the exact same quota ledger
  (`groq:<org_id>:<model>`), with per-(key, model) 429 cooldowns and circuit breaker.
- Enabling >1 Groq `org_id` raises `ComplianceError` unless EVERY enabled Groq
  credential explicitly declares `exception_documented=True`.
- Third-party accounts (`third_party=True`) are disabled by default and require
  both `owner_authorized=True` and `terms_ack=True` if enabled.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import email.utils
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable
import urllib.error
import urllib.request
import uuid

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "AttemptRecord",
    "AudioModelConfig",
    "CatalogEntry",
    "CheckpointRecord",
    "CheckpointStore",
    "ComplianceError",
    "CredentialConfig",
    "DEFAULT_AUDIO_MODELS",
    "DEFAULT_GEMMA_MODEL",
    "DEFAULT_GROQ_LIMITS",
    "DEFAULT_GROQ_MODELS",
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_TASK_ROUTES",
    "FileCheckpointStore",
    "GROQ_MODEL_CATALOG",
    "HttpRequest",
    "HttpResponse",
    "HttpTransport",
    "InMemoryCheckpointStore",
    "LLMResponse",
    "LLMRouter",
    "LocalGenerationResult",
    "LocalModelAdapter",
    "ModelConfig",
    "ModelLimits",
    "OnDemandLocalModelAdapter",
    "ProviderHTTPError",
    "QuotaExhaustedError",
    "QuotaLedger",
    "Reservation",
    "ResidentLocalModelAdapter",
    "ResponseParseError",
    "RouterConfig",
    "RouterError",
    "SecretNotFoundError",
    "SecretProvider",
    "TASK_ROLE_ALIASES",
    "TTSPolicyConfig",
    "TaskTier",
    "UnsupportedModalityError",
    "UrllibTransport",
    "VISION_POLICY_MAX_IMAGES",
    "VISION_PROVIDER_MAX_IMAGES",
    "VISION_TOKENS_PER_IMAGE",
    "VisionPolicyConfig",
    "VisionPolicyError",
    "build_gemini_request",
    "build_groq_request",
    "count_message_images",
    "derive_idempotency_key",
    "estimate_tokens",
    "extract_and_validate_json",
    "parse_gemini_response",
    "parse_groq_response",
    "parse_retry_delay_headers",
    "resolve_task_tier",
    "validate_compliance",
    "validate_tts_language",
    "validate_vision_policy",
]

logger = logging.getLogger("fabrica.llm_router")
logger.addHandler(logging.NullHandler())

TaskTier = Literal["strong", "light", "vision"]
ProviderName = Literal["groq", "gemini", "local"]

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

DEFAULT_GEMMA_MODEL = "gemma-4-31b-it"
DEFAULT_GEMMA_RPD = 15_000
DEFAULT_LOCAL_MODEL = "local/resident-fallback"

VISION_TOKENS_PER_IMAGE = 2048
VISION_PROVIDER_MAX_IMAGES = 3
VISION_POLICY_MAX_IMAGES = 1  # Local operational policy: max 1 contact sheet per call

DEFAULT_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)


# ---------------------------------------------------------------------------
# Exceptions (all messages are scrubbed of secrets before storage/display)
# ---------------------------------------------------------------------------


class RouterError(Exception):
    """Base exception for all LLM router errors (auto-scrubs common secret formats)."""

    def __init__(self, message: str = "") -> None:
        super().__init__(_redact_text(str(message)))


class ComplianceError(RouterError):
    """Raised when configuration violates Groq AUP or third-party account policy."""


class SecretNotFoundError(RouterError):
    """Raised when a required API secret is missing from configured sources."""


class ResponseParseError(RouterError):
    """Raised when an upstream provider payload cannot be parsed safely."""


class VisionPolicyError(RouterError):
    """Raised when a multimodal request exceeds provider or 1-contact-sheet policy limits."""


class UnsupportedModalityError(RouterError):
    """Raised when an audio ASR upload or disallowed TTS language is invoked on chat router."""


class ProviderHTTPError(RouterError):
    """Raised on non-2xx HTTP responses from an upstream LLM provider."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int,
        headers: Mapping[str, str] | None = None,
        body: str = "",
        known_secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(_redact_text(message, known_secrets))
        self.provider = provider
        self.status_code = status_code
        self.headers: dict[str, str] = {
            str(k).lower(): _redact_text(str(v), known_secrets)
            for k, v in (headers or {}).items()
        }
        self.body = _redact_text(body, known_secrets)


class QuotaExhaustedError(RouterError):
    """Raised when all primary, API fallback, and local candidates fail or exhaust."""

    def __init__(
        self,
        message: str,
        *,
        attempts: Sequence[AttemptRecord] = (),
    ) -> None:
        super().__init__(message)
        self.attempts: tuple[AttemptRecord, ...] = tuple(attempts)


# ---------------------------------------------------------------------------
# Secret Redaction & SecretProvider
# ---------------------------------------------------------------------------

_GENERIC_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (
        re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s,;\"']+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(bearer\s+)(?:gsk_|AIza)[A-Za-z0-9_\-]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(x-goog-api-key\s*[:=]\s*)[^\s,;\"'&]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)([?&](?:api_?key|key)=)[^&\s\"']+"),
        r"\1[REDACTED]",
    ),
)


def _redact_text(text: str, known_secrets: Sequence[str] = ()) -> str:
    """Scrub exact known secrets and common credential patterns from text."""
    if not text:
        return text
    redacted = text
    for secret in sorted(
        (s for s in known_secrets if s and len(s) >= 4),
        key=len,
        reverse=True,
    ):
        if secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern, replacement in _GENERIC_SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


SECRET_NAME_ALIASES = {
    "GROQ_API_KEY": ("GROQ_API_KEY", "GROQ_API_KEY_1", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4"),
    "GROQ_API_KEY_FAILOVER": ("GROQ_API_KEY_FAILOVER", "GROQ_API_KEY_2", "GROQ_API_KEY_3", "GROQ_API_KEY_4", "GROQ_API_KEY_1"),
    "GEMINI_API_KEY": ("GEMINI_API_KEY", "GEMINI_API_KEY"),
    "GEMINI_API_KEY": ("GEMINI_API_KEY", "GEMINI_API_KEY"),
}

class SecretProvider:
    """Resolves API secrets lazily from environment variables and Kaggle Secrets.

    Security guarantees:
    - Secret values are never included in `repr()`, `str()`, logs, or error strings.
    - `kaggle_secrets.UserSecretsClient` is imported lazily only when an env lookup
      misses and `"kaggle"` is enabled in `sources`.
    """

    def __init__(
        self,
        *,
        environ: Mapping[str, str] | None = None,
        sources: Sequence[Literal["env", "kaggle"]] = ("env", "kaggle"),
        kaggle_client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._environ = environ if environ is not None else os.environ
        self._sources: tuple[str, ...] = tuple(sources)
        self._kaggle_client_factory = kaggle_client_factory
        self._kaggle_client: Any = None
        self._kaggle_init_attempted = False
        self._cache: dict[str, str] = {}
        self._known_values: set[str] = set()
        self._lock = threading.RLock()

    def __repr__(self) -> str:
        with self._lock:
            loaded_names = sorted(self._cache.keys())
        return (
            f"SecretProvider(sources={self._sources!r}, "
            f"loaded_secret_names={loaded_names!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def register_known_secret(self, secret_value: str) -> None:
        """Register a sensitive string for automatic redaction without caching a name."""
        if secret_value and secret_value.strip():
            with self._lock:
                self._known_values.add(secret_value.strip())

    def redact(self, text: str) -> str:
        """Remove any resolved secret values and common token formats from `text`."""
        with self._lock:
            known = tuple(self._known_values)
        return _redact_text(text, known)

    def _get_kaggle_client(self) -> Any:
        if not self._kaggle_init_attempted:
            self._kaggle_init_attempted = True
            if self._kaggle_client_factory is not None:
                self._kaggle_client = self._kaggle_client_factory()
            else:
                try:
                    from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

                    self._kaggle_client = UserSecretsClient()
                except Exception:
                    self._kaggle_client = None
        return self._kaggle_client

    def get_secret(self, secret_name: str, *, required: bool = True) -> str | None:
        """Resolve `secret_name` without ever logging or exposing its value."""
        clean_name = (secret_name or "").strip()
        if not clean_name:
            if required:
                raise SecretNotFoundError("Secret name cannot be empty.")
            return None

        with self._lock:
            if clean_name in self._cache:
                return self._cache[clean_name]

            resolved: str | None = None
            for candidate in SECRET_NAME_ALIASES.get(clean_name, (clean_name,)):
             for source in self._sources:
                if source == "env":
                    raw = self._environ.get(candidate)
                    if raw and raw.strip():
                        resolved = raw.strip()
                        break
                elif source == "kaggle":
                    client = self._get_kaggle_client()
                    if client is not None:
                        try:
                            raw = client.get_secret(candidate)
                        except Exception:
                            raw = None
                        if isinstance(raw, str) and raw.strip() and not raw.strip().startswith("KGAT_"):
                            resolved = raw.strip()
                            break

            if resolved is not None:
                self._cache[clean_name] = resolved
                self._known_values.add(resolved)
                return resolved

        if required:
            raise SecretNotFoundError(
                f"Secret {clean_name!r} was not found in configured sources {self._sources!r}."
            )
        return None


# ---------------------------------------------------------------------------
# Groq Catalog, Task Mapping, Policies & Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelLimits:
    """Rate, token, and audio quota limits for a `(provider, org_id, model)` bucket."""

    rpd: int | None = None
    rpm: int | None = None
    tpm: int | None = None
    tpd: int | None = None
    ash: int | None = None  # Audio Seconds per Hour (Whisper ASR)
    asd: int | None = None  # Audio Seconds per Day (Whisper ASR)

    def __post_init__(self) -> None:
        for field_name in ("rpd", "rpm", "tpm", "tpd", "ash", "asd"):
            value = getattr(self, field_name)
            if value is not None and value <= 0:
                raise ValueError(f"Limit {field_name!r} must be positive, got {value}.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelLimits:
        return cls(
            rpd=data.get("rpd"),
            rpm=data.get("rpm"),
            tpm=data.get("tpm"),
            tpd=data.get("tpd"),
            ash=data.get("ash"),
            asd=data.get("asd"),
        )


DEFAULT_GROQ_LIMITS = ModelLimits(
    rpd=100,
    rpm=10,
    tpm=8_000,
    tpd=200_000,
)

DEFAULT_GEMMA_LIMITS = ModelLimits(
    rpd=DEFAULT_GEMMA_RPD,
    rpm=None,
    tpm=None,
    tpd=None,
)

DEFAULT_WHISPER_LIMITS = ModelLimits(
    rpd=2_000,
    rpm=20,
    ash=7_200,
    asd=28_800,
)


@dataclass(frozen=True)
class CatalogEntry:
    """Structured metadata for mapped Groq models across text, vision, ASR, and TTS."""

    name: str
    provider: str
    modality: Literal["text", "vision", "audio_asr", "audio_tts"]
    tier: str
    roles: tuple[str, ...]
    json_mode_policy: Literal["strict", "best_effort", "none"] = "strict"
    preview: bool = False
    enabled_for_pt: bool = True
    notes: str = ""


GROQ_MODEL_CATALOG: dict[str, CatalogEntry] = {
    "openai/gpt-oss-120b": CatalogEntry(
        name="openai/gpt-oss-120b",
        provider="groq",
        modality="text",
        tier="strong",
        roles=(
            "strong",
            "produtor",
            "producer",
            "roteiro",
            "script",
            "screenwriter",
            "auditoria",
            "audit",
            "gap_analyzer",
            "fact_checker",
        ),
        json_mode_policy="strict",
        preview=False,
        enabled_for_pt=True,
        notes="Modelo strong primário: produtor, roteiro e auditoria.",
    ),
    "openai/gpt-oss-20b": CatalogEntry(
        name="openai/gpt-oss-20b",
        provider="groq",
        modality="text",
        tier="light",
        roles=(
            "light",
            "diretor",
            "director",
            "continuidade",
            "continuity",
            "json_strict",
            "memoria",
            "memory",
            "broll_tagger",
            "seo_metadata",
            "subtitle_formatter",
        ),
        json_mode_policy="strict",
        preview=False,
        enabled_for_pt=True,
        notes="Modelo light rápido: diretor, continuidade, JSON strict e memória.",
    ),
    "qwen/qwen3.8-27b": CatalogEntry(
        name="qwen/qwen3.8-27b",
        provider="groq",
        modality="vision",
        tier="vision",
        roles=(
            "vision",
            "vision_critical",
            "visao",
            "visao_critica",
            "contact_sheet",
            "preview_qc",
        ),
        json_mode_policy="best_effort",
        preview=True,
        enabled_for_pt=True,
        notes=(
            "Vision crítico (preview): política local 1 contact sheet (2048 tok/img, "
            "máx API 3 imagens), JSON best-effort com validação local."
        ),
    ),
    "whisper-large-v3-turbo": CatalogEntry(
        name="whisper-large-v3-turbo",
        provider="groq",
        modality="audio_asr",
        tier="asr",
        roles=("asr", "asr_default", "asr_padrao"),
        json_mode_policy="none",
        preview=False,
        enabled_for_pt=True,
        notes="ASR padrão com limites ASH/ASD configurados (upload multipart fora do escopo do chat router).",
    ),
    "whisper-large-v3": CatalogEntry(
        name="whisper-large-v3",
        provider="groq",
        modality="audio_asr",
        tier="asr_qc",
        roles=("asr_qc", "whisper_qc"),
        json_mode_policy="none",
        preview=False,
        enabled_for_pt=True,
        notes="ASR de QC/auditoria de áudio com limites ASH/ASD configurados.",
    ),
    "canopylabs/orpheus-v1-english": CatalogEntry(
        name="canopylabs/orpheus-v1-english",
        provider="groq",
        modality="audio_tts",
        tier="tts_excluded_pt",
        roles=(),
        json_mode_policy="none",
        preview=False,
        enabled_for_pt=False,
        notes="Orpheus English TTS — explicitamente fora do escopo para português (pt/pt-BR).",
    ),
    "canopylabs/orpheus-arabic-saudi": CatalogEntry(
        name="canopylabs/orpheus-arabic-saudi",
        provider="groq",
        modality="audio_tts",
        tier="tts_excluded_pt",
        roles=(),
        json_mode_policy="none",
        preview=False,
        enabled_for_pt=False,
        notes="Orpheus Arabic TTS — explicitamente fora do escopo para português (pt/pt-BR).",
    ),
}

TASK_ROLE_ALIASES: dict[str, str] = {
    # Strong -> openai/gpt-oss-120b primary
    "strong": "strong",
    "produtor": "strong",
    "producer": "strong",
    "roteiro": "strong",
    "script": "strong",
    "screenwriter": "strong",
    "auditoria": "strong",
    "audit": "strong",
    "gap_analyzer": "strong",
    "fact_checker": "strong",
    # Light -> openai/gpt-oss-20b primary
    "light": "light",
    "diretor": "light",
    "director": "light",
    "continuidade": "light",
    "continuity": "light",
    "json_strict": "light",
    "memoria": "light",
    "memory": "light",
    "broll_tagger": "light",
    "seo_metadata": "light",
    "subtitle_formatter": "light",
    # Vision -> qwen/qwen3.8-27b primary (1 contact sheet, preview, JSON best-effort)
    "vision": "vision",
    "vision_critical": "vision",
    "visao": "vision",
    "visao_critica": "vision",
    "contact_sheet": "vision",
    "preview_qc": "vision",
    # Audio ASR & TTS catalog scope guards
    "asr": "asr",
    "asr_default": "asr",
    "asr_padrao": "asr",
    "asr_qc": "asr_qc",
    "whisper_qc": "asr_qc",
    "tts": "tts",
    "tts_pt": "tts",
    "orpheus": "tts",
}

DEFAULT_TASK_ROUTES: dict[str, tuple[str, ...]] = {
    "strong": (
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ),
    "light": (
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
    ),
    "vision": (
        "qwen/qwen3.8-27b",
    ),
}


def resolve_task_tier(
    task: str,
    *,
    custom_aliases: Mapping[str, str] | None = None,
    available_routes: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Resolve a semantic task/role name (e.g. 'produtor', 'diretor', 'vision') to a route tier."""
    normalized = str(task or "strong").strip().lower()
    if available_routes and normalized in available_routes:
        return normalized
    if custom_aliases and normalized in custom_aliases:
        return str(custom_aliases[normalized]).strip().lower()
    if normalized in TASK_ROLE_ALIASES:
        return TASK_ROLE_ALIASES[normalized]
    return normalized


@dataclass(frozen=True)
class VisionPolicyConfig:
    """Vision token accounting and 1-contact-sheet policy settings."""

    tokens_per_image: int = VISION_TOKENS_PER_IMAGE
    provider_max_images: int = VISION_PROVIDER_MAX_IMAGES
    policy_max_images: int = VISION_POLICY_MAX_IMAGES
    contact_sheet_only: bool = True

    def __post_init__(self) -> None:
        if self.tokens_per_image <= 0:
            raise ValueError("tokens_per_image must be positive.")
        if self.provider_max_images <= 0:
            raise ValueError("provider_max_images must be positive.")
        if self.policy_max_images <= 0 or self.policy_max_images > self.provider_max_images:
            raise ValueError(
                "policy_max_images must be between 1 and provider_max_images."
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VisionPolicyConfig:
        return cls(
            tokens_per_image=int(data.get("tokens_per_image", VISION_TOKENS_PER_IMAGE)),
            provider_max_images=int(
                data.get("provider_max_images", VISION_PROVIDER_MAX_IMAGES)
            ),
            policy_max_images=int(
                data.get("policy_max_images", VISION_POLICY_MAX_IMAGES)
            ),
            contact_sheet_only=bool(data.get("contact_sheet_only", True)),
        )


@dataclass(frozen=True)
class AudioModelConfig:
    """Registered Groq Whisper ASR configuration (ASH/ASD limits; upload out of chat scope)."""

    name: str
    role: Literal["asr_default", "asr_qc"] = "asr_default"
    provider: Literal["groq"] = "groq"
    enabled: bool = True
    limits: ModelLimits = field(default_factory=lambda: DEFAULT_WHISPER_LIMITS)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AudioModelConfig:
        role_raw = str(data.get("role", "asr_default")).strip().lower()
        if role_raw not in ("asr_default", "asr_qc"):
            raise ValueError(
                f"AudioModelConfig role must be 'asr_default' or 'asr_qc', got {role_raw!r}."
            )
        limits_raw = data.get("limits")
        limits = (
            ModelLimits.from_dict(limits_raw)
            if isinstance(limits_raw, Mapping)
            else DEFAULT_WHISPER_LIMITS
        )
        return cls(
            name=str(data["name"]).strip(),
            role=role_raw,  # type: ignore[arg-type]
            provider="groq",
            enabled=bool(data.get("enabled", True)),
            limits=limits,
            notes=str(data.get("notes", "")),
        )


DEFAULT_AUDIO_MODELS: tuple[AudioModelConfig, ...] = (
    AudioModelConfig(
        name="whisper-large-v3-turbo",
        role="asr_default",
        limits=DEFAULT_WHISPER_LIMITS,
        notes="ASR padrão (config/limites ASH/ASD registrados; upload fora do escopo do chat router).",
    ),
    AudioModelConfig(
        name="whisper-large-v3",
        role="asr_qc",
        limits=DEFAULT_WHISPER_LIMITS,
        notes="ASR para QC/auditoria com limites ASH/ASD registrados.",
    ),
)


@dataclass(frozen=True)
class TTSPolicyConfig:
    """TTS compliance policy: Orpheus English/Arabic explicitly disabled for Portuguese."""

    orpheus_models: tuple[str, ...] = (
        "canopylabs/orpheus-v1-english",
        "canopylabs/orpheus-arabic-saudi",
    )
    supported_languages: tuple[str, ...] = ("en", "ar")
    excluded_languages: tuple[str, ...] = ("pt", "pt-br", "pt_br")
    pt_enabled: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TTSPolicyConfig:
        pt_enabled = bool(data.get("pt_enabled", False))
        if pt_enabled:
            raise ComplianceError(
                "Orpheus TTS (English/Arabic) cannot be enabled for Portuguese ('pt_enabled=true')."
            )
        return cls(
            orpheus_models=tuple(
                str(m)
                for m in data.get(
                    "orpheus_models",
                    (
                        "canopylabs/orpheus-v1-english",
                        "canopylabs/orpheus-arabic-saudi",
                    ),
                )
            ),
            supported_languages=tuple(
                str(lang).lower()
                for lang in data.get("supported_languages", ("en", "ar"))
            ),
            excluded_languages=tuple(
                str(lang).lower()
                for lang in data.get("excluded_languages", ("pt", "pt-br", "pt_br"))
            ),
            pt_enabled=False,
        )


def validate_tts_language(
    model: str,
    language: str = "pt-BR",
    *,
    policy: TTSPolicyConfig | None = None,
) -> None:
    """Reject Orpheus English/Arabic TTS models for Portuguese (`pt` / `pt-BR`) workloads."""
    eff_policy = policy or TTSPolicyConfig()
    lang_norm = (language or "").strip().lower()
    model_norm = (model or "").strip().lower()
    is_pt = lang_norm.startswith("pt") or lang_norm in eff_policy.excluded_languages
    is_orpheus = "orpheus" in model_norm or any(
        model_norm == m.lower() for m in eff_policy.orpheus_models
    )
    if is_orpheus and is_pt:
        raise UnsupportedModalityError(
            f"TTS model {model!r} (Orpheus English/Arabic) is excluded for language {language!r}."
        )


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a routable chat/vision model (`groq`, `gemini`, or `local`)."""

    name: str
    provider: ProviderName
    limits: ModelLimits
    enabled: bool = True
    endpoint_url: str | None = None
    modality: Literal["text", "vision"] = "text"
    json_mode_policy: Literal["strict", "best_effort"] = "strict"
    preview: bool = False

    def __post_init__(self) -> None:
        # Auto-align known Groq vision preview defaults if left at generic defaults.
        cat = GROQ_MODEL_CATALOG.get(self.name)
        if cat is not None and cat.modality == "vision":
            if self.modality == "text":
                object.__setattr__(self, "modality", "vision")
            if self.json_mode_policy == "strict" and cat.json_mode_policy == "best_effort":
                object.__setattr__(self, "json_mode_policy", "best_effort")
            if not self.preview and cat.preview:
                object.__setattr__(self, "preview", True)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_provider: ProviderName = "groq",
    ) -> ModelConfig:
        provider = str(data.get("provider", default_provider)).lower()
        if provider not in ("groq", "gemini", "local"):
            raise ValueError(f"Unsupported provider {provider!r}.")
        if provider == "groq":
            default_limits = DEFAULT_GROQ_LIMITS
        elif provider == "gemini":
            default_limits = DEFAULT_GEMMA_LIMITS
        else:
            default_limits = ModelLimits()

        limits_raw = data.get("limits")
        limits = (
            ModelLimits.from_dict(limits_raw)
            if isinstance(limits_raw, Mapping)
            else default_limits
        )
        name = str(data["name"]).strip()
        cat = GROQ_MODEL_CATALOG.get(name)
        default_modality = "vision" if (cat and cat.modality == "vision") else "text"
        default_json_policy = (
            "best_effort"
            if (cat and cat.json_mode_policy == "best_effort")
            else "strict"
        )
        default_preview = bool(cat.preview) if cat else False

        modality = str(data.get("modality", default_modality)).strip().lower()
        if modality not in ("text", "vision"):
            raise ValueError(f"Unsupported model modality {modality!r}.")
        json_policy = str(
            data.get("json_mode_policy", default_json_policy)
        ).strip().lower()
        if json_policy not in ("strict", "best_effort"):
            raise ValueError(f"Unsupported json_mode_policy {json_policy!r}.")

        return cls(
            name=name,
            provider=provider,  # type: ignore[arg-type]
            limits=limits,
            enabled=bool(data.get("enabled", True)),
            endpoint_url=data.get("endpoint_url"),
            modality=modality,  # type: ignore[arg-type]
            json_mode_policy=json_policy,  # type: ignore[arg-type]
            preview=bool(data.get("preview", default_preview)),
        )


@dataclass(frozen=True)
class CredentialConfig:
    """Metadata referencing a secret name (never holds a raw API key)."""

    key_id: str
    provider: Literal["groq", "gemini"]
    secret_name: str
    org_id: str = ""
    third_party: bool = False
    enabled: bool | None = None
    owner_authorized: bool = False
    terms_ack: bool = False
    exception_documented: bool = False
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0 or not math.isfinite(self.weight):
            raise ValueError(f"Credential weight must be positive, got {self.weight}.")

    def is_enabled(self) -> bool:
        """Third-party credentials default to disabled unless explicitly enabled."""
        if self.enabled is None:
            return not self.third_party
        return bool(self.enabled)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        default_provider: Literal["groq", "gemini"] | None = None,
    ) -> CredentialConfig:
        if "api_key" in data or "secret_value" in data:
            raise ComplianceError(
                "Raw secret values ('api_key'/'secret_value') must not be placed in "
                "configuration files. Use 'secret_name' with env or Kaggle Secrets."
            )
        provider_raw = data.get("provider", default_provider)
        provider = str(provider_raw or "").strip().lower()
        if provider not in ("groq", "gemini"):
            raise ValueError(
                f"Credential provider must be 'groq' or 'gemini', got {provider!r}."
            )
        third_party = bool(data.get("third_party", data.get("is_third_party", False)))
        enabled_raw = data.get("enabled", None)
        enabled = bool(enabled_raw) if enabled_raw is not None else None
        default_org = "gemini_default" if provider == "gemini" else ""
        return cls(
            key_id=str(data["key_id"]).strip(),
            provider=provider,  # type: ignore[arg-type]
            secret_name=str(data["secret_name"]).strip(),
            org_id=str(data.get("org_id", default_org)).strip(),
            third_party=third_party,
            enabled=enabled,
            owner_authorized=bool(data.get("owner_authorized", False)),
            terms_ack=bool(data.get("terms_ack", False)),
            exception_documented=bool(data.get("exception_documented", False)),
            weight=float(data.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class RouterConfig:
    """Complete configuration for `LLMRouter`."""

    ledger_path: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "fabrica_llm_ledger.json"
    )
    checkpoint_path: Path | None = None
    credentials: tuple[CredentialConfig, ...] = ()
    groq_models: tuple[ModelConfig, ...] = ()
    gemini_models: tuple[ModelConfig, ...] = ()
    local_models: tuple[ModelConfig, ...] = (
        ModelConfig(
            name=DEFAULT_LOCAL_MODEL,
            provider="local",
            limits=ModelLimits(),
        ),
    )
    groq_audio_models: tuple[AudioModelConfig, ...] = DEFAULT_AUDIO_MODELS
    vision_policy: VisionPolicyConfig = field(default_factory=VisionPolicyConfig)
    tts_policy: TTSPolicyConfig = field(default_factory=TTSPolicyConfig)
    gemma_default_model: str = DEFAULT_GEMMA_MODEL
    gemma_daily_limit: int = DEFAULT_GEMMA_RPD
    local_default_model: str = DEFAULT_LOCAL_MODEL
    preload_local_on_init: bool = True
    task_routes: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: dict(DEFAULT_TASK_ROUTES)
    )
    task_role_aliases: Mapping[str, str] = field(
        default_factory=lambda: dict(TASK_ROLE_ALIASES)
    )
    default_cooldown_seconds: float = 60.0
    key_auth_cooldown_seconds: float = 300.0
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_reset_seconds: float = 60.0
    reservation_ttl_seconds: float = 300.0
    http_timeout_seconds: float = 45.0
    groq_endpoint_url: str = GROQ_CHAT_COMPLETIONS_URL
    gemini_base_url: str = GEMINI_API_BASE_URL

    @classmethod
    def default(
        cls,
        *,
        ledger_path: str | Path | None = None,
        checkpoint_path: str | Path | None = None,
        groq_org_id: str = "org_fabrica_primary",
        groq_secret_names: Sequence[str] = ("GROQ_API_KEY",),
        gemini_secret_name: str = "GEMINI_API_KEY",
        gemma_model: str = DEFAULT_GEMMA_MODEL,
        gemma_daily_limit: int = DEFAULT_GEMMA_RPD,
        local_model: str = DEFAULT_LOCAL_MODEL,
    ) -> RouterConfig:
        """Build a compliant default config: 1 Groq org + Gemma 4 API + resident local fallback."""
        creds: list[CredentialConfig] = []
        for idx, sec_name in enumerate(groq_secret_names, start=1):
            creds.append(
                CredentialConfig(
                    key_id=f"groq_key_{idx}",
                    provider="groq",
                    secret_name=sec_name,
                    org_id=groq_org_id,
                    enabled=True,
                )
            )
        creds.append(
            CredentialConfig(
                key_id="gemini_primary",
                provider="gemini",
                secret_name=gemini_secret_name,
                org_id="gemini_primary_project",
                enabled=True,
            )
        )
        groq_models = tuple(
            ModelConfig(name=m, provider="groq", limits=DEFAULT_GROQ_LIMITS)
            for m in DEFAULT_GROQ_MODELS
        )
        gemini_models = (
            ModelConfig(
                name=gemma_model,
                provider="gemini",
                limits=ModelLimits(rpd=gemma_daily_limit),
            ),
        )
        local_models = (
            ModelConfig(
                name=local_model,
                provider="local",
                limits=ModelLimits(),
            ),
        )
        resolved_ledger = (
            Path(ledger_path)
            if ledger_path is not None
            else Path(tempfile.gettempdir()) / "fabrica_llm_ledger.json"
        )
        resolved_ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
        return cls(
            ledger_path=resolved_ledger,
            checkpoint_path=resolved_ckpt,
            credentials=tuple(creds),
            groq_models=groq_models,
            gemini_models=gemini_models,
            local_models=local_models,
            gemma_default_model=gemma_model,
            gemma_daily_limit=gemma_daily_limit,
            local_default_model=local_model,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RouterConfig:
        gemma_default_model = str(
            data.get("gemma_default_model", DEFAULT_GEMMA_MODEL)
        ).strip()
        gemma_daily_limit = int(data.get("gemma_daily_limit", DEFAULT_GEMMA_RPD))
        if gemma_daily_limit <= 0:
            raise ValueError("gemma_daily_limit must be positive.")

        local_default_model = str(
            data.get("local_default_model", DEFAULT_LOCAL_MODEL)
        ).strip()

        raw_creds = data.get("credentials", [])
        credentials = tuple(CredentialConfig.from_dict(c) for c in raw_creds)

        raw_groq_models = data.get("groq_models")
        if raw_groq_models is None:
            groq_models = tuple(
                ModelConfig(name=m, provider="groq", limits=DEFAULT_GROQ_LIMITS)
                for m in DEFAULT_GROQ_MODELS
            )
        else:
            groq_models = tuple(
                ModelConfig.from_dict(m, default_provider="groq")
                for m in raw_groq_models
            )

        raw_gemini_models = data.get("gemini_models")
        if raw_gemini_models is None:
            gemini_models = (
                ModelConfig(
                    name=gemma_default_model,
                    provider="gemini",
                    limits=ModelLimits(rpd=gemma_daily_limit),
                ),
            )
        else:
            gemini_models = tuple(
                ModelConfig.from_dict(m, default_provider="gemini")
                for m in raw_gemini_models
            )

        raw_local_models = data.get("local_models")
        if raw_local_models is None:
            local_models = (
                ModelConfig(
                    name=local_default_model,
                    provider="local",
                    limits=ModelLimits(),
                ),
            )
        else:
            local_models = tuple(
                ModelConfig.from_dict(m, default_provider="local")
                for m in raw_local_models
            )

        raw_audio_models = data.get("groq_audio_models")
        groq_audio_models = (
            tuple(AudioModelConfig.from_dict(m) for m in raw_audio_models)
            if raw_audio_models is not None
            else DEFAULT_AUDIO_MODELS
        )

        raw_vision = data.get("vision_policy")
        vision_policy = (
            VisionPolicyConfig.from_dict(raw_vision)
            if isinstance(raw_vision, Mapping)
            else VisionPolicyConfig()
        )

        raw_tts = data.get("tts_policy")
        tts_policy = (
            TTSPolicyConfig.from_dict(raw_tts)
            if isinstance(raw_tts, Mapping)
            else TTSPolicyConfig()
        )

        merged_routes: dict[str, tuple[str, ...]] = {
            k: tuple(v) for k, v in DEFAULT_TASK_ROUTES.items()
        }
        raw_routes = data.get("task_routes")
        if isinstance(raw_routes, Mapping):
            for tier, models in raw_routes.items():
                merged_routes[str(tier).strip().lower()] = tuple(
                    str(m) for m in models
                )

        merged_aliases = dict(TASK_ROLE_ALIASES)
        raw_aliases = data.get("task_role_aliases")
        if isinstance(raw_aliases, Mapping):
            for alias_key, target_tier in raw_aliases.items():
                merged_aliases[str(alias_key).strip().lower()] = (
                    str(target_tier).strip().lower()
                )

        ledger_raw = data.get("ledger_path")
        ledger_path = (
            Path(str(ledger_raw))
            if ledger_raw
            else Path(tempfile.gettempdir()) / "fabrica_llm_ledger.json"
        )
        ckpt_raw = data.get("checkpoint_path")
        checkpoint_path = Path(str(ckpt_raw)) if ckpt_raw else None

        cb_threshold = int(data.get("circuit_breaker_failure_threshold", 3))
        if cb_threshold <= 0:
            raise ValueError("circuit_breaker_failure_threshold must be positive.")

        return cls(
            ledger_path=ledger_path,
            checkpoint_path=checkpoint_path,
            credentials=credentials,
            groq_models=groq_models,
            gemini_models=gemini_models,
            local_models=local_models,
            groq_audio_models=groq_audio_models,
            vision_policy=vision_policy,
            tts_policy=tts_policy,
            gemma_default_model=gemma_default_model,
            gemma_daily_limit=gemma_daily_limit,
            local_default_model=local_default_model,
            preload_local_on_init=bool(data.get("preload_local_on_init", True)),
            task_routes=merged_routes,
            task_role_aliases=merged_aliases,
            default_cooldown_seconds=float(data.get("default_cooldown_seconds", 60.0)),
            key_auth_cooldown_seconds=float(
                data.get("key_auth_cooldown_seconds", 300.0)
            ),
            circuit_breaker_failure_threshold=cb_threshold,
            circuit_breaker_reset_seconds=float(
                data.get("circuit_breaker_reset_seconds", 60.0)
            ),
            reservation_ttl_seconds=float(data.get("reservation_ttl_seconds", 300.0)),
            http_timeout_seconds=float(data.get("http_timeout_seconds", 45.0)),
            groq_endpoint_url=str(
                data.get("groq_endpoint_url", GROQ_CHAT_COMPLETIONS_URL)
            ),
            gemini_base_url=str(data.get("gemini_base_url", GEMINI_API_BASE_URL)),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> RouterConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Router configuration JSON root must be an object.")
        return cls.from_dict(raw)


def validate_compliance(config: RouterConfig) -> None:
    """Enforce Groq multi-account/multi-org AUP rules, TTS policy, and third-party policy."""
    if config.tts_policy.pt_enabled:
        raise ComplianceError(
            "Orpheus English/Arabic TTS must remain disabled for Portuguese ('pt')."
        )

    seen_key_ids: set[str] = set()
    enabled_groq_creds: list[CredentialConfig] = []

    for cred in config.credentials:
        if not cred.key_id:
            raise ComplianceError("Every credential must have a non-empty 'key_id'.")
        if cred.key_id in seen_key_ids:
            raise ComplianceError(f"Duplicate credential key_id {cred.key_id!r}.")
        seen_key_ids.add(cred.key_id)

        if not cred.secret_name:
            raise ComplianceError(
                f"Credential {cred.key_id!r} must specify a 'secret_name'."
            )
        if cred.secret_name.startswith(("gsk_", "AIza")):
            raise ComplianceError(
                f"Credential {cred.key_id!r} appears to pass a raw API key in "
                "'secret_name'. Pass the environment/Kaggle Secret name instead."
            )

        if not cred.is_enabled():
            continue

        # Rule 1: Third-party accounts require explicit authorization + terms_ack.
        if cred.third_party and not (cred.owner_authorized and cred.terms_ack):
            raise ComplianceError(
                f"Third-party credential {cred.key_id!r} cannot be enabled without "
                "both owner_authorized=True and terms_ack=True."
            )

        if cred.provider == "groq":
            if not cred.org_id:
                raise ComplianceError(
                    f"Enabled Groq credential {cred.key_id!r} must define a non-empty "
                    "'org_id' so same-organization keys share a single quota ledger."
                )
            enabled_groq_creds.append(cred)

    # Rule 2: Groq AUP forbids pooling/rotating multiple organizations to multiply limits.
    distinct_groq_orgs = {c.org_id for c in enabled_groq_creds}
    if len(distinct_groq_orgs) > 1:
        all_documented = all(c.exception_documented for c in enabled_groq_creds)
        if not all_documented:
            orgs_sorted = ", ".join(sorted(distinct_groq_orgs))
            raise ComplianceError(
                f"Multiple Groq organizations enabled ({orgs_sorted}) without "
                "exception_documented=True on all enabled Groq credentials. "
                "Groq's AUP prohibits pooling multiple accounts/organizations to "
                "circumvent per-organization rate limits (e.g. 4x100 = 400 RPD)."
            )


# ---------------------------------------------------------------------------
# Vision Counting, Token Estimation, JSON Validation & Header Parsing
# ---------------------------------------------------------------------------


def _is_image_part(part: Mapping[str, Any]) -> bool:
    part_type = str(part.get("type", "")).strip().lower()
    if part_type in ("image_url", "image", "input_image"):
        return True
    if "image_url" in part or "inlineData" in part or "inline_data" in part:
        return True
    return False


def count_message_images(messages: Sequence[Mapping[str, Any]]) -> int:
    """Count multimodal image / contact-sheet items across chat messages."""
    images = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for part in content:
                if isinstance(part, Mapping) and _is_image_part(part):
                    images += 1
    return images


def validate_vision_policy(
    messages: Sequence[Mapping[str, Any]],
    policy: VisionPolicyConfig | None = None,
) -> int:
    """Enforce Groq 3-image ceiling and local 1-contact-sheet policy; returns image count."""
    eff_policy = policy or VisionPolicyConfig()
    image_count = count_message_images(messages)
    if image_count > eff_policy.provider_max_images:
        raise VisionPolicyError(
            f"Request contains {image_count} images, exceeding provider maximum of "
            f"{eff_policy.provider_max_images} images."
        )
    if image_count > eff_policy.policy_max_images:
        raise VisionPolicyError(
            f"Request contains {image_count} images, violating local contact-sheet policy "
            f"(maximum {eff_policy.policy_max_images} contact sheet per call)."
        )
    return image_count


def estimate_tokens(
    messages: Sequence[Mapping[str, Any]],
    *,
    max_output_tokens: int = 512,
    tokens_per_image: int = VISION_TOKENS_PER_IMAGE,
) -> int:
    """Conservative stdlib heuristic for prompt + vision (2048/img) + completion tokens.

    Uses ~3.5 UTF-8 chars per token plus per-message framing overhead so multilingual
    (Portuguese/English) prompts, contact sheets, and JSON payloads do not overrun
    Groq's 8000 TPM cap.
    """
    prompt_chars = 0
    image_count = 0
    overhead_tokens = 4  # reply priming
    for msg in messages:
        overhead_tokens += 4
        role = str(msg.get("role", ""))
        prompt_chars += len(role)
        content = msg.get("content", "")
        if isinstance(content, str):
            prompt_chars += len(content)
        elif isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for part in content:
                if isinstance(part, Mapping):
                    if _is_image_part(part):
                        image_count += 1
                    else:
                        prompt_chars += len(str(part.get("text", "")))
                else:
                    prompt_chars += len(str(part))
        else:
            prompt_chars += len(str(content))

    estimated_prompt = (
        math.ceil(prompt_chars / 3.5)
        + overhead_tokens
        + (image_count * max(0, int(tokens_per_image)))
    )
    reserved_output = max(0, int(max_output_tokens))
    return max(1, estimated_prompt + reserved_output)


_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)


def extract_and_validate_json(raw_text: str) -> str:
    """Validate JSON locally, extracting from markdown fences or wrapper prose if needed."""
    stripped = (raw_text or "").strip()
    if not stripped:
        raise ResponseParseError("Local JSON validation failed: empty response text.")

    # 1) Exact JSON payload
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    # 2) Markdown ```json ... ``` fenced block
    for match in _FENCED_JSON_RE.finditer(stripped):
        candidate = match.group(1).strip()
        if candidate:
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue

    # 3) Best-effort balanced object/array extraction for preview vision models
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch in ("{", "["):
            try:
                _, end_offset = decoder.raw_decode(stripped[idx:])
                extracted = stripped[idx : idx + end_offset].strip()
                json.loads(extracted)
                return extracted
            except json.JSONDecodeError:
                continue

    raise ResponseParseError(
        "Local JSON validation failed: output did not contain a valid JSON payload."
    )


_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)


def _parse_duration_string(raw: str) -> float | None:
    """Parse durations like '12', '4.5s', '1m30s', '750ms', '1h2m'."""
    value = (raw or "").strip()
    if not value:
        return None
    try:
        numeric = float(value)
        return max(0.0, numeric) if math.isfinite(numeric) else None
    except ValueError:
        pass

    matches = list(_DURATION_TOKEN_RE.finditer(value))
    if not matches:
        return None
    consumed = "".join(m.group(0) for m in matches).replace(" ", "")
    if consumed.lower() != value.replace(" ", "").lower():
        return None

    total_seconds = 0.0
    for match in matches:
        amount = float(match.group(1))
        unit = match.group(2).lower()
        if unit == "ms":
            total_seconds += amount / 1000.0
        elif unit == "s":
            total_seconds += amount
        elif unit == "m":
            total_seconds += amount * 60.0
        elif unit == "h":
            total_seconds += amount * 3600.0
    return max(0.0, total_seconds)


def parse_retry_delay_headers(
    headers: Mapping[str, str] | None,
    *,
    now: float | None = None,
    default_seconds: float = 60.0,
) -> float:
    """Extract cooldown seconds from HTTP 429 `Retry-After` and `x-ratelimit-reset-*`."""
    if not headers:
        return max(0.0, default_seconds)

    current_ts = time.time() if now is None else now
    lower_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    parsed_delays: list[float] = []

    retry_after = lower_headers.get("retry-after")
    if retry_after:
        dur = _parse_duration_string(retry_after)
        if dur is not None:
            parsed_delays.append(dur)
        else:
            try:
                dt = email.utils.parsedate_to_datetime(retry_after)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = dt.timestamp() - current_ts
                parsed_delays.append(max(0.0, delta))
            except (TypeError, ValueError, OverflowError):
                pass

    for header_name in (
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset",
    ):
        raw_val = lower_headers.get(header_name)
        if raw_val:
            dur = _parse_duration_string(raw_val)
            if dur is not None:
                parsed_delays.append(dur)

    positive = [d for d in parsed_delays if d > 0.0]
    if positive:
        return max(positive)
    if parsed_delays:
        return 1.0
    return max(0.0, default_seconds)


# ---------------------------------------------------------------------------
# Atomic JSON Quota Ledger (shared org+model quota + per-(key, model) cooldowns)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reservation:
    """Active in-flight quota reservation for a `(provider, org_id, model)` bucket."""

    reservation_id: str
    bucket_key: str
    provider: str
    org_id: str
    model: str
    day_key: str
    minute_key: str
    estimated_tokens: int
    created_at: float
    expires_at: float


@dataclass(frozen=True)
class ReserveOutcome:
    """Result of attempting to reserve quota in `QuotaLedger`."""

    allowed: bool
    reservation: Reservation | None = None
    reason: str = ""
    cooldown_remaining: float = 0.0


class QuotaLedger:
    """Persistent, crash-safe JSON quota ledger with idempotent commit semantics.

    - Quota counters (RPD, RPM, TPM, TPD) are keyed by `"{provider}:{org_id}:{model}"`,
      so all keys belonging to the same Groq organization share a single quota budget.
    - Per-`(key_id, model)` 429 cooldowns are tracked inside the bucket's
      `key_cooldowns` map without multiplying organization quota.
    - `committed_idempotency_keys` prevents duplicate quota commits across retries/resumes.
    """

    SCHEMA_VERSION = 2

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
        reservation_ttl_seconds: float = 300.0,
    ) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._clock = clock
        self._ttl = max(1.0, float(reservation_ttl_seconds))
        self._thread_lock = threading.RLock()

    @staticmethod
    def make_bucket_key(provider: str, org_id: str, model: str) -> str:
        return f"{provider.strip().lower()}:{org_id.strip()}:{model.strip()}"

    @staticmethod
    def _window_keys(timestamp: float) -> tuple[str, str]:
        day_key = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
        minute_key = str(int(timestamp // 60))
        return day_key, minute_key

    def _acquire_file_lock(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = open(self._lock_path, "a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return lock_fh

    def _release_file_lock(self, lock_fh: Any) -> None:
        try:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "schema_version": self.SCHEMA_VERSION,
                "buckets": {},
                "committed_idempotency_keys": {},
            }
        raw_text = self.path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return {
                "schema_version": self.SCHEMA_VERSION,
                "buckets": {},
                "committed_idempotency_keys": {},
            }
        data = json.loads(raw_text)
        if not isinstance(data, dict) or not isinstance(data.get("buckets"), dict):
            return {
                "schema_version": self.SCHEMA_VERSION,
                "buckets": {},
                "committed_idempotency_keys": {},
            }
        if not isinstance(data.get("committed_idempotency_keys"), dict):
            data["committed_idempotency_keys"] = {}
        return data

    def _save_atomic_unlocked(self, state: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(state, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                tmp_fh.write(serialized)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    @staticmethod
    def _ensure_bucket(state: dict[str, Any], bucket_key: str) -> dict[str, Any]:
        buckets = state.setdefault("buckets", {})
        bucket = buckets.get(bucket_key)
        if not isinstance(bucket, dict):
            bucket = {
                "cooldown_until": 0.0,
                "cooldown_reason": "",
                "key_cooldowns": {},
                "days": {},
                "minutes": {},
                "reservations": {},
            }
            buckets[bucket_key] = bucket
        bucket.setdefault("cooldown_until", 0.0)
        bucket.setdefault("cooldown_reason", "")
        if not isinstance(bucket.get("key_cooldowns"), dict):
            bucket["key_cooldowns"] = {}
        bucket.setdefault("days", {})
        bucket.setdefault("minutes", {})
        bucket.setdefault("reservations", {})
        return bucket

    @staticmethod
    def _prune_idempotency_keys(state: dict[str, Any], now: float) -> bool:
        committed = state.get("committed_idempotency_keys")
        if not isinstance(committed, dict):
            state["committed_idempotency_keys"] = {}
            return True
        cutoff = max(0.0, now - 7 * 86400)
        stale = [
            k
            for k, meta in list(committed.items())
            if not isinstance(meta, Mapping)
            or float(meta.get("committed_at", 0.0)) < cutoff
        ]
        for k in stale:
            committed.pop(k, None)
        return bool(stale)

    @staticmethod
    def _prune_bucket(bucket: dict[str, Any], now: float) -> bool:
        """Remove expired reservations, expired cooldowns, and stale minute/day history."""
        mutated = False
        reservations: dict[str, Any] = bucket.get("reservations", {})
        expired_ids = [
            rid
            for rid, rdata in reservations.items()
            if float(rdata.get("expires_at", 0.0)) <= now
        ]
        for rid in expired_ids:
            reservations.pop(rid, None)
            mutated = True

        current_minute = int(now // 60)
        minutes: dict[str, Any] = bucket.get("minutes", {})
        stale_minutes = [
            mkey
            for mkey in list(minutes.keys())
            if not mkey.lstrip("-").isdigit() or int(mkey) < current_minute - 10
        ]
        for mkey in stale_minutes:
            minutes.pop(mkey, None)
            mutated = True

        cutoff_day = datetime.fromtimestamp(
            max(0.0, now - 7 * 86400), tz=timezone.utc
        ).strftime("%Y-%m-%d")
        days: dict[str, Any] = bucket.get("days", {})
        stale_days = [dkey for dkey in list(days.keys()) if dkey < cutoff_day]
        for dkey in stale_days:
            days.pop(dkey, None)
            mutated = True

        if float(bucket.get("cooldown_until", 0.0)) <= now and bucket.get(
            "cooldown_until", 0.0
        ):
            bucket["cooldown_until"] = 0.0
            bucket["cooldown_reason"] = ""
            mutated = True

        key_cooldowns: dict[str, Any] = bucket.get("key_cooldowns", {})
        expired_keys = [
            kid
            for kid, kmeta in list(key_cooldowns.items())
            if not isinstance(kmeta, Mapping)
            or float(kmeta.get("cooldown_until", 0.0)) <= now
        ]
        for kid in expired_keys:
            key_cooldowns.pop(kid, None)
            mutated = True

        return mutated

    @staticmethod
    def _effective_usage(
        bucket: Mapping[str, Any],
        day_key: str,
        minute_key: str,
    ) -> tuple[int, int, int, int]:
        day_entry = bucket.get("days", {}).get(day_key, {})
        min_entry = bucket.get("minutes", {}).get(minute_key, {})

        day_req = int(day_entry.get("requests", 0))
        day_tok = int(day_entry.get("tokens", 0))
        min_req = int(min_entry.get("requests", 0))
        min_tok = int(min_entry.get("tokens", 0))

        for rdata in bucket.get("reservations", {}).values():
            r_req = int(rdata.get("requests", 1))
            r_tok = int(rdata.get("estimated_tokens", 0))
            if rdata.get("day_key") == day_key:
                day_req += r_req
                day_tok += r_tok
            if rdata.get("minute_key") == minute_key:
                min_req += r_req
                min_tok += r_tok

        return day_req, day_tok, min_req, min_tok

    def try_reserve(
        self,
        *,
        provider: str,
        org_id: str,
        model: str,
        limits: ModelLimits,
        estimated_tokens: int,
    ) -> ReserveOutcome:
        """Atomically check bucket cooldown + minute/day limits and create a reservation."""
        tokens = max(1, int(estimated_tokens))
        bucket_key = self.make_bucket_key(provider, org_id, model)

        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                day_key, minute_key = self._window_keys(now)
                state = self._load_unlocked()
                bucket = self._ensure_bucket(state, bucket_key)
                mutated = self._prune_bucket(bucket, now)
                if self._prune_idempotency_keys(state, now):
                    mutated = True

                cooldown_until = float(bucket.get("cooldown_until", 0.0))
                if cooldown_until > now:
                    if mutated:
                        self._save_atomic_unlocked(state)
                    remaining = cooldown_until - now
                    reason = bucket.get("cooldown_reason") or "cooldown"
                    return ReserveOutcome(
                        allowed=False,
                        reason=f"cooldown_active({reason}:{remaining:.1f}s)",
                        cooldown_remaining=remaining,
                    )

                day_req, day_tok, min_req, min_tok = self._effective_usage(
                    bucket, day_key, minute_key
                )

                if limits.rpd is not None and day_req + 1 > limits.rpd:
                    if mutated:
                        self._save_atomic_unlocked(state)
                    return ReserveOutcome(
                        allowed=False,
                        reason=f"rpd_exceeded({day_req}/{limits.rpd})",
                    )
                if limits.rpm is not None and min_req + 1 > limits.rpm:
                    if mutated:
                        self._save_atomic_unlocked(state)
                    return ReserveOutcome(
                        allowed=False,
                        reason=f"rpm_exceeded({min_req}/{limits.rpm})",
                    )
                if limits.tpd is not None and day_tok + tokens > limits.tpd:
                    if mutated:
                        self._save_atomic_unlocked(state)
                    return ReserveOutcome(
                        allowed=False,
                        reason=f"tpd_exceeded({day_tok}+{tokens}>{limits.tpd})",
                    )
                if limits.tpm is not None and min_tok + tokens > limits.tpm:
                    if mutated:
                        self._save_atomic_unlocked(state)
                    return ReserveOutcome(
                        allowed=False,
                        reason=f"tpm_exceeded({min_tok}+{tokens}>{limits.tpm})",
                    )

                res_id = f"res_{uuid.uuid4().hex[:16]}"
                expires_at = now + self._ttl
                bucket["reservations"][res_id] = {
                    "created_at": now,
                    "expires_at": expires_at,
                    "day_key": day_key,
                    "minute_key": minute_key,
                    "requests": 1,
                    "estimated_tokens": tokens,
                }
                self._save_atomic_unlocked(state)

                reservation = Reservation(
                    reservation_id=res_id,
                    bucket_key=bucket_key,
                    provider=provider,
                    org_id=org_id,
                    model=model,
                    day_key=day_key,
                    minute_key=minute_key,
                    estimated_tokens=tokens,
                    created_at=now,
                    expires_at=expires_at,
                )
                return ReserveOutcome(allowed=True, reservation=reservation)
            finally:
                self._release_file_lock(lock_fh)

    def has_committed_idempotency_key(self, idempotency_key: str) -> bool:
        """Check whether `idempotency_key` has already committed quota."""
        clean_key = (idempotency_key or "").strip()
        if not clean_key:
            return False
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                state = self._load_unlocked()
                if self._prune_idempotency_keys(state, now):
                    self._save_atomic_unlocked(state)
                return clean_key in state.get("committed_idempotency_keys", {})
            finally:
                self._release_file_lock(lock_fh)

    def commit(
        self,
        reservation: Reservation,
        *,
        actual_tokens: int | None = None,
        idempotency_key: str | None = None,
    ) -> bool:
        """Convert an active reservation into permanent usage (idempotent by `idempotency_key`).

        Returns True if usage was newly committed, or False if `idempotency_key` was
        already committed previously (in which case the reservation is released cleanly
        without double-counting RPD/RPM/TPM/TPD).
        """
        final_tokens = max(
            0,
            int(
                actual_tokens
                if actual_tokens is not None
                else reservation.estimated_tokens
            ),
        )
        clean_idem = (idempotency_key or "").strip() or None
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                state = self._load_unlocked()
                self._prune_idempotency_keys(state, now)
                bucket = self._ensure_bucket(state, reservation.bucket_key)
                removed = bucket["reservations"].pop(reservation.reservation_id, None)
                self._prune_bucket(bucket, now)

                committed_map = state.setdefault("committed_idempotency_keys", {})
                if clean_idem and clean_idem in committed_map:
                    self._save_atomic_unlocked(state)
                    return False

                day_key = (
                    str(removed.get("day_key", reservation.day_key))
                    if isinstance(removed, Mapping)
                    else reservation.day_key
                )
                minute_key = (
                    str(removed.get("minute_key", reservation.minute_key))
                    if isinstance(removed, Mapping)
                    else reservation.minute_key
                )

                day_slot = bucket["days"].setdefault(
                    day_key, {"requests": 0, "tokens": 0}
                )
                day_slot["requests"] = int(day_slot.get("requests", 0)) + 1
                day_slot["tokens"] = int(day_slot.get("tokens", 0)) + final_tokens

                min_slot = bucket["minutes"].setdefault(
                    minute_key, {"requests": 0, "tokens": 0}
                )
                min_slot["requests"] = int(min_slot.get("requests", 0)) + 1
                min_slot["tokens"] = int(min_slot.get("tokens", 0)) + final_tokens

                if clean_idem:
                    committed_map[clean_idem] = {
                        "bucket_key": reservation.bucket_key,
                        "tokens": final_tokens,
                        "committed_at": now,
                    }

                self._save_atomic_unlocked(state)
                return True
            finally:
                self._release_file_lock(lock_fh)

    def release(self, reservation: Reservation) -> bool:
        """Release an uncommitted reservation so failed calls do not leak quota."""
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                state = self._load_unlocked()
                bucket = self._ensure_bucket(state, reservation.bucket_key)
                removed = bucket["reservations"].pop(reservation.reservation_id, None)
                mutated = self._prune_bucket(bucket, now)
                if removed is not None or mutated:
                    self._save_atomic_unlocked(state)
                return removed is not None
            finally:
                self._release_file_lock(lock_fh)

    def set_cooldown(
        self,
        *,
        provider: str,
        org_id: str,
        model: str,
        duration_seconds: float,
        reason: str = "http_429",
    ) -> float:
        """Activate or extend bucket-wide cooldown for `(provider, org_id, model)`."""
        bucket_key = self.make_bucket_key(provider, org_id, model)
        duration = max(0.0, float(duration_seconds))
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                state = self._load_unlocked()
                bucket = self._ensure_bucket(state, bucket_key)
                self._prune_bucket(bucket, now)
                target_until = now + duration
                if target_until >= float(bucket.get("cooldown_until", 0.0)):
                    bucket["cooldown_until"] = target_until
                    bucket["cooldown_reason"] = reason
                self._save_atomic_unlocked(state)
                return float(bucket["cooldown_until"])
            finally:
                self._release_file_lock(lock_fh)

    def set_key_cooldown(
        self,
        *,
        provider: str,
        org_id: str,
        key_id: str,
        model: str,
        duration_seconds: float,
        reason: str = "http_429",
    ) -> float:
        """Activate or extend 429 cooldown for a specific `(key_id, model)` within an org."""
        bucket_key = self.make_bucket_key(provider, org_id, model)
        clean_key_id = key_id.strip()
        duration = max(0.0, float(duration_seconds))
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                state = self._load_unlocked()
                bucket = self._ensure_bucket(state, bucket_key)
                self._prune_bucket(bucket, now)
                key_cooldowns = bucket.setdefault("key_cooldowns", {})
                existing = key_cooldowns.get(clean_key_id)
                prev_until = (
                    float(existing.get("cooldown_until", 0.0))
                    if isinstance(existing, Mapping)
                    else 0.0
                )
                target_until = max(prev_until, now + duration)
                key_cooldowns[clean_key_id] = {
                    "cooldown_until": target_until,
                    "reason": reason,
                }
                self._save_atomic_unlocked(state)
                return target_until
            finally:
                self._release_file_lock(lock_fh)

    def get_key_cooldown_remaining(
        self,
        *,
        provider: str,
        org_id: str,
        key_id: str,
        model: str,
    ) -> tuple[float, str]:
        """Return `(remaining_seconds, reason)` for a `(key_id, model)` cooldown."""
        snap = self.get_bucket_snapshot(provider=provider, org_id=org_id, model=model)
        kmeta = snap.get("key_cooldowns", {}).get(key_id.strip())
        if not isinstance(kmeta, Mapping):
            return 0.0, ""
        return float(kmeta.get("cooldown_remaining", 0.0)), str(kmeta.get("reason", ""))

    def get_bucket_snapshot(
        self,
        *,
        provider: str,
        org_id: str,
        model: str,
    ) -> dict[str, Any]:
        """Return current committed + reserved usage and bucket/key cooldown states."""
        bucket_key = self.make_bucket_key(provider, org_id, model)
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                now = float(self._clock())
                day_key, minute_key = self._window_keys(now)
                state = self._load_unlocked()
                bucket = self._ensure_bucket(state, bucket_key)
                if self._prune_bucket(bucket, now):
                    self._save_atomic_unlocked(state)
                day_req, day_tok, min_req, min_tok = self._effective_usage(
                    bucket, day_key, minute_key
                )
                cooldown_until = float(bucket.get("cooldown_until", 0.0))
                key_cooldowns_snap: dict[str, dict[str, Any]] = {}
                for kid, kmeta in bucket.get("key_cooldowns", {}).items():
                    if isinstance(kmeta, Mapping):
                        k_until = float(kmeta.get("cooldown_until", 0.0))
                        if k_until > now:
                            key_cooldowns_snap[str(kid)] = {
                                "cooldown_until": k_until,
                                "cooldown_remaining": max(0.0, k_until - now),
                                "reason": str(kmeta.get("reason", "")),
                            }
                return {
                    "bucket_key": bucket_key,
                    "day_key": day_key,
                    "minute_key": minute_key,
                    "day_requests": day_req,
                    "day_tokens": day_tok,
                    "minute_requests": min_req,
                    "minute_tokens": min_tok,
                    "active_reservations": len(bucket.get("reservations", {})),
                    "cooldown_until": cooldown_until,
                    "cooldown_remaining": max(0.0, cooldown_until - now),
                    "cooldown_reason": str(bucket.get("cooldown_reason", "")),
                    "key_cooldowns": key_cooldowns_snap,
                }
            finally:
                self._release_file_lock(lock_fh)


# ---------------------------------------------------------------------------
# Atomic CheckpointStore (job_id + step + idempotency_key + provider state)
# ---------------------------------------------------------------------------


def derive_idempotency_key(
    *,
    job_id: str,
    step: str,
    task: str,
    messages: Sequence[Mapping[str, Any]],
    json_mode: bool = False,
) -> str:
    """Derive a deterministic SHA-256 idempotency key for `(job_id, step)` requests."""
    canonical = json.dumps(
        {
            "job_id": job_id.strip(),
            "step": step.strip(),
            "task": task.strip().lower(),
            "json_mode": bool(json_mode),
            "messages": list(messages),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
    return f"idem_{job_id.strip()}_{step.strip()}_{digest}"


@dataclass(frozen=True)
class CheckpointRecord:
    """Atomic execution checkpoint for a `(job_id, step)` stage across provider fallbacks."""

    job_id: str
    step: str
    idempotency_key: str
    status: Literal["in_progress", "completed", "failed"]
    task: str
    active_provider: str | None = None
    active_model: str | None = None
    key_alias: str | None = None
    fallback_used: bool = False
    quota_committed: bool = False
    attempt_count: int = 0
    attempts: tuple[dict[str, Any], ...] = ()
    response: dict[str, Any] | None = None
    state_payload: dict[str, Any] = field(default_factory=dict)
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "step": self.step,
            "idempotency_key": self.idempotency_key,
            "status": self.status,
            "task": self.task,
            "active_provider": self.active_provider,
            "active_model": self.active_model,
            "key_alias": self.key_alias,
            "fallback_used": self.fallback_used,
            "quota_committed": self.quota_committed,
            "attempt_count": self.attempt_count,
            "attempts": [dict(a) for a in self.attempts],
            "response": copy.deepcopy(self.response),
            "state_payload": copy.deepcopy(self.state_payload),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckpointRecord:
        raw_attempts = data.get("attempts", ())
        attempts = (
            tuple(dict(a) for a in raw_attempts if isinstance(a, Mapping))
            if isinstance(raw_attempts, Sequence)
            else ()
        )
        raw_resp = data.get("response")
        resp_dict = copy.deepcopy(dict(raw_resp)) if isinstance(raw_resp, Mapping) else None
        raw_state = data.get("state_payload")
        state_dict = (
            copy.deepcopy(dict(raw_state)) if isinstance(raw_state, Mapping) else {}
        )
        return cls(
            job_id=str(data["job_id"]),
            step=str(data["step"]),
            idempotency_key=str(data["idempotency_key"]),
            status=str(data["status"]),  # type: ignore[arg-type]
            task=str(data.get("task", "strong")),
            active_provider=(
                str(data["active_provider"])
                if data.get("active_provider") is not None
                else None
            ),
            active_model=(
                str(data["active_model"])
                if data.get("active_model") is not None
                else None
            ),
            key_alias=(
                str(data["key_alias"]) if data.get("key_alias") is not None else None
            ),
            fallback_used=bool(data.get("fallback_used", False)),
            quota_committed=bool(data.get("quota_committed", False)),
            attempt_count=int(data.get("attempt_count", 0)),
            attempts=attempts,
            response=resp_dict,
            state_payload=state_dict,
            updated_at=float(data.get("updated_at", 0.0)),
        )


@runtime_checkable
class CheckpointStore(Protocol):
    """Atomic persistence interface for job+step checkpoints."""

    def load(self, job_id: str, step: str) -> CheckpointRecord | None: ...

    def save(self, record: CheckpointRecord) -> None: ...


class InMemoryCheckpointStore:
    """Thread-safe atomic in-memory `CheckpointStore` implementation."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.RLock()

    def load(self, job_id: str, step: str) -> CheckpointRecord | None:
        key = (job_id.strip(), step.strip())
        with self._lock:
            raw = self._records.get(key)
            return CheckpointRecord.from_dict(raw) if raw is not None else None

    def save(self, record: CheckpointRecord) -> None:
        key = (record.job_id.strip(), record.step.strip())
        serialized = json.loads(
            _redact_text(json.dumps(record.to_dict(), ensure_ascii=False))
        )
        with self._lock:
            self._records[key] = serialized


class FileCheckpointStore:
    """Crash-safe atomic JSON `CheckpointStore` backed by `flock` + `fsync` + `os.replace`."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: str | Path,
        *,
        redact_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._redact_fn = redact_fn or _redact_text
        self._thread_lock = threading.RLock()

    @staticmethod
    def _record_key(job_id: str, step: str) -> str:
        return f"{job_id.strip()}::{step.strip()}"

    def _acquire_file_lock(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = open(self._lock_path, "a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        return lock_fh

    def _release_file_lock(self, lock_fh: Any) -> None:
        try:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": self.SCHEMA_VERSION, "checkpoints": {}}
        raw_text = self.path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return {"schema_version": self.SCHEMA_VERSION, "checkpoints": {}}
        data = json.loads(raw_text)
        if not isinstance(data, dict) or not isinstance(data.get("checkpoints"), dict):
            return {"schema_version": self.SCHEMA_VERSION, "checkpoints": {}}
        return data

    def _save_atomic_unlocked(self, state: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw_json = json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        safe_json = self._redact_fn(raw_json)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
                tmp_fh.write(safe_json)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
            os.replace(tmp_path, self.path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def load(self, job_id: str, step: str) -> CheckpointRecord | None:
        rkey = self._record_key(job_id, step)
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                state = self._load_unlocked()
                entry = state.get("checkpoints", {}).get(rkey)
                if not isinstance(entry, Mapping):
                    return None
                return CheckpointRecord.from_dict(entry)
            finally:
                self._release_file_lock(lock_fh)

    def save(self, record: CheckpointRecord) -> None:
        rkey = self._record_key(record.job_id, record.step)
        with self._thread_lock:
            lock_fh = self._acquire_file_lock()
            try:
                state = self._load_unlocked()
                state.setdefault("checkpoints", {})[rkey] = record.to_dict()
                self._save_atomic_unlocked(state)
            finally:
                self._release_file_lock(lock_fh)


# ---------------------------------------------------------------------------
# Resident Local Model Fallback Interface & Base Adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalGenerationResult:
    """Normalized output returned by a resident `LocalModelAdapter`."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str | None = "stop"
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LocalModelAdapter(Protocol):
    """Injectable resident local LLM/VLM interface (preloaded once, never unloaded between calls)."""

    def preload(self) -> None:
        """Load model weights/context into resident memory if not already loaded."""
        ...

    def healthcheck(self) -> bool:
        """Return True when the resident local model is loaded and ready to serve."""
        ...

    def generate(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str:
        """Run inference against the already-loaded resident model without unloading afterwards."""
        ...


class ResidentLocalModelAdapter:
    """Concrete resident `LocalModelAdapter` wrapper keeping model state warm across calls."""

    def __init__(
        self,
        generator_fn: Callable[
            ..., LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str
        ],
        *,
        preload_hook: Callable[[], None] | None = None,
        healthcheck_hook: Callable[[], bool] | None = None,
    ) -> None:
        self._generator_fn = generator_fn
        self._preload_hook = preload_hook
        self._healthcheck_hook = healthcheck_hook
        self._loaded = False
        self._preload_count = 0
        self._generate_count = 0
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def preload_count(self) -> int:
        with self._lock:
            return self._preload_count

    @property
    def generate_count(self) -> int:
        with self._lock:
            return self._generate_count

    def preload(self) -> None:
        """Idempotently preload resident model once; never unloads between calls."""
        with self._lock:
            if self._loaded:
                return
            if self._preload_hook is not None:
                self._preload_hook()
            self._loaded = True
            self._preload_count += 1

    def healthcheck(self) -> bool:
        with self._lock:
            if not self._loaded:
                return False
            if self._healthcheck_hook is not None:
                return bool(self._healthcheck_hook())
            return True

    def generate(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str:
        with self._lock:
            if not self._loaded:
                self.preload()
            self._generate_count += 1
        # Keep self._loaded = True permanently across invocations (never unload).
        return self._generator_fn(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )


class OnDemandLocalModelAdapter:
    """Fallback local sob demanda (Regra 3): NAO fica carregado na GPU/RAM.

    So carrega pesos do cache local quando as APIs Groq/Gemma falham ou exaurem,
    e descarrega imediatamente ao terminar a geracao (liberando VRAM/RAM).
    """

    on_demand: bool = True

    def __init__(
        self,
        generator_fn: Callable[
            ..., LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str
        ],
        *,
        load_hook: Callable[[], None] | None = None,
        unload_hook: Callable[[], None] | None = None,
        healthcheck_hook: Callable[[], bool] | None = None,
    ) -> None:
        self._generator_fn = generator_fn
        self._load_hook = load_hook
        self._unload_hook = unload_hook
        self._healthcheck_hook = healthcheck_hook
        self._loaded = False
        self._load_count = 0
        self._unload_count = 0
        self._generate_count = 0
        self.event_history: list[str] = []
        self._lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def load_count(self) -> int:
        with self._lock:
            return self._load_count

    @property
    def unload_count(self) -> int:
        with self._lock:
            return self._unload_count

    @property
    def generate_count(self) -> int:
        with self._lock:
            return self._generate_count

    def preload(self) -> None:
        """Carrega modelo de reserva sob demanda (chamado apenas no fallback)."""
        with self._lock:
            if self._loaded:
                return
            if self._load_hook is not None:
                self._load_hook()
            self._loaded = True
            self._load_count += 1
            self.event_history.append("RESERVE_LOAD")

    def unload(self) -> None:
        """Descarrega modelo de reserva imediatamente apos o uso e libera VRAM/RAM."""
        with self._lock:
            if not self._loaded:
                return
            try:
                if self._unload_hook is not None:
                    self._unload_hook()
            finally:
                self._loaded = False
                self._unload_count += 1
                gc.collect()
                try:
                    import torch  # type: ignore[import-not-found]

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
                self.event_history.append("RESERVE_UNLOAD")

    def healthcheck(self) -> bool:
        with self._lock:
            if not self._loaded:
                return False
            if self._healthcheck_hook is not None:
                return bool(self._healthcheck_hook())
            return True

    def generate(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str:
        with self._lock:
            if not self._loaded:
                self.preload()
            self._generate_count += 1
        try:
            return self._generator_fn(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        finally:
            self.unload()


# ---------------------------------------------------------------------------
# Injectable HTTP Transport & Provider Request/Response Parsers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HttpRequest:
    """Immutable HTTP request passed to an `HttpTransport`."""

    method: str
    url: str
    headers: Mapping[str, str]
    body: bytes
    timeout_seconds: float = 45.0


@dataclass(frozen=True)
class HttpResponse:
    """Immutable HTTP response returned by an `HttpTransport`."""

    status_code: int
    headers: Mapping[str, str]
    body: bytes

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


class HttpTransport(Protocol):
    """Injectable transport boundary so tests never open real network sockets."""

    def __call__(self, request: HttpRequest) -> HttpResponse: ...


class UrllibTransport:
    """Default stdlib `urllib.request` HTTP transport."""

    def __call__(self, request: HttpRequest) -> HttpResponse:
        req = urllib.request.Request(
            url=request.url,
            data=request.body,
            headers=dict(request.headers),
            method=request.method,
        )
        try:
            with urllib.request.urlopen(req, timeout=request.timeout_seconds) as resp:
                status = int(getattr(resp, "status", resp.getcode()))
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                payload = resp.read()
                return HttpResponse(
                    status_code=status,
                    headers=resp_headers,
                    body=payload,
                )
        except urllib.error.HTTPError as exc:
            err_headers = (
                {k.lower(): v for k, v in exc.headers.items()}
                if exc.headers is not None
                else {}
            )
            err_body = exc.read() if exc.fp is not None else b""
            return HttpResponse(
                status_code=int(exc.code),
                headers=err_headers,
                body=err_body,
            )


@dataclass(frozen=True)
class ParsedCompletion:
    """Normalized completion parsed from Groq, Gemini, or resident Local output."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str | None
    raw: dict[str, Any]


def build_groq_request(
    *,
    api_key: str,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    json_mode: bool = False,
    best_effort_json: bool = False,
    endpoint_url: str = GROQ_CHAT_COMPLETIONS_URL,
    timeout_seconds: float = 45.0,
) -> HttpRequest:
    """Build an OpenAI-compatible Groq `chat/completions` HTTP request.

    When `best_effort_json=True` (used for preview vision `qwen/qwen3.8-27b`), omits wire
    `response_format` so preview multimodal endpoints do not reject the call with HTTP 400
    while `LLMRouter` enforces local JSON extraction/validation on the response.
    """
    payload_messages = [
        {"role": str(m["role"]), "content": m["content"]} for m in messages
    ]
    payload: dict[str, Any] = {
        "model": model,
        "messages": payload_messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if json_mode and not best_effort_json:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "FabricaVideoRouter/2.0",
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return HttpRequest(
        method="POST",
        url=endpoint_url,
        headers=headers,
        body=body,
        timeout_seconds=timeout_seconds,
    )


def parse_groq_response(body_text: str) -> ParsedCompletion:
    """Parse an OpenAI-compatible Groq `chat/completions` JSON payload."""
    try:
        data = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"Invalid JSON from Groq: {exc.msg}") from exc

    if not isinstance(data, dict):
        raise ResponseParseError("Groq response JSON root must be an object.")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ResponseParseError("Groq response missing non-empty 'choices' list.")

    first = choices[0]
    if not isinstance(first, Mapping):
        raise ResponseParseError("Groq choice entry must be an object.")

    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ResponseParseError("Groq choice missing 'message' object.")

    raw_content = message.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        text = "".join(parts)
    else:
        raise ResponseParseError("Groq message 'content' is missing or null.")

    usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
    prompt_tokens = max(0, int(usage.get("prompt_tokens", 0) or 0))
    completion_tokens = max(0, int(usage.get("completion_tokens", 0) or 0))
    total_raw = usage.get("total_tokens")
    total_tokens = (
        max(0, int(total_raw))
        if total_raw is not None
        else prompt_tokens + completion_tokens
    )
    finish_reason = (
        str(first["finish_reason"])
        if first.get("finish_reason") is not None
        else None
    )

    return ParsedCompletion(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        raw=copy.deepcopy(data),
    )


_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)


def _convert_content_to_gemini_parts(raw_content: Any) -> list[dict[str, Any]]:
    if isinstance(raw_content, str):
        return [{"text": raw_content}]
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes)):
        gemini_parts: list[dict[str, Any]] = []
        has_non_text = any(
            isinstance(p, Mapping) and _is_image_part(p) for p in raw_content
        )
        if not has_non_text:
            joined = "\n".join(
                str(p.get("text", "")) if isinstance(p, Mapping) else str(p)
                for p in raw_content
            )
            return [{"text": joined}]
        for part in raw_content:
            if isinstance(part, Mapping):
                if _is_image_part(part):
                    inline = part.get("inlineData") or part.get("inline_data")
                    if isinstance(inline, Mapping):
                        gemini_parts.append(
                            {
                                "inlineData": {
                                    "mimeType": str(
                                        inline.get(
                                            "mimeType",
                                            inline.get("mime_type", "image/jpeg"),
                                        )
                                    ),
                                    "data": str(inline.get("data", "")),
                                }
                            }
                        )
                        continue
                    img_url_obj = part.get("image_url")
                    url_str = (
                        str(img_url_obj.get("url", ""))
                        if isinstance(img_url_obj, Mapping)
                        else str(img_url_obj or "")
                    )
                    m = _DATA_URI_RE.match(url_str.strip())
                    if m:
                        gemini_parts.append(
                            {
                                "inlineData": {
                                    "mimeType": m.group(1),
                                    "data": m.group(2),
                                }
                            }
                        )
                    else:
                        gemini_parts.append({"text": f"[contact_sheet:{url_str}]"})
                elif "text" in part:
                    gemini_parts.append({"text": str(part.get("text", ""))})
            else:
                gemini_parts.append({"text": str(part)})
        return gemini_parts or [{"text": ""}]
    return [{"text": str(raw_content)}]


def build_gemini_request(
    *,
    api_key: str,
    model: str = DEFAULT_GEMMA_MODEL,
    messages: Sequence[Mapping[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    json_mode: bool = False,
    base_url: str = GEMINI_API_BASE_URL,
    endpoint_url: str | None = None,
    timeout_seconds: float = 45.0,
) -> HttpRequest:
    """Build a Gemini API `generateContent` request using header `x-goog-api-key`."""
    system_chunks: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        raw_content = msg.get("content", "")
        if role == "system":
            if isinstance(raw_content, str):
                text_val = raw_content
            elif isinstance(raw_content, Sequence) and not isinstance(
                raw_content, (str, bytes)
            ):
                text_val = "\n".join(
                    str(p.get("text", "")) if isinstance(p, Mapping) else str(p)
                    for p in raw_content
                )
            else:
                text_val = str(raw_content)
            if text_val:
                system_chunks.append(text_val)
        elif role in ("assistant", "model"):
            contents.append(
                {"role": "model", "parts": _convert_content_to_gemini_parts(raw_content)}
            )
        else:
            contents.append(
                {"role": "user", "parts": _convert_content_to_gemini_parts(raw_content)}
            )

    if not contents:
        fallback_text = "\n\n".join(system_chunks) if system_chunks else ""
        system_chunks = []
        contents.append({"role": "user", "parts": [{"text": fallback_text}]})

    generation_config: dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_tokens),
    }
    if json_mode:
        generation_config["responseMimeType"] = "application/json"

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": generation_config,
    }
    if system_chunks:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_chunks)}]
        }

    url = endpoint_url or f"{base_url.rstrip('/')}/{model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "FabricaVideoRouter/2.0",
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return HttpRequest(
        method="POST",
        url=url,
        headers=headers,
        body=body,
        timeout_seconds=timeout_seconds,
    )


def parse_gemini_response(body_text: str) -> ParsedCompletion:
    """Parse a Gemini API `generateContent` JSON response."""
    try:
        data = json.loads(body_text)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(f"Invalid JSON from Gemini API: {exc.msg}") from exc

    if not isinstance(data, dict):
        raise ResponseParseError("Gemini response JSON root must be an object.")

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        feedback = data.get("promptFeedback")
        block_reason = (
            feedback.get("blockReason") if isinstance(feedback, Mapping) else None
        )
        if block_reason:
            raise ResponseParseError(
                f"Gemini blocked prompt with blockReason={block_reason!r}."
            )
        raise ResponseParseError("Gemini response missing non-empty 'candidates' list.")

    first = candidates[0]
    if not isinstance(first, Mapping):
        raise ResponseParseError("Gemini candidate entry must be an object.")

    finish_reason = (
        str(first["finishReason"]) if first.get("finishReason") is not None else None
    )
    content = first.get("content")
    if not isinstance(content, Mapping):
        raise ResponseParseError(
            f"Gemini candidate missing 'content' (finishReason={finish_reason!r})."
        )

    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ResponseParseError("Gemini candidate content missing 'parts' list.")

    visible_texts = [
        p["text"]
        for p in parts
        if isinstance(p, Mapping)
        and isinstance(p.get("text"), str)
        and not p.get("thought", False)
    ]
    if not visible_texts:
        visible_texts = [
            p["text"]
            for p in parts
            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        ]
    if not visible_texts:
        raise ResponseParseError("Gemini candidate parts did not contain text.")

    usage = (
        data.get("usageMetadata")
        if isinstance(data.get("usageMetadata"), Mapping)
        else {}
    )
    prompt_tokens = max(0, int(usage.get("promptTokenCount", 0) or 0))
    completion_tokens = max(0, int(usage.get("candidatesTokenCount", 0) or 0))
    total_raw = usage.get("totalTokenCount")
    total_tokens = (
        max(0, int(total_raw))
        if total_raw is not None
        else prompt_tokens + completion_tokens
    )

    return ParsedCompletion(
        text="".join(visible_texts),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        raw=copy.deepcopy(data),
    )


def _normalize_local_completion(
    raw_output: LocalGenerationResult | ParsedCompletion | Mapping[str, Any] | str,
    *,
    estimated_tokens: int,
) -> ParsedCompletion:
    if isinstance(raw_output, ParsedCompletion):
        return raw_output
    if isinstance(raw_output, LocalGenerationResult):
        total = (
            raw_output.total_tokens
            if raw_output.total_tokens > 0
            else (raw_output.prompt_tokens + raw_output.completion_tokens)
            or estimated_tokens
        )
        return ParsedCompletion(
            text=raw_output.text,
            prompt_tokens=raw_output.prompt_tokens,
            completion_tokens=raw_output.completion_tokens,
            total_tokens=total,
            finish_reason=raw_output.finish_reason,
            raw=copy.deepcopy(raw_output.raw),
        )
    if isinstance(raw_output, str):
        return ParsedCompletion(
            text=raw_output,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=estimated_tokens,
            finish_reason="stop",
            raw={"source": "local_str"},
        )
    if isinstance(raw_output, Mapping):
        if "text" not in raw_output:
            raise ResponseParseError("LocalModelAdapter mapping output missing 'text'.")
        p_tok = max(0, int(raw_output.get("prompt_tokens", 0) or 0))
        c_tok = max(0, int(raw_output.get("completion_tokens", 0) or 0))
        t_tok = max(
            0,
            int(
                raw_output.get("total_tokens", p_tok + c_tok or estimated_tokens)
                or estimated_tokens
            ),
        )
        return ParsedCompletion(
            text=str(raw_output["text"]),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            finish_reason=(
                str(raw_output["finish_reason"])
                if raw_output.get("finish_reason") is not None
                else "stop"
            ),
            raw=copy.deepcopy(dict(raw_output)),
        )
    raise ResponseParseError(
        f"Unsupported LocalModelAdapter output type {type(raw_output).__name__!r}."
    )


# ---------------------------------------------------------------------------
# Circuit Breaker State & LLM Router Orchestration
# ---------------------------------------------------------------------------


@dataclass
class _KeyModelCircuitState:
    """In-memory health & circuit-breaker state for `(key_id, model)`."""

    consecutive_failures: int = 0
    state: Literal["closed", "open", "half_open"] = "closed"
    open_until: float = 0.0
    last_latency_ms: float = 0.0
    total_successes: int = 0
    total_failures: int = 0


@dataclass(frozen=True)
class AttemptRecord:
    """Audit record for a single routing candidate evaluation (free of secrets)."""

    provider: str
    org_id: str
    model: str
    key_id: str | None
    outcome: str
    detail: str = ""
    status_code: int | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "org_id": self.org_id,
            "model": self.model,
            "key_id": self.key_id,
            "outcome": self.outcome,
            "detail": self.detail,
            "status_code": self.status_code,
            "latency_ms": round(self.latency_ms, 3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AttemptRecord:
        return cls(
            provider=str(data.get("provider", "")),
            org_id=str(data.get("org_id", "")),
            model=str(data.get("model", "")),
            key_id=(
                str(data["key_id"]) if data.get("key_id") is not None else None
            ),
            outcome=str(data.get("outcome", "")),
            detail=str(data.get("detail", "")),
            status_code=(
                int(data["status_code"])
                if data.get("status_code") is not None
                else None
            ),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM output returned across Groq, Gemma 4 API, or Resident Local."""

    text: str
    provider: ProviderName
    model: str
    org_id: str
    key_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str | None = None
    fallback_used: bool = False
    resumed_from_checkpoint: bool = False
    idempotency_key: str | None = None
    attempts: tuple[AttemptRecord, ...] = ()
    raw_response: dict[str, Any] | None = None

    def to_checkpoint_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "org_id": self.org_id,
            "key_id": self.key_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "finish_reason": self.finish_reason,
            "fallback_used": self.fallback_used,
            "idempotency_key": self.idempotency_key,
            "attempts": [a.to_dict() for a in self.attempts],
        }

    @classmethod
    def from_checkpoint_payload(
        cls,
        data: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> LLMResponse:
        raw_attempts = data.get("attempts", ())
        attempts = (
            tuple(
                AttemptRecord.from_dict(a)
                for a in raw_attempts
                if isinstance(a, Mapping)
            )
            if isinstance(raw_attempts, Sequence)
            else ()
        )
        return cls(
            text=str(data["text"]),
            provider=str(data["provider"]),  # type: ignore[arg-type]
            model=str(data["model"]),
            org_id=str(data["org_id"]),
            key_id=str(data["key_id"]),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            finish_reason=(
                str(data["finish_reason"])
                if data.get("finish_reason") is not None
                else None
            ),
            fallback_used=bool(data.get("fallback_used", False)),
            resumed_from_checkpoint=True,
            idempotency_key=idempotency_key or data.get("idempotency_key"),
            attempts=attempts,
            raw_response=None,
        )


class LLMRouter:
    """Quota-aware, AUP-compliant Groq -> Gemma 4 API -> Resident Local router."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        *,
        secret_provider: SecretProvider | None = None,
        transport: HttpTransport | None = None,
        clock: Callable[[], float] = time.time,
        ledger: QuotaLedger | None = None,
        local_adapter: LocalModelAdapter | None = None,
        preload_local: bool | None = None,
        checkpoint_store: CheckpointStore | None = None,
        on_checkpoint: Callable[[CheckpointRecord], None] | None = None,
    ) -> None:
        self.config = config if config is not None else RouterConfig.default()
        validate_compliance(self.config)

        self.secret_provider = (
            secret_provider if secret_provider is not None else SecretProvider()
        )
        self.transport: HttpTransport = (
            transport if transport is not None else UrllibTransport()
        )
        self._clock = clock
        self.ledger = (
            ledger
            if ledger is not None
            else QuotaLedger(
                self.config.ledger_path,
                clock=clock,
                reservation_ttl_seconds=self.config.reservation_ttl_seconds,
            )
        )
        self.local_adapter = local_adapter
        self.checkpoint_store: CheckpointStore | None = (
            checkpoint_store
            if checkpoint_store is not None
            else (
                FileCheckpointStore(
                    self.config.checkpoint_path,
                    redact_fn=self.secret_provider.redact,
                )
                if self.config.checkpoint_path is not None
                else None
            )
        )
        self.on_checkpoint = on_checkpoint

        self._key_disabled_until: dict[str, float] = {}
        self._circuits: dict[tuple[str, str], _KeyModelCircuitState] = {}
        self._swrr_current_weights: dict[tuple[str, str], dict[str, float]] = {}
        self._lock = threading.RLock()

        is_on_demand_local = bool(getattr(self.local_adapter, "on_demand", False))
        should_preload = (
            (False if is_on_demand_local else self.config.preload_local_on_init)
            if preload_local is None
            else bool(preload_local)
        )
        if self.local_adapter is not None and should_preload:
            self.local_adapter.preload()

    # ------------------------------------------------------------------
    # Catalog & Audio/TTS Policy Inspection Helpers
    # ------------------------------------------------------------------

    def resolve_task(self, task: str) -> str:
        """Resolve a task or agent role alias to its canonical routing tier."""
        return resolve_task_tier(
            task,
            custom_aliases=self.config.task_role_aliases,
            available_routes=self.config.task_routes,
        )

    def get_audio_model_config(
        self, role: Literal["asr", "asr_default", "asr_qc"] | str = "asr_default"
    ) -> AudioModelConfig:
        """Return configured Groq Whisper ASR model & ASH/ASD limits for `asr` or `asr_qc`."""
        tier = self.resolve_task(role)
        target_role = "asr_qc" if tier == "asr_qc" else "asr_default"
        for audio_cfg in self.config.groq_audio_models:
            if audio_cfg.enabled and audio_cfg.role == target_role:
                return audio_cfg
        raise UnsupportedModalityError(
            f"No enabled Groq audio ASR model configured for role {role!r}."
        )

    def validate_tts_request(self, model: str, language: str = "pt-BR") -> None:
        """Enforce TTS compliance (Orpheus English/Arabic disabled for `pt`/`pt-BR`)."""
        validate_tts_language(model, language, policy=self.config.tts_policy)

    # ------------------------------------------------------------------
    # Key Health, Cooldowns, Circuit Breaker & Weighted Round-Robin
    # ------------------------------------------------------------------

    def _is_key_auth_healthy(self, key_id: str) -> bool:
        now = float(self._clock())
        with self._lock:
            until = self._key_disabled_until.get(key_id, 0.0)
            if until <= now:
                self._key_disabled_until.pop(key_id, None)
                return True
            return False

    def _disable_key_temporarily(self, key_id: str, duration_seconds: float) -> None:
        now = float(self._clock())
        with self._lock:
            self._key_disabled_until[key_id] = now + max(0.0, duration_seconds)

    def set_key_cooldown(
        self,
        *,
        key_id: str,
        model: str,
        duration_seconds: float,
        provider: str = "groq",
        org_id: str | None = None,
        reason: str = "http_429",
    ) -> float:
        """Place a specific `(key_id, model)` into cooldown while keeping sibling keys active."""
        resolved_org = org_id
        if resolved_org is None:
            for cred in self.config.credentials:
                if cred.key_id == key_id:
                    resolved_org = cred.org_id or f"{cred.provider}_default"
                    provider = cred.provider
                    break
        if not resolved_org:
            resolved_org = f"{provider}_default"
        return self.ledger.set_key_cooldown(
            provider=provider,
            org_id=resolved_org,
            key_id=key_id,
            model=model,
            duration_seconds=duration_seconds,
            reason=reason,
        )

    def _check_circuit(
        self, key_id: str, model: str
    ) -> tuple[bool, float, str]:
        """Return `(allowed, open_remaining_seconds, circuit_state)` for `(key_id, model)`."""
        now = float(self._clock())
        with self._lock:
            cb = self._circuits.setdefault((key_id, model), _KeyModelCircuitState())
            if cb.state == "open":
                if now >= cb.open_until:
                    cb.state = "half_open"
                    return True, 0.0, "half_open"
                return False, cb.open_until - now, "open"
            return True, 0.0, cb.state

    def _record_key_model_success(
        self, key_id: str, model: str, latency_ms: float
    ) -> None:
        with self._lock:
            cb = self._circuits.setdefault((key_id, model), _KeyModelCircuitState())
            cb.consecutive_failures = 0
            cb.state = "closed"
            cb.open_until = 0.0
            cb.last_latency_ms = max(0.0, latency_ms)
            cb.total_successes += 1

    def _record_key_model_failure(
        self, key_id: str, model: str, latency_ms: float
    ) -> str:
        now = float(self._clock())
        threshold = self.config.circuit_breaker_failure_threshold
        reset_sec = self.config.circuit_breaker_reset_seconds
        with self._lock:
            cb = self._circuits.setdefault((key_id, model), _KeyModelCircuitState())
            cb.consecutive_failures += 1
            cb.total_failures += 1
            cb.last_latency_ms = max(0.0, latency_ms)
            if cb.state == "half_open" or cb.consecutive_failures >= threshold:
                cb.state = "open"
                cb.open_until = now + max(1.0, reset_sec)
            return cb.state

    def _get_key_health_score(self, key_id: str, model: str) -> float:
        with self._lock:
            cb = self._circuits.get((key_id, model))
            if cb is None:
                return 1.0
            if cb.state == "open":
                return 0.0
            if cb.state == "half_open":
                return 0.25
            return max(0.1, 1.0 / (1.0 + 0.5 * cb.consecutive_failures))

    def get_key_health(self, key_id: str, model: str) -> dict[str, Any]:
        """Return observable health & circuit-breaker metrics for `(key_id, model)`."""
        allowed, open_rem, state = self._check_circuit(key_id, model)
        with self._lock:
            cb = self._circuits.get((key_id, model), _KeyModelCircuitState())
            return {
                "key_id": key_id,
                "model": model,
                "auth_healthy": self._is_key_auth_healthy(key_id),
                "circuit_allowed": allowed,
                "circuit_state": state,
                "circuit_open_remaining": open_rem,
                "consecutive_failures": cb.consecutive_failures,
                "health_score": self._get_key_health_score(key_id, model),
                "total_successes": cb.total_successes,
                "total_failures": cb.total_failures,
            }

    @staticmethod
    def _compute_quota_remaining(
        snapshot: Mapping[str, Any], limits: ModelLimits
    ) -> dict[str, Any]:
        ratios: list[float] = []
        info: dict[str, Any] = {}

        if limits.rpd is not None:
            rem = max(0, limits.rpd - int(snapshot.get("day_requests", 0)))
            info["rpd"] = rem
            ratios.append(rem / limits.rpd)
        if limits.rpm is not None:
            rem = max(0, limits.rpm - int(snapshot.get("minute_requests", 0)))
            info["rpm"] = rem
            ratios.append(rem / limits.rpm)
        if limits.tpd is not None:
            rem = max(0, limits.tpd - int(snapshot.get("day_tokens", 0)))
            info["tpd"] = rem
            ratios.append(rem / limits.tpd)
        if limits.tpm is not None:
            rem = max(0, limits.tpm - int(snapshot.get("minute_tokens", 0)))
            info["tpm"] = rem
            ratios.append(rem / limits.tpm)

        if not ratios:
            info["unlimited"] = True
            info["ratio"] = 1.0
        else:
            info["ratio"] = round(max(0.0, min(ratios)), 4)
        return info

    def _order_keys_weighted_round_robin(
        self,
        *,
        provider: str,
        org_id: str,
        model: str,
        eligible_keys: Sequence[tuple[CredentialConfig, str]],
        quota_ratio: float,
    ) -> list[tuple[CredentialConfig, str]]:
        """Smooth Weighted Round-Robin across healthy keys in the SAME organization.

        Weights combine `cred.weight`, dynamic key health score for `model`, and the
        shared org+model remaining quota ratio so traffic alternates smoothly across
        healthy keys and favors higher-health keys when remaining quota is tight.
        """
        if len(eligible_keys) <= 1:
            return list(eligible_keys)

        q_ratio = max(0.0, min(1.0, float(quota_ratio)))
        # Shape relative preference toward healthier keys when remaining quota is tight,
        # then normalize weights to sum to 1.0 so SWRR never suffers scale drift as quota depletes.
        health_exponent = 1.0 + (1.0 - q_ratio)
        raw_weights: dict[str, float] = {}
        for cred, _ in eligible_keys:
            health = self._get_key_health_score(cred.key_id, model)
            raw_w = max(1e-6, float(cred.weight) * (health ** health_exponent))
            raw_weights[cred.key_id] = raw_w

        raw_sum = sum(raw_weights.values())
        effective_weights = {
            kid: (w / raw_sum) for kid, w in raw_weights.items()
        }

        pool_key = (provider, org_id)
        with self._lock:
            curr_map = self._swrr_current_weights.setdefault(pool_key, {})
            total_weight = sum(effective_weights.values())

            best_key_id: str | None = None
            best_score = -math.inf
            for cred, _ in eligible_keys:
                updated = curr_map.get(cred.key_id, 0.0) + effective_weights[cred.key_id]
                curr_map[cred.key_id] = updated
                if updated > best_score:
                    best_score = updated
                    best_key_id = cred.key_id

            assert best_key_id is not None
            curr_map[best_key_id] -= total_weight

            winner_pair: list[tuple[CredentialConfig, str]] = []
            rest_pairs: list[tuple[float, int, CredentialConfig, str]] = []
            for idx, (cred, sec_val) in enumerate(eligible_keys):
                if cred.key_id == best_key_id and not winner_pair:
                    winner_pair.append((cred, sec_val))
                else:
                    rest_pairs.append(
                        (curr_map.get(cred.key_id, 0.0), -idx, cred, sec_val)
                    )
            rest_pairs.sort(reverse=True)
            return winner_pair + [(c, s) for _, _, c, s in rest_pairs]

    # ------------------------------------------------------------------
    # Structured Secret-Free Logging & Checkpoint Emission
    # ------------------------------------------------------------------

    def _emit_structured_log(
        self,
        *,
        level: int,
        event: str,
        key_alias: str | None,
        provider: str,
        org_id: str,
        model: str,
        task: str,
        status: str,
        status_code: int | None = None,
        latency_ms: float = 0.0,
        quota_remaining: Mapping[str, Any] | None = None,
        fallback_used: bool = False,
        job_id: str | None = None,
        step: str | None = None,
        detail: str = "",
    ) -> None:
        payload: dict[str, Any] = {
            "event": event,
            "key_alias": key_alias or "none",
            "provider": provider,
            "org_id": org_id,
            "model": model,
            "task": task,
            "status": status,
            "status_code": status_code,
            "latency_ms": round(max(0.0, float(latency_ms)), 3),
            "quota_remaining": dict(quota_remaining or {}),
            "fallback_used": bool(fallback_used),
        }
        if job_id is not None:
            payload["job_id"] = job_id
        if step is not None:
            payload["step"] = step
        if detail:
            payload["detail"] = self.secret_provider.redact(str(detail))[:240]

        safe_json = self.secret_provider.redact(
            json.dumps(payload, ensure_ascii=False, sort_keys=True)
        )
        logger.log(level, safe_json)

    def _save_checkpoint(
        self,
        *,
        store: CheckpointStore | None,
        callback: Callable[[CheckpointRecord], None] | None,
        record: CheckpointRecord,
    ) -> None:
        if store is not None:
            store.save(record)
        if callback is not None:
            callback(record)

    # ------------------------------------------------------------------
    # Candidate Ordering
    # ------------------------------------------------------------------

    def _enabled_credentials_by_org(
        self,
        provider: Literal["groq", "gemini"],
    ) -> dict[str, list[CredentialConfig]]:
        grouped: dict[str, list[CredentialConfig]] = {}
        for cred in self.config.credentials:
            if cred.provider == provider and cred.is_enabled():
                org = cred.org_id or f"{provider}_default"
                grouped.setdefault(org, []).append(cred)
        return grouped

    def _ordered_groq_models(self, canonical_task: str) -> list[ModelConfig]:
        if canonical_task in ("asr", "asr_qc"):
            audio_cfg = self.get_audio_model_config(canonical_task)
            raise UnsupportedModalityError(
                f"Task {canonical_task!r} maps to Groq audio ASR model {audio_cfg.name!r} "
                f"(ASH={audio_cfg.limits.ash}, ASD={audio_cfg.limits.asd}); "
                "binary audio upload is outside LLMRouter.complete() chat scope."
            )
        if canonical_task == "tts":
            raise UnsupportedModalityError(
                "Groq Orpheus TTS (English/Arabic) is outside chat router scope and "
                "explicitly disabled for Portuguese ('pt'/'pt-BR')."
            )
        if canonical_task not in self.config.task_routes:
            raise ValueError(
                f"Unknown task tier {canonical_task!r}. Available: "
                f"{sorted(set(self.config.task_routes) | set(self.config.task_role_aliases))}."
            )
        by_name = {
            m.name: m
            for m in self.config.groq_models
            if m.enabled and m.provider == "groq"
        }
        ordered: list[ModelConfig] = []
        seen: set[str] = set()
        for model_name in self.config.task_routes[canonical_task]:
            if model_name in by_name and model_name not in seen:
                ordered.append(by_name[model_name])
                seen.add(model_name)
        # For pure text tiers ('strong'/'light'), append remaining enabled Groq models;
        # for 'vision', restrict Groq candidates to vision-capable models in the route.
        if canonical_task != "vision":
            for m in self.config.groq_models:
                if m.enabled and m.provider == "groq" and m.name not in seen:
                    ordered.append(m)
                    seen.add(m.name)
        return ordered

    def _ordered_gemini_models(self) -> list[ModelConfig]:
        enabled = [
            m
            for m in self.config.gemini_models
            if m.enabled and m.provider == "gemini"
        ]
        enabled.sort(
            key=lambda m: 0 if m.name == self.config.gemma_default_model else 1
        )
        return enabled

    def _ordered_local_models(self, canonical_task: str) -> list[ModelConfig]:
        enabled = [
            m
            for m in self.config.local_models
            if m.enabled and m.provider == "local"
        ]
        if not enabled:
            return [
                ModelConfig(
                    name=self.config.local_default_model,
                    provider="local",
                    limits=ModelLimits(),
                )
            ]
        if canonical_task == "vision":
            enabled.sort(key=lambda m: 0 if m.modality == "vision" else 1)
        else:
            enabled.sort(
                key=lambda m: 0 if m.name == self.config.local_default_model else 1
            )
        return enabled

    @staticmethod
    def _normalize_messages(
        *,
        messages: Sequence[Mapping[str, Any]] | None,
        prompt: str | None,
        system: str | None,
    ) -> list[dict[str, Any]]:
        if messages is not None and prompt is not None:
            raise ValueError("Specify either 'messages' or 'prompt', not both.")
        normalized: list[dict[str, Any]] = []
        if system:
            normalized.append({"role": "system", "content": system})
        if messages is not None:
            for msg in messages:
                if "role" not in msg or "content" not in msg:
                    raise ValueError("Each message must contain 'role' and 'content'.")
                normalized.append(
                    {"role": str(msg["role"]), "content": msg["content"]}
                )
        elif prompt is not None:
            normalized.append({"role": "user", "content": prompt})
        else:
            raise ValueError("Either 'messages' or 'prompt' must be provided.")
        if not normalized:
            raise ValueError("Messages list cannot be empty.")
        return normalized

    # ------------------------------------------------------------------
    # Main Routing Cascade: Groq -> Gemma 4 API -> Resident Local
    # ------------------------------------------------------------------

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        system: str | None = None,
        task: TaskTier | str = "strong",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
        allow_fallback: bool = True,
        job_id: str | None = None,
        step: str | None = None,
        idempotency_key: str | None = None,
        checkpoint_state: Mapping[str, Any] | None = None,
        checkpoint_store: CheckpointStore | None = None,
        on_checkpoint: Callable[[CheckpointRecord], None] | None = None,
    ) -> LLMResponse:
        """Route completion across Groq -> Gemma 4 API -> Resident Local with atomic checkpoints."""
        validate_compliance(self.config)
        canonical_task = self.resolve_task(task)
        groq_candidates_models = self._ordered_groq_models(canonical_task)

        norm_messages = self._normalize_messages(
            messages=messages, prompt=prompt, system=system
        )
        image_count = validate_vision_policy(norm_messages, self.config.vision_policy)
        if image_count > 0 and canonical_task != "vision":
            # Auto-promote multimodal calls with a contact sheet to vision tier if vision models exist.
            if "vision" in self.config.task_routes:
                canonical_task = "vision"
                groq_candidates_models = self._ordered_groq_models("vision")

        est_tokens = estimate_tokens(
            norm_messages,
            max_output_tokens=max_tokens,
            tokens_per_image=self.config.vision_policy.tokens_per_image,
        )

        eff_store = (
            checkpoint_store
            if checkpoint_store is not None
            else self.checkpoint_store
        )
        eff_cb = on_checkpoint if on_checkpoint is not None else self.on_checkpoint
        has_checkpoint_ctx = bool(job_id and step)
        clean_job = job_id.strip() if job_id else None
        clean_step = step.strip() if step else None

        eff_idem_key: str | None = (idempotency_key or "").strip() or None
        merged_state_payload: dict[str, Any] = (
            copy.deepcopy(dict(checkpoint_state))
            if isinstance(checkpoint_state, Mapping)
            else {}
        )
        prior_attempt_base = 0

        if has_checkpoint_ctx and clean_job and clean_step:
            if eff_idem_key is None:
                eff_idem_key = derive_idempotency_key(
                    job_id=clean_job,
                    step=clean_step,
                    task=canonical_task,
                    messages=norm_messages,
                    json_mode=json_mode,
                )
            if eff_store is not None:
                existing_ckpt = eff_store.load(clean_job, clean_step)
                if existing_ckpt is not None:
                    if (
                        existing_ckpt.status == "completed"
                        and existing_ckpt.response is not None
                        and (
                            idempotency_key is None
                            or existing_ckpt.idempotency_key == eff_idem_key
                        )
                    ):
                        resumed_resp = LLMResponse.from_checkpoint_payload(
                            existing_ckpt.response,
                            idempotency_key=existing_ckpt.idempotency_key,
                        )
                        self._emit_structured_log(
                            level=logging.INFO,
                            event="llm_route_checkpoint_resumed",
                            key_alias=resumed_resp.key_id,
                            provider=resumed_resp.provider,
                            org_id=resumed_resp.org_id,
                            model=resumed_resp.model,
                            task=canonical_task,
                            status="checkpoint_resumed",
                            status_code=200,
                            latency_ms=0.0,
                            quota_remaining={"checkpoint_cached": True},
                            fallback_used=resumed_resp.fallback_used,
                            job_id=clean_job,
                            step=clean_step,
                        )
                        return resumed_resp
                    # Preserve prior partial state payload across retries/crashes!
                    merged_state_payload = {
                        **existing_ckpt.state_payload,
                        **merged_state_payload,
                    }
                    prior_attempt_base = existing_ckpt.attempt_count

        attempts: list[AttemptRecord] = []

        # Build remote API candidate sequence: (ModelConfig, org_id, list[CredentialConfig], is_fallback)
        remote_candidates: list[
            tuple[ModelConfig, str, list[CredentialConfig], bool]
        ] = []

        groq_orgs = self._enabled_credentials_by_org("groq")
        for groq_model in groq_candidates_models:
            for org_id, creds in groq_orgs.items():
                remote_candidates.append((groq_model, org_id, creds, False))

        has_primary_candidates = bool(remote_candidates)
        if allow_fallback:
            gemini_orgs = self._enabled_credentials_by_org("gemini")
            for gemini_model in self._ordered_gemini_models():
                for org_id, creds in gemini_orgs.items():
                    remote_candidates.append(
                        (gemini_model, org_id, creds, has_primary_candidates)
                    )

        local_candidates: list[ModelConfig] = []
        if allow_fallback and self.local_adapter is not None:
            local_candidates = self._ordered_local_models(canonical_task)

        if not remote_candidates and not local_candidates:
            raise QuotaExhaustedError(
                "No enabled models and credentials available for routing.",
                attempts=attempts,
            )

        # ------------------------------------------------------------------
        # Stage 1 & 2: Remote APIs (Groq Primary -> Gemma 4 Gemini Fallback)
        # ------------------------------------------------------------------
        for model_cfg, org_id, org_creds, is_fallback in remote_candidates:
            snap_before = self.ledger.get_bucket_snapshot(
                provider=model_cfg.provider,
                org_id=org_id,
                model=model_cfg.name,
            )
            quota_before = self._compute_quota_remaining(snap_before, model_cfg.limits)

            eligible_keys: list[tuple[CredentialConfig, str]] = []
            for cred in org_creds:
                if not self._is_key_auth_healthy(cred.key_id):
                    att = AttemptRecord(
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        key_id=cred.key_id,
                        outcome="key_cooldown",
                        detail="Credential temporarily disabled after auth error.",
                    )
                    attempts.append(att)
                    self._emit_structured_log(
                        level=logging.INFO,
                        event="llm_key_skipped",
                        key_alias=cred.key_id,
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        task=canonical_task,
                        status="key_auth_cooldown",
                        quota_remaining=quota_before,
                        fallback_used=is_fallback,
                        job_id=clean_job,
                        step=clean_step,
                    )
                    continue

                k_cd_info = snap_before.get("key_cooldowns", {}).get(cred.key_id)
                if isinstance(k_cd_info, Mapping) and float(
                    k_cd_info.get("cooldown_remaining", 0.0)
                ) > 0.0:
                    rem_s = float(k_cd_info["cooldown_remaining"])
                    cd_reason = str(k_cd_info.get("reason", "http_429"))
                    att = AttemptRecord(
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        key_id=cred.key_id,
                        outcome="key_model_cooldown",
                        detail=f"cooldown_active({cd_reason}:{rem_s:.1f}s)",
                    )
                    attempts.append(att)
                    self._emit_structured_log(
                        level=logging.INFO,
                        event="llm_key_skipped",
                        key_alias=cred.key_id,
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        task=canonical_task,
                        status="key_model_cooldown",
                        quota_remaining=quota_before,
                        fallback_used=is_fallback,
                        job_id=clean_job,
                        step=clean_step,
                        detail=att.detail,
                    )
                    continue

                cb_allowed, cb_rem, _ = self._check_circuit(
                    cred.key_id, model_cfg.name
                )
                if not cb_allowed:
                    att = AttemptRecord(
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        key_id=cred.key_id,
                        outcome="circuit_open",
                        detail=f"circuit_open({cb_rem:.1f}s)",
                    )
                    attempts.append(att)
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_key_skipped",
                        key_alias=cred.key_id,
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        task=canonical_task,
                        status="circuit_open",
                        quota_remaining=quota_before,
                        fallback_used=is_fallback,
                        job_id=clean_job,
                        step=clean_step,
                        detail=att.detail,
                    )
                    continue

                secret_val = self.secret_provider.get_secret(
                    cred.secret_name, required=False
                )
                if not secret_val:
                    att = AttemptRecord(
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        key_id=cred.key_id,
                        outcome="secret_missing",
                        detail=f"Secret {cred.secret_name!r} unavailable.",
                    )
                    attempts.append(att)
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_key_skipped",
                        key_alias=cred.key_id,
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        task=canonical_task,
                        status="secret_missing",
                        quota_remaining=quota_before,
                        fallback_used=is_fallback,
                        job_id=clean_job,
                        step=clean_step,
                    )
                    continue

                eligible_keys.append((cred, secret_val))

            if not eligible_keys:
                continue

            outcome = self.ledger.try_reserve(
                provider=model_cfg.provider,
                org_id=org_id,
                model=model_cfg.name,
                limits=model_cfg.limits,
                estimated_tokens=est_tokens,
            )
            if not outcome.allowed or outcome.reservation is None:
                att = AttemptRecord(
                    provider=model_cfg.provider,
                    org_id=org_id,
                    model=model_cfg.name,
                    key_id=None,
                    outcome="quota_or_cooldown_skip",
                    detail=outcome.reason,
                )
                attempts.append(att)
                self._emit_structured_log(
                    level=logging.INFO,
                    event="llm_bucket_skipped",
                    key_alias=None,
                    provider=model_cfg.provider,
                    org_id=org_id,
                    model=model_cfg.name,
                    task=canonical_task,
                    status="quota_or_cooldown_skip",
                    quota_remaining=quota_before,
                    fallback_used=is_fallback,
                    job_id=clean_job,
                    step=clean_step,
                    detail=outcome.reason,
                )
                continue

            ordered_keys = self._order_keys_weighted_round_robin(
                provider=model_cfg.provider,
                org_id=org_id,
                model=model_cfg.name,
                eligible_keys=eligible_keys,
                quota_ratio=float(quota_before.get("ratio", 1.0)),
            )

            reservation = outcome.reservation
            reservation_settled = False
            try:
                for cred, api_key in ordered_keys:
                    if has_checkpoint_ctx and clean_job and clean_step and eff_idem_key:
                        self._save_checkpoint(
                            store=eff_store,
                            callback=eff_cb,
                            record=CheckpointRecord(
                                job_id=clean_job,
                                step=clean_step,
                                idempotency_key=eff_idem_key,
                                status="in_progress",
                                task=canonical_task,
                                active_provider=model_cfg.provider,
                                active_model=model_cfg.name,
                                key_alias=cred.key_id,
                                fallback_used=is_fallback,
                                quota_committed=False,
                                attempt_count=prior_attempt_base + len(attempts) + 1,
                                attempts=tuple(a.to_dict() for a in attempts),
                                response=None,
                                state_payload=merged_state_payload,
                                updated_at=float(self._clock()),
                            ),
                        )

                    t0 = float(self._clock())
                    t0_perf = time.perf_counter()
                    try:
                        http_req = self._build_provider_request(
                            model_cfg=model_cfg,
                            api_key=api_key,
                            messages=norm_messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            json_mode=json_mode,
                        )
                        http_resp = self.transport(http_req)
                    except Exception as exc:
                        elapsed_ms = self._elapsed_ms(t0, t0_perf)
                        self._record_key_model_failure(
                            cred.key_id, model_cfg.name, elapsed_ms
                        )
                        safe_detail = self.secret_provider.redact(str(exc))
                        attempts.append(
                            AttemptRecord(
                                provider=model_cfg.provider,
                                org_id=org_id,
                                model=model_cfg.name,
                                key_id=cred.key_id,
                                outcome="transport_error",
                                detail=safe_detail,
                                latency_ms=elapsed_ms,
                            )
                        )
                        self._emit_structured_log(
                            level=logging.WARNING,
                            event="llm_attempt_failed",
                            key_alias=cred.key_id,
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                            task=canonical_task,
                            status="transport_error",
                            latency_ms=elapsed_ms,
                            quota_remaining=quota_before,
                            fallback_used=is_fallback,
                            job_id=clean_job,
                            step=clean_step,
                            detail=safe_detail,
                        )
                        break

                    elapsed_ms = self._elapsed_ms(t0, t0_perf)
                    status = int(http_resp.status_code)
                    raw_text = http_resp.text()

                    if 200 <= status < 300:
                        try:
                            parsed = (
                                parse_groq_response(raw_text)
                                if model_cfg.provider == "groq"
                                else parse_gemini_response(raw_text)
                            )
                            final_text = (
                                extract_and_validate_json(parsed.text)
                                if json_mode
                                else parsed.text
                            )
                        except ResponseParseError as exc:
                            self._record_key_model_failure(
                                cred.key_id, model_cfg.name, elapsed_ms
                            )
                            safe_detail = self.secret_provider.redact(str(exc))
                            attempts.append(
                                AttemptRecord(
                                    provider=model_cfg.provider,
                                    org_id=org_id,
                                    model=model_cfg.name,
                                    key_id=cred.key_id,
                                    outcome="parse_error",
                                    detail=safe_detail,
                                    status_code=status,
                                    latency_ms=elapsed_ms,
                                )
                            )
                            self._emit_structured_log(
                                level=logging.WARNING,
                                event="llm_attempt_failed",
                                key_alias=cred.key_id,
                                provider=model_cfg.provider,
                                org_id=org_id,
                                model=model_cfg.name,
                                task=canonical_task,
                                status="parse_error",
                                status_code=status,
                                latency_ms=elapsed_ms,
                                quota_remaining=quota_before,
                                fallback_used=is_fallback,
                                job_id=clean_job,
                                step=clean_step,
                                detail=safe_detail,
                            )
                            break

                        committed_tokens = (
                            parsed.total_tokens if parsed.total_tokens > 0 else est_tokens
                        )
                        self.ledger.commit(
                            reservation,
                            actual_tokens=committed_tokens,
                            idempotency_key=eff_idem_key,
                        )
                        reservation_settled = True
                        self._record_key_model_success(
                            cred.key_id, model_cfg.name, elapsed_ms
                        )
                        attempts.append(
                            AttemptRecord(
                                provider=model_cfg.provider,
                                org_id=org_id,
                                model=model_cfg.name,
                                key_id=cred.key_id,
                                outcome="success",
                                status_code=status,
                                latency_ms=elapsed_ms,
                            )
                        )
                        snap_after = self.ledger.get_bucket_snapshot(
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                        )
                        quota_after = self._compute_quota_remaining(
                            snap_after, model_cfg.limits
                        )
                        response_obj = LLMResponse(
                            text=final_text,
                            provider=model_cfg.provider,
                            model=model_cfg.name,
                            org_id=org_id,
                            key_id=cred.key_id,
                            prompt_tokens=parsed.prompt_tokens,
                            completion_tokens=parsed.completion_tokens,
                            total_tokens=committed_tokens,
                            finish_reason=parsed.finish_reason,
                            fallback_used=is_fallback,
                            resumed_from_checkpoint=False,
                            idempotency_key=eff_idem_key,
                            attempts=tuple(attempts),
                            raw_response=parsed.raw,
                        )
                        if has_checkpoint_ctx and clean_job and clean_step and eff_idem_key:
                            self._save_checkpoint(
                                store=eff_store,
                                callback=eff_cb,
                                record=CheckpointRecord(
                                    job_id=clean_job,
                                    step=clean_step,
                                    idempotency_key=eff_idem_key,
                                    status="completed",
                                    task=canonical_task,
                                    active_provider=model_cfg.provider,
                                    active_model=model_cfg.name,
                                    key_alias=cred.key_id,
                                    fallback_used=is_fallback,
                                    quota_committed=True,
                                    attempt_count=prior_attempt_base + len(attempts),
                                    attempts=tuple(a.to_dict() for a in attempts),
                                    response=response_obj.to_checkpoint_payload(),
                                    state_payload=merged_state_payload,
                                    updated_at=float(self._clock()),
                                ),
                            )
                        self._emit_structured_log(
                            level=logging.INFO,
                            event="llm_attempt_succeeded",
                            key_alias=cred.key_id,
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                            task=canonical_task,
                            status="success",
                            status_code=status,
                            latency_ms=elapsed_ms,
                            quota_remaining=quota_after,
                            fallback_used=is_fallback,
                            job_id=clean_job,
                            step=clean_step,
                        )
                        return response_obj

                    # Key revoked / unauthorized -> quarantine key globally and try next healthy key in SAME org.
                    if status in (401, 403):
                        self._disable_key_temporarily(
                            cred.key_id, self.config.key_auth_cooldown_seconds
                        )
                        self._record_key_model_failure(
                            cred.key_id, model_cfg.name, elapsed_ms
                        )
                        safe_body = self.secret_provider.redact(raw_text[:240])
                        attempts.append(
                            AttemptRecord(
                                provider=model_cfg.provider,
                                org_id=org_id,
                                model=model_cfg.name,
                                key_id=cred.key_id,
                                outcome="auth_failover",
                                detail=safe_body,
                                status_code=status,
                                latency_ms=elapsed_ms,
                            )
                        )
                        self._emit_structured_log(
                            level=logging.WARNING,
                            event="llm_attempt_auth_failover",
                            key_alias=cred.key_id,
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                            task=canonical_task,
                            status="auth_failover",
                            status_code=status,
                            latency_ms=elapsed_ms,
                            quota_remaining=quota_before,
                            fallback_used=is_fallback,
                            job_id=clean_job,
                            step=clean_step,
                            detail=safe_body,
                        )
                        continue

                    # Rate limit 429 -> apply per-(key, model) cooldown + circuit failure, then fall back to next model/provider.
                    if status == 429:
                        delay = parse_retry_delay_headers(
                            http_resp.headers,
                            now=float(self._clock()),
                            default_seconds=self.config.default_cooldown_seconds,
                        )
                        self.ledger.set_key_cooldown(
                            provider=model_cfg.provider,
                            org_id=org_id,
                            key_id=cred.key_id,
                            model=model_cfg.name,
                            duration_seconds=delay,
                            reason="http_429",
                        )
                        self._record_key_model_failure(
                            cred.key_id, model_cfg.name, elapsed_ms
                        )
                        safe_body = self.secret_provider.redact(raw_text[:240])
                        attempts.append(
                            AttemptRecord(
                                provider=model_cfg.provider,
                                org_id=org_id,
                                model=model_cfg.name,
                                key_id=cred.key_id,
                                outcome="rate_limited_429",
                                detail=f"cooldown={delay:.1f}s body={safe_body}",
                                status_code=status,
                                latency_ms=elapsed_ms,
                            )
                        )
                        self._emit_structured_log(
                            level=logging.WARNING,
                            event="llm_attempt_rate_limited",
                            key_alias=cred.key_id,
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                            task=canonical_task,
                            status="rate_limited_429",
                            status_code=status,
                            latency_ms=elapsed_ms,
                            quota_remaining=quota_before,
                            fallback_used=is_fallback,
                            job_id=clean_job,
                            step=clean_step,
                            detail=f"cooldown={delay:.1f}s",
                        )
                        break

                    # Other upstream HTTP errors (5xx / 4xx) -> record failure, release reservation, and fall back.
                    self._record_key_model_failure(
                        cred.key_id, model_cfg.name, elapsed_ms
                    )
                    safe_body = self.secret_provider.redact(raw_text[:240])
                    attempts.append(
                        AttemptRecord(
                            provider=model_cfg.provider,
                            org_id=org_id,
                            model=model_cfg.name,
                            key_id=cred.key_id,
                            outcome="http_error",
                            detail=safe_body,
                            status_code=status,
                            latency_ms=elapsed_ms,
                        )
                    )
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_attempt_failed",
                        key_alias=cred.key_id,
                        provider=model_cfg.provider,
                        org_id=org_id,
                        model=model_cfg.name,
                        task=canonical_task,
                        status="http_error",
                        status_code=status,
                        latency_ms=elapsed_ms,
                        quota_remaining=quota_before,
                        fallback_used=is_fallback,
                        job_id=clean_job,
                        step=clean_step,
                        detail=safe_body,
                    )
                    break
            finally:
                if not reservation_settled:
                    self.ledger.release(reservation)

        # ------------------------------------------------------------------
        # Stage 3: Resident Local Model Fallback (never unloaded between calls)
        # ------------------------------------------------------------------
        if local_candidates and self.local_adapter is not None:
            local_org = "local_resident"
            local_key_alias = "local_resident"
            has_prior_remote = bool(remote_candidates)

            for local_cfg in local_candidates:
                if has_checkpoint_ctx and clean_job and clean_step and eff_idem_key:
                    self._save_checkpoint(
                        store=eff_store,
                        callback=eff_cb,
                        record=CheckpointRecord(
                            job_id=clean_job,
                            step=clean_step,
                            idempotency_key=eff_idem_key,
                            status="in_progress",
                            task=canonical_task,
                            active_provider="local",
                            active_model=local_cfg.name,
                            key_alias=local_key_alias,
                            fallback_used=has_prior_remote,
                            quota_committed=False,
                            attempt_count=prior_attempt_base + len(attempts) + 1,
                            attempts=tuple(a.to_dict() for a in attempts),
                            response=None,
                            state_payload=merged_state_payload,
                            updated_at=float(self._clock()),
                        ),
                    )

                t0 = float(self._clock())
                t0_perf = time.perf_counter()
                try:
                    if not getattr(self.local_adapter, "is_loaded", True):
                        self.local_adapter.preload()
                    healthy = bool(self.local_adapter.healthcheck())
                except Exception as exc:
                    if getattr(self.local_adapter, "on_demand", False) and hasattr(self.local_adapter, "unload"):
                        self.local_adapter.unload()
                    elapsed_ms = self._elapsed_ms(t0, t0_perf)
                    safe_detail = self.secret_provider.redact(str(exc))
                    attempts.append(
                        AttemptRecord(
                            provider="local",
                            org_id=local_org,
                            model=local_cfg.name,
                            key_id=local_key_alias,
                            outcome="local_healthcheck_error",
                            detail=safe_detail,
                            latency_ms=elapsed_ms,
                        )
                    )
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_local_unhealthy",
                        key_alias=local_key_alias,
                        provider="local",
                        org_id=local_org,
                        model=local_cfg.name,
                        task=canonical_task,
                        status="local_healthcheck_error",
                        latency_ms=elapsed_ms,
                        quota_remaining={"unlimited": True, "ratio": 1.0},
                        fallback_used=has_prior_remote,
                        job_id=clean_job,
                        step=clean_step,
                        detail=safe_detail,
                    )
                    continue

                if not healthy:
                    if getattr(self.local_adapter, "on_demand", False) and hasattr(self.local_adapter, "unload"):
                        self.local_adapter.unload()
                    elapsed_ms = self._elapsed_ms(t0, t0_perf)
                    attempts.append(
                        AttemptRecord(
                            provider="local",
                            org_id=local_org,
                            model=local_cfg.name,
                            key_id=local_key_alias,
                            outcome="local_unhealthy",
                            detail="LocalModelAdapter healthcheck returned False.",
                            latency_ms=elapsed_ms,
                        )
                    )
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_local_unhealthy",
                        key_alias=local_key_alias,
                        provider="local",
                        org_id=local_org,
                        model=local_cfg.name,
                        task=canonical_task,
                        status="local_unhealthy",
                        latency_ms=elapsed_ms,
                        quota_remaining={"unlimited": True, "ratio": 1.0},
                        fallback_used=has_prior_remote,
                        job_id=clean_job,
                        step=clean_step,
                    )
                    continue

                try:
                    raw_local = self.local_adapter.generate(
                        model=local_cfg.name,
                        messages=norm_messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                    )
                    parsed_local = _normalize_local_completion(
                        raw_local, estimated_tokens=est_tokens
                    )
                    final_local_text = (
                        extract_and_validate_json(parsed_local.text)
                        if json_mode
                        else parsed_local.text
                    )
                except Exception as exc:
                    if getattr(self.local_adapter, "on_demand", False) and hasattr(self.local_adapter, "unload"):
                        self.local_adapter.unload()
                    elapsed_ms = self._elapsed_ms(t0, t0_perf)
                    safe_detail = self.secret_provider.redact(str(exc))
                    attempts.append(
                        AttemptRecord(
                            provider="local",
                            org_id=local_org,
                            model=local_cfg.name,
                            key_id=local_key_alias,
                            outcome="local_error",
                            detail=safe_detail,
                            latency_ms=elapsed_ms,
                        )
                    )
                    self._emit_structured_log(
                        level=logging.WARNING,
                        event="llm_local_failed",
                        key_alias=local_key_alias,
                        provider="local",
                        org_id=local_org,
                        model=local_cfg.name,
                        task=canonical_task,
                        status="local_error",
                        latency_ms=elapsed_ms,
                        quota_remaining={"unlimited": True, "ratio": 1.0},
                        fallback_used=has_prior_remote,
                        job_id=clean_job,
                        step=clean_step,
                        detail=safe_detail,
                    )
                    continue

                elapsed_ms = self._elapsed_ms(t0, t0_perf)
                attempts.append(
                    AttemptRecord(
                        provider="local",
                        org_id=local_org,
                        model=local_cfg.name,
                        key_id=local_key_alias,
                        outcome="success",
                        status_code=200,
                        latency_ms=elapsed_ms,
                    )
                )
                local_response = LLMResponse(
                    text=final_local_text,
                    provider="local",
                    model=local_cfg.name,
                    org_id=local_org,
                    key_id=local_key_alias,
                    prompt_tokens=parsed_local.prompt_tokens,
                    completion_tokens=parsed_local.completion_tokens,
                    total_tokens=parsed_local.total_tokens,
                    finish_reason=parsed_local.finish_reason,
                    fallback_used=has_prior_remote,
                    resumed_from_checkpoint=False,
                    idempotency_key=eff_idem_key,
                    attempts=tuple(attempts),
                    raw_response=parsed_local.raw,
                )
                if has_checkpoint_ctx and clean_job and clean_step and eff_idem_key:
                    self._save_checkpoint(
                        store=eff_store,
                        callback=eff_cb,
                        record=CheckpointRecord(
                            job_id=clean_job,
                            step=clean_step,
                            idempotency_key=eff_idem_key,
                            status="completed",
                            task=canonical_task,
                            active_provider="local",
                            active_model=local_cfg.name,
                            key_alias=local_key_alias,
                            fallback_used=has_prior_remote,
                            quota_committed=False,
                            attempt_count=prior_attempt_base + len(attempts),
                            attempts=tuple(a.to_dict() for a in attempts),
                            response=local_response.to_checkpoint_payload(),
                            state_payload=merged_state_payload,
                            updated_at=float(self._clock()),
                        ),
                    )
                self._emit_structured_log(
                    level=logging.INFO,
                    event="llm_local_succeeded",
                    key_alias=local_key_alias,
                    provider="local",
                    org_id=local_org,
                    model=local_cfg.name,
                    task=canonical_task,
                    status="success",
                    status_code=200,
                    latency_ms=elapsed_ms,
                    quota_remaining={"unlimited": True, "ratio": 1.0},
                    fallback_used=has_prior_remote,
                    job_id=clean_job,
                    step=clean_step,
                )
                return local_response

        if has_checkpoint_ctx and clean_job and clean_step and eff_idem_key:
            self._save_checkpoint(
                store=eff_store,
                callback=eff_cb,
                record=CheckpointRecord(
                    job_id=clean_job,
                    step=clean_step,
                    idempotency_key=eff_idem_key,
                    status="failed",
                    task=canonical_task,
                    active_provider=None,
                    active_model=None,
                    key_alias=None,
                    fallback_used=True,
                    quota_committed=False,
                    attempt_count=prior_attempt_base + len(attempts),
                    attempts=tuple(a.to_dict() for a in attempts),
                    response=None,
                    state_payload=merged_state_payload,
                    updated_at=float(self._clock()),
                ),
            )

        summary = "; ".join(
            f"{a.provider}:{a.org_id}:{a.model}[{a.outcome}]"
            + (f"({a.detail})" if a.detail else "")
            for a in attempts
        )
        safe_summary = self.secret_provider.redact(summary)
        raise QuotaExhaustedError(
            f"All LLM candidates exhausted or unavailable. Attempts: {safe_summary}",
            attempts=attempts,
        )

    # Alias convenient for Crew / chat-oriented callers
    chat = complete

    def _elapsed_ms(self, clock_t0: float, perf_t0: float) -> float:
        clock_delta = (float(self._clock()) - clock_t0) * 1000.0
        if clock_delta > 0.0:
            return clock_delta
        return max(0.0, (time.perf_counter() - perf_t0) * 1000.0)

    def _build_provider_request(
        self,
        *,
        model_cfg: ModelConfig,
        api_key: str,
        messages: Sequence[Mapping[str, Any]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> HttpRequest:
        if model_cfg.provider == "groq":
            return build_groq_request(
                api_key=api_key,
                model=model_cfg.name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
                best_effort_json=(model_cfg.json_mode_policy == "best_effort"),
                endpoint_url=model_cfg.endpoint_url or self.config.groq_endpoint_url,
                timeout_seconds=self.config.http_timeout_seconds,
            )
        return build_gemini_request(
            api_key=api_key,
            model=model_cfg.name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            base_url=self.config.gemini_base_url,
            endpoint_url=model_cfg.endpoint_url,
            timeout_seconds=self.config.http_timeout_seconds,
        )
