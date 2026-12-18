"""Contratos tipados, validacao deterministica e maquina de estados da Fabrica Autonoma de Video.

Compativel com Pydantic v2 quando instalado no Kaggle e 100% funcional apenas com stdlib
Python 3.11+ em ambientes locais/offline de teste (expondo a mesma API: Field, ValidationError,
model_validate, model_validate_json, model_dump, model_dump_json).
"""

from __future__ import annotations

from dataclasses import MISSING
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import types
from typing import Any, Callable, ClassVar, Literal, TypeVar, Union, get_args, get_origin, get_type_hints


def utc_now_iso() -> str:
    """Retorna timestamp UTC em formato ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def build_take_idempotency_key(job_id: str, cena_id: str, take_idx: int) -> str:
    """Gera chave deterministica de idempotencia: job_id + hash(cena_id + take_idx)."""
    digest = hashlib.sha256(f"{cena_id}:{take_idx}".encode("utf-8")).hexdigest()[:16]
    return f"{job_id}:{digest}"


class ValidationError(ValueError):
    """Erro estruturado de validacao de contrato JSON."""

    def __init__(self, errors: list[dict[str, Any]], model_name: str = "ContractModel") -> None:
        self.errors_list = errors
        self.model_name = model_name
        formatted = "; ".join(f"{e['loc']}: {e['msg']}" for e in errors)
        super().__init__(f"Falha de validacao em {model_name}: {formatted}")

    def errors(self) -> list[dict[str, Any]]:
        return list(self.errors_list)


class FieldSpec:
    """Especificacao declarativa de campo com validacao de limites e defaults."""

    def __init__(
        self,
        default: Any = MISSING,
        *,
        default_factory: Callable[[], Any] | None = None,
        ge: float | int | None = None,
        le: float | int | None = None,
        gt: float | int | None = None,
        lt: float | int | None = None,
        min_length: int | None = None,
        max_length: int | None = None,
        description: str = "",
    ) -> None:
        self.default = default
        self.default_factory = default_factory
        self.ge = ge
        self.le = le
        self.gt = gt
        self.lt = lt
        self.min_length = min_length
        self.max_length = max_length
        self.description = description

    @property
    def is_required(self) -> bool:
        return self.default is MISSING and self.default_factory is None

    def make_default(self) -> Any:
        if self.default_factory is not None:
            return self.default_factory()
        return self.default


def Field(
    default: Any = MISSING,
    *,
    default_factory: Callable[[], Any] | None = None,
    ge: float | int | None = None,
    le: float | int | None = None,
    gt: float | int | None = None,
    lt: float | int | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    description: str = "",
) -> Any:
    """Helper compativel com semantica Pydantic Field."""
    return FieldSpec(
        default=default,
        default_factory=default_factory,
        ge=ge,
        le=le,
        gt=gt,
        lt=lt,
        min_length=min_length,
        max_length=max_length,
        description=description,
    )


TModel = TypeVar("TModel", bound="ContractModel")


def _coerce_and_validate_type(value: Any, expected_type: Any, loc: str, errors: list[dict[str, Any]]) -> Any:
    """Valida recursivamente tipos primitivos, Enums, Literals, listas, dicts e submodelos."""
    if expected_type is Any:
        return value

    origin = get_origin(expected_type)
    args = get_args(expected_type)

    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none_args = [a for a in args if a is not type(None)]
        for candidate in non_none_args:
            sub_errors: list[dict[str, Any]] = []
            coerced = _coerce_and_validate_type(value, candidate, loc, sub_errors)
            if not sub_errors:
                return coerced
        errors.append({"loc": loc, "msg": f"Valor {value!r} incompativel com {expected_type}"})
        return value

    if origin is Literal:
        if value not in args:
            errors.append({"loc": loc, "msg": f"Valor {value!r} fora das opcoes permitidas {args}"})
        return value

    if origin is list:
        if not isinstance(value, list):
            errors.append({"loc": loc, "msg": f"Esperava list, recebeu {type(value).__name__}"})
            return value
        elem_type = args[0] if args else Any
        return [_coerce_and_validate_type(item, elem_type, f"{loc}[{idx}]", errors) for idx, item in enumerate(value)]

    if origin is dict:
        if not isinstance(value, dict):
            errors.append({"loc": loc, "msg": f"Esperava dict, recebeu {type(value).__name__}"})
            return value
        key_type = args[0] if len(args) > 0 else Any
        val_type = args[1] if len(args) > 1 else Any
        out: dict[Any, Any] = {}
        for k, v in value.items():
            ck = _coerce_and_validate_type(k, key_type, f"{loc}.<key:{k}>", errors)
            cv = _coerce_and_validate_type(v, val_type, f"{loc}.{k}", errors)
            out[ck] = cv
        return out

    if isinstance(expected_type, type) and issubclass(expected_type, Enum):
        if isinstance(value, expected_type):
            return value
        try:
            return expected_type(value)
        except ValueError:
            valid_vals = [e.value for e in expected_type]
            errors.append({"loc": loc, "msg": f"Valor {value!r} invalido para {expected_type.__name__} ({valid_vals})"})
            return value

    if isinstance(expected_type, type) and issubclass(expected_type, ContractModel):
        if isinstance(value, expected_type):
            return value
        if not isinstance(value, dict):
            errors.append({"loc": loc, "msg": f"Esperava objeto JSON para {expected_type.__name__}"})
            return value
        try:
            return expected_type.model_validate(value)
        except ValidationError as exc:
            for sub in exc.errors():
                errors.append({"loc": f"{loc}.{sub['loc']}", "msg": sub["msg"]})
            return value

    if expected_type is bool:
        if not isinstance(value, bool):
            errors.append({"loc": loc, "msg": f"Esperava bool estrito, recebeu {type(value).__name__}"})
        return value

    if expected_type is int:
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append({"loc": loc, "msg": f"Esperava int estrito, recebeu {type(value).__name__}"})
        return value

    if expected_type is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append({"loc": loc, "msg": f"Esperava float/numero, recebeu {type(value).__name__}"})
            return value
        return float(value)

    if expected_type is str:
        if not isinstance(value, str):
            errors.append({"loc": loc, "msg": f"Esperava str, recebeu {type(value).__name__}"})
        return value

    if isinstance(expected_type, type) and not isinstance(value, expected_type):
        errors.append({"loc": loc, "msg": f"Esperava {expected_type.__name__}, recebeu {type(value).__name__}"})
    return value


def _serialize_value(value: Any) -> Any:
    if isinstance(value, ContractModel):
        return value.model_dump()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k.value if isinstance(k, Enum) else k): _serialize_value(v) for k, v in value.items()}
    return value


class ContractModel:
    """Classe base para contratos tipados com interface identica ao Pydantic v2."""

    _forbid_extra: ClassVar[bool] = True
    _field_specs_cache: ClassVar[dict[type, dict[str, tuple[Any, FieldSpec]]]] = {}

    @classmethod
    def _get_field_specs(cls) -> dict[str, tuple[Any, FieldSpec]]:
        if cls in cls._field_specs_cache:
            return cls._field_specs_cache[cls]
        hints = get_type_hints(cls)
        specs: dict[str, tuple[Any, FieldSpec]] = {}
        for name, tp in hints.items():
            if name.startswith("_") or get_origin(tp) is ClassVar:
                continue
            raw_default = getattr(cls, name, MISSING)
            if isinstance(raw_default, FieldSpec):
                spec = raw_default
            elif raw_default is not MISSING:
                spec = FieldSpec(default=raw_default)
            else:
                spec = FieldSpec()
            specs[name] = (tp, spec)
        cls._field_specs_cache[cls] = specs
        return specs

    def __init__(self, **data: Any) -> None:
        specs = self.__class__._get_field_specs()
        errors: list[dict[str, Any]] = []

        if self._forbid_extra:
            extras = set(data.keys()) - set(specs.keys())
            for extra_key in sorted(extras):
                errors.append({"loc": extra_key, "msg": "Campo desconhecido nao permitido no contrato"})

        validated_values: dict[str, Any] = {}
        for field_name, (expected_type, spec) in specs.items():
            if field_name in data:
                raw_val = data[field_name]
            elif not spec.is_required:
                raw_val = spec.make_default()
                if isinstance(raw_val, (list, dict)):
                    raw_val = raw_val.copy()
            else:
                errors.append({"loc": field_name, "msg": "Campo obrigatorio ausente"})
                continue

            coerced = _coerce_and_validate_type(raw_val, expected_type, field_name, errors)
            if coerced is not None:
                self._validate_constraints(field_name, coerced, spec, errors)
            validated_values[field_name] = coerced

        if errors:
            raise ValidationError(errors, model_name=self.__class__.__name__)

        for k, v in validated_values.items():
            setattr(self, k, v)

        post_errors: list[dict[str, Any]] = []
        self._post_validate(post_errors)
        if post_errors:
            raise ValidationError(post_errors, model_name=self.__class__.__name__)

    @staticmethod
    def _validate_constraints(name: str, value: Any, spec: FieldSpec, errors: list[dict[str, Any]]) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if spec.ge is not None and value < spec.ge:
                errors.append({"loc": name, "msg": f"Valor {value} menor que o minimo permitido ({spec.ge})"})
            if spec.le is not None and value > spec.le:
                errors.append({"loc": name, "msg": f"Valor {value} maior que o maximo permitido ({spec.le})"})
            if spec.gt is not None and value <= spec.gt:
                errors.append({"loc": name, "msg": f"Valor {value} deve ser estritamente maior que {spec.gt}"})
            if spec.lt is not None and value >= spec.lt:
                errors.append({"loc": name, "msg": f"Valor {value} deve ser estritamente menor que {spec.lt}"})
        if isinstance(value, (str, list, dict)):
            if spec.min_length is not None and len(value) < spec.min_length:
                errors.append({"loc": name, "msg": f"Tamanho {len(value)} menor que min_length={spec.min_length}"})
            if spec.max_length is not None and len(value) > spec.max_length:
                errors.append({"loc": name, "msg": f"Tamanho {len(value)} maior que max_length={spec.max_length}"})

    def _post_validate(self, errors: list[dict[str, Any]]) -> None:
        """Hook opcional para invariantes cruzadas de dominio."""

    @classmethod
    def model_validate(cls: type[TModel], obj: dict[str, Any] | TModel) -> TModel:
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise ValidationError([{"loc": "__root__", "msg": "Payload deve ser um objeto JSON (dict)"}], cls.__name__)
        return cls(**obj)

    @classmethod
    def model_validate_json(cls: type[TModel], raw_json: str | bytes) -> TModel:
        if isinstance(raw_json, bytes):
            raw_json = raw_json.decode("utf-8")
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValidationError([{"loc": "__json__", "msg": f"JSON malformado: {exc}"}], cls.__name__) from exc
        return cls.model_validate(parsed)

    def model_dump(self) -> dict[str, Any]:
        specs = self.__class__._get_field_specs()
        return {name: _serialize_value(getattr(self, name)) for name in specs}

    def model_dump_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False, indent=indent)

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in self.model_dump().items())
        return f"{self.__class__.__name__}({fields})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, self.__class__):
            return False
        return self.model_dump() == other.model_dump()


# ============================================================================
# ENUMS E MAQUINA DE ESTADOS EXPLICITA
# ============================================================================


class ModoExecucao(str, Enum):
    AUTONOMO = "AUTONOMO"
    ASSISTIDO = "ASSISTIDO"


class TipoCena(str, Enum):
    NARRACAO_OFF = "narracao_off"
    FALA_EM_CENA = "fala_em_cena"
    RESPIRO_ACAO = "respiro_acao"


class NivelCompletude(str, Enum):
    COMPLETO = "COMPLETO"
    PARCIAL = "PARCIAL"
    SO_BRIEFING = "SO_BRIEFING"


class JobStatus(str, Enum):
    RECEBIDO = "RECEBIDO"
    TRIAGEM_LACUNAS = "TRIAGEM_LACUNAS"
    ONDA1_VOZES = "ONDA1_VOZES"
    ONDA2_RELOGIO = "ONDA2_RELOGIO"
    ONDA3_KEYFRAMES = "ONDA3_KEYFRAMES"
    AGUARDANDO_APROVACAO_KEYFRAMES = "AGUARDANDO_APROVACAO_KEYFRAMES"
    ONDA4_VIDEO = "ONDA4_VIDEO"
    ONDA5_LIPSYNC = "ONDA5_LIPSYNC"
    ONDA6_MONTAGEM = "ONDA6_MONTAGEM"
    PAUSADO_LIMITE_12H = "PAUSADO_LIMITE_12H"
    CONCLUIDO = "CONCLUIDO"
    CONCLUIDO_COM_DLQ = "CONCLUIDO_COM_DLQ"
    ERRO_FATAL = "ERRO_FATAL"


class CenaStatus(str, Enum):
    PENDENTE = "PENDENTE"
    AUDIO_PRONTO = "AUDIO_PRONTO"
    TIMELINE_PRONTA = "TIMELINE_PRONTA"
    KEYFRAME_PRONTO = "KEYFRAME_PRONTO"
    EM_ANDAMENTO = "EM_ANDAMENTO"
    CONCLUIDA = "CONCLUIDA"
    REVISAO_HUMANA_DLQ = "REVISAO_HUMANA_DLQ"


class OrdemAcaoProdutor(str, Enum):
    AVANCAR = "AVANCAR"
    REFAZER = "REFAZER"
    GERAR_MAIS = "GERAR_MAIS"
    PAUSAR_APROVACAO = "PAUSAR_APROVACAO"
    DLQ = "DLQ"


class IllegalStateTransitionError(RuntimeError):
    """Erro disparado ao tentar uma transicao invalida na maquina de estados."""


class JobStateMachine:
    """Maquina de estados deterministica do ciclo de vida do Job."""

    ALLOWED_TRANSITIONS: ClassVar[dict[JobStatus, set[JobStatus]]] = {
        JobStatus.RECEBIDO: {
            JobStatus.TRIAGEM_LACUNAS,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.TRIAGEM_LACUNAS: {
            JobStatus.ONDA1_VOZES,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA1_VOZES: {
            JobStatus.ONDA2_RELOGIO,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA2_RELOGIO: {
            JobStatus.ONDA3_KEYFRAMES,
            JobStatus.ONDA4_VIDEO,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA3_KEYFRAMES: {
            JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES,
            JobStatus.ONDA4_VIDEO,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.AGUARDANDO_APROVACAO_KEYFRAMES: {
            JobStatus.ONDA3_KEYFRAMES,
            JobStatus.ONDA4_VIDEO,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA4_VIDEO: {
            JobStatus.ONDA5_LIPSYNC,
            JobStatus.ONDA6_MONTAGEM,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA5_LIPSYNC: {
            JobStatus.ONDA6_MONTAGEM,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.ONDA6_MONTAGEM: {
            JobStatus.CONCLUIDO,
            JobStatus.CONCLUIDO_COM_DLQ,
            JobStatus.PAUSADO_LIMITE_12H,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.PAUSADO_LIMITE_12H: {
            JobStatus.TRIAGEM_LACUNAS,
            JobStatus.ONDA1_VOZES,
            JobStatus.ONDA2_RELOGIO,
            JobStatus.ONDA3_KEYFRAMES,
            JobStatus.ONDA4_VIDEO,
            JobStatus.ONDA5_LIPSYNC,
            JobStatus.ONDA6_MONTAGEM,
            JobStatus.ERRO_FATAL,
        },
        JobStatus.CONCLUIDO: set(),
        JobStatus.CONCLUIDO_COM_DLQ: set(),
        JobStatus.ERRO_FATAL: set(),
    }

    @classmethod
    def can_transition(cls, current: JobStatus, target: JobStatus) -> bool:
        if current == target:
            return True
        return target in cls.ALLOWED_TRANSITIONS.get(current, set())

    @classmethod
    def validate_transition(cls, current: JobStatus, target: JobStatus) -> JobStatus:
        if not cls.can_transition(current, target):
            raise IllegalStateTransitionError(
                f"Transicao de estado proibida: {current.value} -> {target.value}"
            )
        return target


# ============================================================================
# CONTRATO DE ENTRADA: JOB MANIFEST
# ============================================================================


class ResolucaoSpec(ContractModel):
    largura: int = Field(default=768, ge=256, le=3840)
    altura: int = Field(default=448, ge=256, le=2160)
    fps: int = Field(default=24, ge=12, le=60)


class TrilhaSonoraSpec(ContractModel):
    arquivo_asset: str = Field(min_length=1)
    volume_db: float = Field(default=-16.0, ge=-60.0, le=0.0)
    ducking_fala_db: float = Field(default=-12.0, ge=-40.0, le=0.0)


class PersonagemSpec(ContractModel):
    voz_ref: str | None = None
    imagem_ref_rosto: str | None = None
    ficha_visual: str | None = None


class CenaSpec(ContractModel):
    cena_id: str = Field(min_length=1)
    tipo: TipoCena = TipoCena.NARRACAO_OFF
    falante: str | None = None
    texto_fala: str | None = None
    emocao_voz: str | None = None
    duracao_fixa_seg: float | None = Field(default=None, gt=0.0, le=60.0)
    imagem_base_cena: str | None = None
    usar_ref_personagem: str | None = None
    prompt_keyframe: str | None = None
    prompt_movimento: str = Field(default="Subtle cinematic camera movement", min_length=1)
    precisa_lipsync: bool = False
    continuar_cena_anterior: bool = False
    transicao_saida: Literal["cut", "crossfade", "fade_black"] = "cut"

    def _post_validate(self, errors: list[dict[str, Any]]) -> None:
        tem_fala = bool(self.texto_fala and self.texto_fala.strip())
        if self.tipo in (TipoCena.NARRACAO_OFF, TipoCena.FALA_EM_CENA) and not tem_fala:
            errors.append({"loc": "texto_fala", "msg": f"Cena do tipo {self.tipo.value} exige texto_fala preenchido"})
        if self.tipo == TipoCena.RESPIRO_ACAO and not tem_fala and self.duracao_fixa_seg is None:
            self.duracao_fixa_seg = 3.0
        if self.precisa_lipsync and self.tipo != TipoCena.FALA_EM_CENA:
            errors.append({"loc": "precisa_lipsync", "msg": "precisa_lipsync=True permitido apenas em fala_em_cena"})


class JobManifest(ContractModel):
    job_id: str = Field(min_length=3, max_length=120)
    modo_execucao: ModoExecucao = ModoExecucao.AUTONOMO
    pausar_pos_keyframes: bool = False
    max_gpu_minutes: int = Field(default=90, ge=5, le=700)
    max_tentativas_take: int = Field(default=3, ge=1, le=10)
    nota_minima_media: float = Field(default=7.0, ge=0.0, le=10.0)
    nota_minima_fisica: float = Field(default=6.0, ge=0.0, le=10.0)
    resolucao: ResolucaoSpec = Field(default_factory=ResolucaoSpec)
    duracao_max_take_seg: float = Field(default=4.5, gt=0.5, le=15.0)
    estilo_global: str = Field(
        default="cinematic film grain, 35mm lens, dramatic rim lighting, high detail",
        min_length=3,
    )
    prompt_negativo_global: str = Field(
        default="blurry, deformed face, extra limbs, melting objects, watermark",
        min_length=3,
    )
    briefing_bruto: str | None = None
    trilha_sonora: TrilhaSonoraSpec | None = None
    elenco: dict[str, PersonagemSpec] = Field(default_factory=dict)
    cenas: list[CenaSpec] = Field(default_factory=list)

    def _post_validate(self, errors: list[dict[str, Any]]) -> None:
        tem_briefing = bool(self.briefing_bruto and self.briefing_bruto.strip())
        if not self.cenas and not tem_briefing:
            errors.append(
                {
                    "loc": "cenas",
                    "msg": "Pedido invalido: informe ao menos uma cena em 'cenas' ou preencha 'briefing_bruto'",
                }
            )
        seen_ids: set[str] = set()
        for idx, cena in enumerate(self.cenas):
            if cena.cena_id in seen_ids:
                errors.append({"loc": f"cenas[{idx}].cena_id", "msg": f"cena_id duplicado: {cena.cena_id}"})
            seen_ids.add(cena.cena_id)
            if idx == 0 and cena.continuar_cena_anterior:
                errors.append(
                    {
                        "loc": "cenas[0].continuar_cena_anterior",
                        "msg": "A primeira cena nao pode ter continuar_cena_anterior=True",
                    }
                )


# ============================================================================
# PLANO DE LACUNAS E RELOGIO MESTRE (TIMELINE PLAN)
# ============================================================================


class PlanoLacunas(ContractModel):
    job_id: str = Field(min_length=3)
    nivel_completude: NivelCompletude
    gerar_roteiro_cenas: bool = False
    cenas_sem_keyframe: list[str] = Field(default_factory=list)
    cenas_continuidade: list[str] = Field(default_factory=list)
    vozes_substituidas_catalogo: dict[str, str] = Field(default_factory=dict)
    assets_ausentes: list[str] = Field(default_factory=list)
    cenas_geradas_internamente: list[CenaSpec] = Field(default_factory=list)
    criado_em: str = Field(default_factory=utc_now_iso)


class SubTakePlan(ContractModel):
    take_id: str = Field(min_length=3)
    cena_id: str = Field(min_length=1)
    take_idx: int = Field(ge=1)
    inicio_ms: int = Field(ge=0)
    fim_ms: int = Field(gt=0)
    duracao_ms: int = Field(gt=0)
    num_frames: int = Field(ge=1)
    precisa_lipsync: bool = False
    idempotency_key: str = Field(min_length=5)


class CenaTimeline(ContractModel):
    cena_id: str = Field(min_length=1)
    arquivo_audio_drive: str | None = None
    duracao_audio_ms: int = Field(gt=0)
    duracao_audio_seg: float = Field(gt=0.0)
    num_takes: int = Field(ge=1)
    takes: list[SubTakePlan] = Field(min_length=1)


class TimelinePlan(ContractModel):
    job_id: str = Field(min_length=3)
    fps: int = Field(ge=12, le=60)
    duracao_max_take_seg: float = Field(gt=0.5)
    duracao_total_ms: int = Field(gt=0)
    total_takes: int = Field(ge=1)
    cenas: list[CenaTimeline] = Field(min_length=1)
    criado_em: str = Field(default_factory=utc_now_iso)


# ============================================================================
# REGISTRY DE MODELOS (CONFIGURAVEL + TODO DE VALIDACAO T4) E MEMORIAS
# ============================================================================


class EngineRegistryEntry(ContractModel):
    """Entrada configuravel de motor pesado para evitar acoplamento ou compatibilidade inventada."""

    slot: Literal["tts", "keyframe", "video", "lipsync", "vlm_crew"]
    device: Literal["cuda:0", "cuda:1", "cpu"]
    engine_id: str = Field(min_length=2)
    weights_relpath: str = Field(min_length=2)
    quantization: str = "fp16"
    estimated_vram_gb: float = Field(ge=0.0, le=16.0)
    validated_on_kaggle_t4: bool = False
    validation_todo: str = "TODO(T4-VALIDATION): Validar consumo real de VRAM (<15GB) e wheels CUDA no Kaggle 2xT4"


class ModelRegistryConfig(ContractModel):
    weights_root: str = "/kaggle/input/video-factory-weights"
    wheels_root: str = "/kaggle/input/video-factory-wheels"
    engines: dict[str, EngineRegistryEntry] = Field(
        default_factory=lambda: {
            "tts": EngineRegistryEntry(
                slot="tts",
                device="cuda:0",
                engine_id="chatterbox-or-qwen3-tts-configurable",
                weights_relpath="tts/default_tts",
                quantization="fp16",
                estimated_vram_gb=4.5,
                validated_on_kaggle_t4=False,
            ),
            "keyframe": EngineRegistryEntry(
                slot="keyframe",
                device="cuda:0",
                engine_id="flux1-schnell-fp8-or-sdxl-pulid",
                weights_relpath="image/default_keyframe",
                quantization="fp8_or_int8",
                estimated_vram_gb=11.5,
                validated_on_kaggle_t4=False,
            ),
            "video": EngineRegistryEntry(
                slot="video",
                device="cuda:0",
                engine_id="ltx-video-or-wan-quantized",
                weights_relpath="video/default_video",
                quantization="int8_or_gguf",
                estimated_vram_gb=13.5,
                validated_on_kaggle_t4=False,
            ),
            "lipsync": EngineRegistryEntry(
                slot="lipsync",
                device="cuda:0",
                engine_id="latentsync-or-musetalk-or-rhubarb",
                weights_relpath="lipsync/default_lipsync",
                quantization="fp16",
                estimated_vram_gb=6.5,
                validated_on_kaggle_t4=False,
            ),
            "vlm_crew": EngineRegistryEntry(
                slot="vlm_crew",
                device="cuda:1",
                engine_id="qwen2.5-vl-7b-instruct-4bit",
                weights_relpath="vlm/qwen25_vl_7b_4bit",
                quantization="nf4_4bit",
                estimated_vram_gb=5.5,
                validated_on_kaggle_t4=False,
            ),
        }
    )


class StudioBrain(ContractModel):
    """Camada 1: Memoria permanente da produtora (/00_MEMORIA_STUDIO/studio_brain.json)."""

    versao: str = "1.0.0"
    regras_por_modelo: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "video": [
                "Em dialogo, manter plano medio frontal ou 3/4 e motion_strength <= 0.45",
                "Evitar giros rapidos de camera acima de 90 graus em takes curtos",
            ],
            "keyframe": [
                "Usar 4 steps em modo rápido FP8 ou ancoragem facial consistente com ficha_visual",
            ],
        }
    )
    presets_aprovados: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "video_default": {"cfg_scale": 3.5, "steps": 24, "motion_strength": 0.45},
            "keyframe_default": {"cfg_scale": 3.5, "steps": 4},
        }
    )
    vozes_padrao_catalogo: dict[str, str] = Field(
        default_factory=lambda: {
            "narrador": "/00_MEMORIA_STUDIO/vozes/narrador_padrao.wav",
            "masculino_adulto": "/00_MEMORIA_STUDIO/vozes/masculino_padrao.wav",
            "feminino_adulto": "/00_MEMORIA_STUDIO/vozes/feminino_padrao.wav",
            "default": "/00_MEMORIA_STUDIO/vozes/narrador_padrao.wav",
        }
    )
    licoes_universais: list[str] = Field(default_factory=list)
    model_registry: ModelRegistryConfig = Field(default_factory=ModelRegistryConfig)
    atualizado_em: str = Field(default_factory=utc_now_iso)


class EstadoVisualAtual(ContractModel):
    """Quadro Negro atualizado pelo Supervisor de Continuidade."""

    cena_anterior_id: str | None = None
    take_anterior_id: str | None = None
    roupa_travada: str = "figurino base conforme ficha_visual"
    iluminacao_travada: str = "iluminacao consistente com estilo_global"
    cenario_travado: str = "ambiente principal da cena"
    direcao_olhar: str = "centro-camera"
    nitidez_laplaciano_frame_ancora: float = 0.0


class FilaCenasMemory(ContractModel):
    concluidas: list[str] = Field(default_factory=list)
    em_andamento: str | None = None
    pendentes: list[str] = Field(default_factory=list)
    revisao_humana_dlq: list[str] = Field(default_factory=list)


class PonteiroRetomada(ContractModel):
    proxima_onda: int = Field(default=0, ge=0, le=7)
    proxima_cena: str | None = None
    proximo_take: int = Field(default=1, ge=1)
    arquivo_ultimo_frame_drive: str | None = None


class JobMemory(ContractModel):
    """Camada 2: Memoria episodica do trabalho (/01_FILA/{job_id}/memory/job_memory.json)."""

    job_id: str = Field(min_length=3)
    status: JobStatus = JobStatus.RECEBIDO
    resumo_executivo_atual: str = "Trabalho inicializado; aguardando triagem."
    ancoras_visuais_travadas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    estado_visual_atual: EstadoVisualAtual = Field(default_factory=EstadoVisualAtual)
    o_que_deu_certo: list[str] = Field(default_factory=list)
    o_que_deu_errado_e_evitar: list[str] = Field(default_factory=list)
    fila_cenas: FilaCenasMemory = Field(default_factory=FilaCenasMemory)
    ponteiro_retomada: PonteiroRetomada = Field(default_factory=PonteiroRetomada)
    estados_cenas: dict[str, CenaStatus] = Field(default_factory=dict)
    audios_gerados: dict[str, str] = Field(default_factory=dict)
    keyframes_aprovados: dict[str, str] = Field(default_factory=dict)
    takes_aprovados: dict[str, str] = Field(default_factory=dict)
    takes_lipsync_aplicado: list[str] = Field(default_factory=list)
    keyframes_liberados_humano: bool = False
    tentativas_por_take: dict[str, int] = Field(default_factory=dict)
    gpu_minutos_consumidos: float = Field(default=0.0, ge=0.0)
    compactacoes_realizadas: int = Field(default=0, ge=0)
    atualizado_em: str = Field(default_factory=utc_now_iso)


# ============================================================================
# MENSAGENS INTERNAS DA EQUIPE (CUDA:1 ROLE-SWITCHING)
# ============================================================================


class DecisaoProdutor(ContractModel):
    acao: OrdemAcaoProdutor
    motivo: str = Field(min_length=3)
    tentativa_atual: int = Field(ge=0)
    orcamento_restante: int = Field(ge=0)


class OrdemGeracaoDiretor(ContractModel):
    alvo_id: str = Field(min_length=1)
    prompt_positivo_en: str = Field(min_length=5)
    prompt_negativo_en: str = Field(min_length=3)
    cfg_scale: float = Field(default=3.5, ge=1.0, le=20.0)
    steps: int = Field(default=24, ge=1, le=100)
    motion_strength: float = Field(default=0.45, ge=0.05, le=1.0)
    seed: int = Field(default=42, ge=0)
    num_frames_alvo: int = Field(default=1, ge=1)
    ajustes_aplicados: list[str] = Field(default_factory=list)


class AvaliacaoCritico(ContractModel):
    alvo_id: str = Field(min_length=1)
    nota_media: float = Field(ge=0.0, le=10.0)
    score_fisica: float = Field(ge=0.0, le=10.0)
    score_identidade: float = Field(ge=0.0, le=10.0)
    score_prompt: float = Field(ge=0.0, le=10.0)
    aprovado: bool = False
    falta_conteudo_ou_curto: bool = False
    o_que_ficou_bom: list[str] = Field(default_factory=list)
    o_que_falhou: list[str] = Field(default_factory=list)
    ajuste_recomendado: str = ""
    reduzir_motion_delta: float = Field(default=0.15, ge=0.0, le=0.5)
    adicionar_negativo: str | None = None
    promover_a_licao_global: bool = False
    licao_global_texto: str | None = None


# ============================================================================
# INFRAESTRUTURA DRIVE, LOCKS, DLQ E RELATORIOS FINAIS
# ============================================================================


class SessionLock(ContractModel):
    owner_id: str = Field(min_length=3)
    job_id: str = Field(min_length=3)
    acquired_at_epoch: float = Field(ge=0.0)
    heartbeat_epoch: float = Field(ge=0.0)
    ttl_seconds: int = Field(default=600, ge=1)
    mode: Literal["BATCH", "SERVER"] = "BATCH"


class KaggleEndpointInfo(ContractModel):
    status: Literal["ONLINE", "OFFLINE"]
    public_url: str | None = None
    owner_id: str = Field(min_length=3)
    updated_at: str = Field(default_factory=utc_now_iso)


class RCALog(ContractModel):
    """Log de causa raiz gravado na Dead-Letter Queue (/99_ERROS/{job_id}/)."""

    job_id: str = Field(min_length=3)
    cena_id: str = Field(min_length=1)
    take_id: str = Field(min_length=1)
    status_revisao: Literal["REVISAO_HUMANA"] = "REVISAO_HUMANA"
    total_tentativas: int = Field(ge=1)
    melhor_tentativa_idx: int = Field(ge=1)
    melhor_nota_media: float = Field(ge=0.0, le=10.0)
    arquivo_melhor_tentativa_drive: str = Field(min_length=3)
    historico_falhas: list[str] = Field(default_factory=list)
    criado_em: str = Field(default_factory=utc_now_iso)


class AjusteSyncTake(ContractModel):
    take_id: str = Field(min_length=1)
    duracao_audio_alvo_ms: int = Field(gt=0)
    duracao_video_bruto_ms: int = Field(gt=0)
    fator_setpts_aplicado: float = Field(ge=0.92, le=1.08)
    requereu_ajuste_borda: bool = False


class RelatorioExecucao(ContractModel):
    job_id: str = Field(min_length=3)
    status_final: JobStatus
    duracao_total_ms: int = Field(gt=0)
    total_cenas: int = Field(ge=1)
    total_takes: int = Field(ge=1)
    takes_aprovados_direto: int = Field(ge=0)
    takes_em_dlq: list[str] = Field(default_factory=list)
    lipsync_aplicado_em: list[str] = Field(default_factory=list)
    ajustes_setpts: list[AjusteSyncTake] = Field(default_factory=list)
    ducking_trilha_aplicado: bool = False
    limpezas_vram_cuda0: int = Field(ge=0)
    arquivo_video_final_drive: str = Field(min_length=3)
    concluido_em: str = Field(default_factory=utc_now_iso)


class PostMortemProducao(ContractModel):
    job_id: str = Field(min_length=3)
    nivel_completude_entrada: NivelCompletude
    resumo_aprendizados: list[str] = Field(default_factory=list)
    licoes_promovidas_studio_brain: list[str] = Field(default_factory=list)
    gargalos_detectados: list[str] = Field(default_factory=list)
    recomendacoes_proximo_episodio_muse: list[str] = Field(default_factory=list)
    gerado_em: str = Field(default_factory=utc_now_iso)
