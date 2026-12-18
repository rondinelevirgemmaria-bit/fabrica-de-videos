"""Camada de QC e correcao de imagem antes do motor de video (Wan / LTX).

Garante que nenhuma imagem/keyframe corrompida, borrada ou fora de padrao seja
enviada ao motor de video pesado na GPU. Totalmente mockavel e 100% offline/stdlib.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

from stages.stage_visual_video import (
    compute_laplacian_variance,
    make_synthetic_pattern_png,
)


class ImageQCFailedError(RuntimeError):
    """Disparado quando a imagem falha no QC mesmo apos esgotar tentativas de correcao."""

    def __init__(self, message: str, *, result: PreVideoQCResult) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class ImageQCReport:
    """Resultado estruturado de uma rodada de validacao de imagem pre-video."""

    approved: bool
    sharpness_score: float
    min_sharpness: float
    issues: list[str] = field(default_factory=list)
    attempt: int = 1
    corrected: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "sharpness_score": self.sharpness_score,
            "min_sharpness": self.min_sharpness,
            "issues": list(self.issues),
            "attempt": self.attempt,
            "corrected": self.corrected,
            "metadata": dict(self.metadata),
        }


@dataclass
class PreVideoQCResult:
    """Resultado consolidado do portao de QC/correcao antes do Wan."""

    approved: bool
    final_image_bytes: bytes
    reports: list[ImageQCReport] = field(default_factory=list)
    corrections_applied: int = 0
    blocked_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "corrections_applied": self.corrections_applied,
            "blocked_reason": self.blocked_reason,
            "reports": [r.to_dict() for r in self.reports],
            "final_image_size_bytes": len(self.final_image_bytes),
        }


class ImageQCValidator(ABC):
    """Interface mockavel para validacao de imagem antes do motor de video."""

    @abstractmethod
    def validate(
        self,
        image_bytes: bytes,
        *,
        attempt: int = 1,
        corrected: bool = False,
        context: dict[str, Any] | None = None,
    ) -> ImageQCReport:
        """Valida qualidade tecnica/visual da imagem e retorna ImageQCReport."""


class ImageCorrector(ABC):
    """Interface mockavel para correcao automatica de imagem reprovada no QC."""

    @abstractmethod
    def correct(
        self,
        image_bytes: bytes,
        *,
        issues: list[str],
        attempt: int,
        context: dict[str, Any] | None = None,
    ) -> bytes:
        """Aplica correcao/regeneracao na imagem e retorna novos bytes."""


class DefaultImageQCValidator(ImageQCValidator):
    """Validador deterministico offline baseado em integridade PNG + nitidez Laplaciano."""

    _PNG_SIG = b"\x89PNG\r\n\x1a\n"

    def __init__(
        self,
        *,
        min_sharpness: float = 50.0,
        min_bytes: int = 32,
        require_png_header: bool = True,
        extra_check: Callable[[bytes, dict[str, Any]], list[str]] | None = None,
    ) -> None:
        self.min_sharpness = float(min_sharpness)
        self.min_bytes = int(min_bytes)
        self.require_png_header = bool(require_png_header)
        self._extra_check = extra_check
        self.calls: int = 0

    def validate(
        self,
        image_bytes: bytes,
        *,
        attempt: int = 1,
        corrected: bool = False,
        context: dict[str, Any] | None = None,
    ) -> ImageQCReport:
        self.calls += 1
        issues: list[str] = []
        ctx = dict(context or {})

        if not image_bytes or len(image_bytes) < self.min_bytes:
            issues.append(f"imagem_vazia_ou_muito_pequena (<{self.min_bytes} bytes)")

        if self.require_png_header and not image_bytes.startswith(self._PNG_SIG):
            issues.append("assinatura_png_invalida")

        sharpness = compute_laplacian_variance(image_bytes) if image_bytes else 0.0
        if sharpness < self.min_sharpness:
            issues.append(
                f"nitidez_baixa (laplaciano={sharpness:.2f} < minimo={self.min_sharpness:.2f})"
            )

        if self._extra_check is not None:
            extra_issues = self._extra_check(image_bytes, ctx)
            if extra_issues:
                issues.extend(extra_issues)

        return ImageQCReport(
            approved=(len(issues) == 0),
            sharpness_score=round(sharpness, 4),
            min_sharpness=self.min_sharpness,
            issues=issues,
            attempt=attempt,
            corrected=corrected,
            metadata={"size_bytes": len(image_bytes), "context_keys": sorted(ctx.keys())},
        )


class MockImageCorrector(ImageCorrector):
    """Corretor mock deterministico que melhora contraste/nitidez da imagem reprovada."""

    def __init__(
        self,
        *,
        target_contrast: int = 230,
        succeed_on_attempt: int = 1,
    ) -> None:
        self.target_contrast = target_contrast
        self.succeed_on_attempt = max(1, int(succeed_on_attempt))
        self.correction_log: list[dict[str, Any]] = []

    def correct(
        self,
        image_bytes: bytes,
        *,
        issues: list[str],
        attempt: int,
        context: dict[str, Any] | None = None,
    ) -> bytes:
        self.correction_log.append(
            {"attempt": attempt, "issues": list(issues), "input_size": len(image_bytes)}
        )
        if attempt >= self.succeed_on_attempt:
            return make_synthetic_pattern_png(
                seed=100 + attempt,
                sharpness_contrast=self.target_contrast,
            )
        # Mantem imagem borrada ate atingir succeed_on_attempt
        return make_synthetic_pattern_png(seed=10 + attempt, sharpness_contrast=2)


class PreVideoQCGate:
    """Portao obrigatorio de QC/correcao de imagem antes de acionar o motor de video (Wan)."""

    def __init__(
        self,
        *,
        validator: ImageQCValidator | None = None,
        corrector: ImageCorrector | None = None,
        max_correction_attempts: int = 2,
    ) -> None:
        self.validator = validator or DefaultImageQCValidator()
        self.corrector = corrector
        self.max_correction_attempts = max(0, int(max_correction_attempts))

    def evaluate_and_prepare(
        self,
        image_bytes: bytes,
        *,
        context: dict[str, Any] | None = None,
        raise_on_failure: bool = False,
    ) -> PreVideoQCResult:
        """Valida imagem e tenta correcao automatica se reprovada; bloqueia Wan se falhar."""
        reports: list[ImageQCReport] = []
        current_bytes = image_bytes
        corrections = 0

        report = self.validator.validate(
            current_bytes,
            attempt=1,
            corrected=False,
            context=context,
        )
        reports.append(report)
        if report.approved:
            return PreVideoQCResult(
                approved=True,
                final_image_bytes=current_bytes,
                reports=reports,
                corrections_applied=0,
                blocked_reason=None,
            )

        if self.corrector is not None:
            for corr_idx in range(1, self.max_correction_attempts + 1):
                current_bytes = self.corrector.correct(
                    current_bytes,
                    issues=report.issues,
                    attempt=corr_idx,
                    context=context,
                )
                corrections += 1
                report = self.validator.validate(
                    current_bytes,
                    attempt=corr_idx + 1,
                    corrected=True,
                    context=context,
                )
                reports.append(report)
                if report.approved:
                    return PreVideoQCResult(
                        approved=True,
                        final_image_bytes=current_bytes,
                        reports=reports,
                        corrections_applied=corrections,
                        blocked_reason=None,
                    )

        reason = (
            f"QC pre-video reprovado apos {corrections} correcao(oes): "
            + "; ".join(report.issues)
        )
        result = PreVideoQCResult(
            approved=False,
            final_image_bytes=current_bytes,
            reports=reports,
            corrections_applied=corrections,
            blocked_reason=reason,
        )
        if raise_on_failure:
            raise ImageQCFailedError(reason, result=result)
        return result
