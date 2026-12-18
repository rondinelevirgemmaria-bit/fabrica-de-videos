"""Motor de Triagem Automatica de Lacunas (Etapa 3 - gap_analyzer.py).

Antes de carregar qualquer modelo pesado na cuda:0, inspeciona o pedido e os assets presentes
no Google Drive, classifica o nivel de completude (COMPLETO, PARCIAL ou SO_BRIEFING),
preenche automaticamente roteiro, prompts de keyframe e vozes faltantes do catalogo,
e persiste plano_lacunas.json de forma atomica.
"""

from __future__ import annotations

import json

from drive_bus import DriveBus, DrivePaths
from internal_crew import InternalCrewOrchestrator
from memory_manager import MemoryManager
from schemas import (
    CenaSpec,
    JobManifest,
    JobStatus,
    NivelCompletude,
    PersonagemSpec,
    PlanoLacunas,
    StudioBrain,
)


class GapAnalyzer:
    """Inspeciona assets e preenche lacunas do pedido antes das ondas de renderizacao."""

    def __init__(self, drive: DriveBus, crew: InternalCrewOrchestrator) -> None:
        self.drive = drive
        self.crew = crew

    def _resolve_asset_exists(self, job_id: str, asset_ref: str | None) -> bool:
        if not asset_ref or not asset_ref.strip():
            return False
        ref = asset_ref.strip()
        if ref.startswith("/"):
            return self.drive.exists(ref)
        candidate = DrivePaths.job_asset(job_id, ref)
        return self.drive.exists(candidate)

    def _load_voice_catalog(self, studio_brain: StudioBrain) -> dict[str, str]:
        catalog = dict(studio_brain.vozes_padrao_catalogo)
        if self.drive.exists(DrivePaths.VOZES_CATALOGO):
            try:
                raw = json.loads(self.drive.read_bytes(DrivePaths.VOZES_CATALOGO).decode("utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(k, str) and isinstance(v, str):
                            catalog[k] = v
            except Exception:
                pass
        if "default" not in catalog:
            catalog["default"] = "/00_MEMORIA_STUDIO/vozes/narrador_padrao.wav"
        return catalog

    def analyze_and_prepare(
        self,
        manifest: JobManifest,
        studio_brain: StudioBrain,
        *,
        memory_mgr: MemoryManager | None = None,
    ) -> tuple[JobManifest, PlanoLacunas]:
        """Executa triagem deterministica + geracao de roteiro (se SO_BRIEFING) e grava plano_lacunas.json."""
        if memory_mgr is not None and memory_mgr.job_memory is not None:
            if memory_mgr.job_memory.status in (JobStatus.RECEBIDO, JobStatus.PAUSADO_LIMITE_12H):
                memory_mgr.transition_status(
                    JobStatus.TRIAGEM_LACUNAS,
                    resumo="Executando triagem automatica de lacunas e assets.",
                    proxima_onda=1,
                )

        job_id = manifest.job_id
        voice_catalog = self._load_voice_catalog(studio_brain)

        gerar_roteiro = len(manifest.cenas) == 0
        cenas_geradas: list[CenaSpec] = []
        working_cenas: list[CenaSpec] = list(manifest.cenas)

        if gerar_roteiro:
            cenas_geradas = self.crew.produtor_gerar_roteiro(manifest)
            working_cenas = list(cenas_geradas)

        working_elenco: dict[str, PersonagemSpec] = {
            k: PersonagemSpec.model_validate(v.model_dump()) for k, v in manifest.elenco.items()
        }

        vozes_substituidas: dict[str, str] = {}
        assets_ausentes: list[str] = []
        cenas_sem_keyframe: list[str] = []
        cenas_continuidade: list[str] = []

        # Garante que todos os falantes citados nas cenas existam no elenco com voz valida
        referenced_speakers = {c.falante for c in working_cenas if c.falante}
        for speaker in sorted(referenced_speakers):
            assert speaker is not None
            if speaker not in working_elenco:
                working_elenco[speaker] = PersonagemSpec()

            spec = working_elenco[speaker]
            if not spec.voz_ref or not self._resolve_asset_exists(job_id, spec.voz_ref):
                if spec.voz_ref:
                    assets_ausentes.append(spec.voz_ref)
                fallback_voice = voice_catalog.get(speaker, voice_catalog["default"])
                spec.voz_ref = fallback_voice
                vozes_substituidas[speaker] = fallback_voice

            if spec.imagem_ref_rosto and not self._resolve_asset_exists(job_id, spec.imagem_ref_rosto):
                assets_ausentes.append(spec.imagem_ref_rosto)

        # Inspeciona cada cena quanto a imagem base, keyframe e continuidade
        enriched_cenas: list[CenaSpec] = []
        for idx, cena in enumerate(working_cenas):
            cena_dict = cena.model_dump()
            if idx == 0 and cena_dict["continuar_cena_anterior"]:
                cena_dict["continuar_cena_anterior"] = False

            if cena_dict["continuar_cena_anterior"]:
                cenas_continuidade.append(cena.cena_id)
            else:
                img_base = cena_dict.get("imagem_base_cena")
                already_approved_kf = self.drive.exists(DrivePaths.cena_keyframe(job_id, cena.cena_id))
                has_valid_base = self._resolve_asset_exists(job_id, img_base)
                if img_base and not has_valid_base:
                    assets_ausentes.append(img_base)
                    cena_dict["imagem_base_cena"] = None

                if not has_valid_base and not already_approved_kf:
                    cenas_sem_keyframe.append(cena.cena_id)
                    if not cena_dict.get("prompt_keyframe"):
                        char_ref = cena_dict.get("usar_ref_personagem")
                        ficha = (
                            working_elenco[char_ref].ficha_visual
                            if (char_ref and char_ref in working_elenco and working_elenco[char_ref].ficha_visual)
                            else "cinematic subject"
                        )
                        contexto = (cena_dict.get("texto_fala") or cena_dict.get("prompt_movimento") or "")[:90]
                        cena_dict["prompt_keyframe"] = f"Keyframe of {ficha}, scene context: {contexto}"

            enriched_cenas.append(CenaSpec.model_validate(cena_dict))

        # Verifica trilha sonora opcional
        if manifest.trilha_sonora and not self._resolve_asset_exists(job_id, manifest.trilha_sonora.arquivo_asset):
            assets_ausentes.append(manifest.trilha_sonora.arquivo_asset)

        if gerar_roteiro:
            nivel = NivelCompletude.SO_BRIEFING
        elif cenas_sem_keyframe or vozes_substituidas or assets_ausentes:
            nivel = NivelCompletude.PARCIAL
        else:
            nivel = NivelCompletude.COMPLETO

        updated_manifest_dict = manifest.model_dump()
        updated_manifest_dict["elenco"] = {k: v.model_dump() for k, v in working_elenco.items()}
        updated_manifest_dict["cenas"] = [c.model_dump() for c in enriched_cenas]
        updated_manifest = JobManifest.model_validate(updated_manifest_dict)

        plano = PlanoLacunas(
            job_id=job_id,
            nivel_completude=nivel,
            gerar_roteiro_cenas=gerar_roteiro,
            cenas_sem_keyframe=cenas_sem_keyframe,
            cenas_continuidade=cenas_continuidade,
            vozes_substituidas_catalogo=vozes_substituidas,
            assets_ausentes=sorted(set(assets_ausentes)),
            cenas_geradas_internamente=cenas_geradas,
        )

        self.drive.write_model_atomic(DrivePaths.plano_lacunas(job_id), plano, create_bak=True)
        if gerar_roteiro or vozes_substituidas or cenas_sem_keyframe:
            self.drive.write_model_atomic(DrivePaths.job_manifest(job_id), updated_manifest, create_bak=True)

        if memory_mgr is not None:
            memory_mgr.sync_manifest_scenes(updated_manifest)

        return updated_manifest, plano
