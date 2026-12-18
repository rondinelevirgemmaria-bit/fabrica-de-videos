"""Equipe Multi-Agente Interna na cuda:1 via Role-Switching (custo de troca: 0 ms).

Uma unica instancia de VLM 4-bit residente na cuda:1 alterna quatro papeis:
1. ProdutorDeLinha
2. SupervisorDeContinuidade
3. DiretorTecnico
4. CriticoVisual

Toda decisao critica (aprovacao, ajuste cirurgico, teto de tentativas e ida para DLQ)
e validada por contratos tipados e governada 100% pelo roteador deterministico em Python.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
import hashlib
import re
from typing import Any, Callable

from schemas import (
    AvaliacaoCritico,
    CenaSpec,
    DecisaoProdutor,
    EngineRegistryEntry,
    EstadoVisualAtual,
    JobManifest,
    OrdemAcaoProdutor,
    OrdemGeracaoDiretor,
    PlanoLacunas,
    PostMortemProducao,
    RelatorioExecucao,
    StudioBrain,
    TipoCena,
)


class CrewRole(str, Enum):
    PRODUTOR = "ProdutorDeLinha"
    CONTINUIDADE = "SupervisorDeContinuidade"
    DIRETOR = "DiretorTecnico"
    CRITICO = "CriticoVisual"


ROLE_SYSTEM_PROMPTS: dict[CrewRole, str] = {
    CrewRole.PRODUTOR: (
        "Voce e o Produtor de Linha da Fabrica Autonoma de Video. Responda estritamente em JSON "
        "tipado para quebrar briefings em cenas, controlar orcamento de tentativas, compactar memoria e gerar post-mortem."
    ),
    CrewRole.CONTINUIDADE: (
        "Voce e o Supervisor de Continuidade. Inspecione o frame anterior aprovado e trave figurino, "
        "iluminacao, cenario e direcao do olhar no Quadro Negro em JSON."
    ),
    CrewRole.DIRETOR: (
        "Voce e o Diretor Tecnico. Converta a cena, estado visual, regras do studio e feedback do Critico "
        "em parametros exatos para a cuda:0 (prompt ingles, negativo, CFG, steps, motion_strength, seed)."
    ),
    CrewRole.CRITICO: (
        "Voce e o Critico Visual (Juiz). Avalie 4 frames equidistantes em fisica, identidade e aderencia ao prompt. "
        "Separe o que ficou bom do que falhou e recomende ajuste cirurgico em JSON."
    ),
}


class VLMAdapter(ABC):
    """Interface para isolar o modelo VLM 4-bit residente na cuda:1."""

    device: str = "cuda:1"

    @abstractmethod
    def infer_structured(
        self,
        *,
        role: CrewRole,
        system_prompt: str,
        payload: dict[str, Any],
        images: list[bytes] | None = None,
    ) -> dict[str, Any]:
        """Executa inferencia com Role-Switching mantendo uma unica instancia residente na cuda:1."""


class ConfigurableCuda1VLMAdapter(VLMAdapter):
    """Adapter real configuravel para carregar VLM 4-bit (ex.: Qwen2.5-VL-7B) em cuda:1 no Kaggle.

    TODO(T4-VALIDATION): Validar carregamento bitsandbytes NF4 / AWQ em cuda:1 (device_map={'': 1})
    com os pesos montados em /kaggle/input/video-factory-weights/ sem invadir VRAM da cuda:0.
    """

    def __init__(self, registry_entry: EngineRegistryEntry, weights_root: str) -> None:
        if registry_entry.device != "cuda:1":
            raise ValueError(f"Equipe VLM deve residir exclusivamente em cuda:1 (recebido={registry_entry.device})")
        self.registry_entry = registry_entry
        self.weights_root = weights_root
        self.device = "cuda:1"
        self._loaded_model: Any | None = None
        self._loaded_processor: Any | None = None

    def ensure_loaded(self) -> None:
        if self._loaded_model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Pacotes torch/transformers/bitsandbytes indisponiveis fora do Kaggle. "
                "Use MockVLMAdapter para execucao local/testes."
            ) from exc

        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError("Kaggle Dual-GPU (2x T4) necessario para alocar VLM dedicado na cuda:1.")

        model_dir = f"{self.weights_root.rstrip('/')}/{self.registry_entry.weights_relpath.lstrip('/')}"
        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self._loaded_processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self._loaded_model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=bnb_cfg,
            device_map={"": 1},
            local_files_only=True,
        )

    def infer_structured(
        self,
        *,
        role: CrewRole,
        system_prompt: str,
        payload: dict[str, Any],
        images: list[bytes] | None = None,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        raise NotImplementedError(
            "TODO(T4-VALIDATION): Conectar decodificacao constrained-JSON do VLM escolhido em video-factory-weights."
        )


CriticHook = Callable[[str, dict[str, Any], list[bytes]], dict[str, Any] | None]


class MockVLMAdapter(VLMAdapter):
    """VLM deterministico residente simulado (cuda:1) para testes locais/mock sem GPU e sem rede.

    Aceita hooks opcionais para simular reprovacoes de qualidade, takes curtos e licoes recorrentes.
    """

    def __init__(self, *, critic_hook: CriticHook | None = None) -> None:
        self.device = "cuda:1"
        self.critic_hook = critic_hook
        self.role_switch_log: list[CrewRole] = []
        self.single_instance_loaded: bool = True

    def infer_structured(
        self,
        *,
        role: CrewRole,
        system_prompt: str,
        payload: dict[str, Any],
        images: list[bytes] | None = None,
    ) -> dict[str, Any]:
        assert system_prompt == ROLE_SYSTEM_PROMPTS[role]
        self.role_switch_log.append(role)
        imgs = images or []

        if role == CrewRole.PRODUTOR:
            return self._handle_produtor(payload)
        if role == CrewRole.CONTINUIDADE:
            return self._handle_continuidade(payload, imgs)
        if role == CrewRole.DIRETOR:
            return self._handle_diretor(payload)
        if role == CrewRole.CRITICO:
            return self._handle_critico(payload, imgs)
        raise ValueError(f"Papel desconhecido: {role}")

    def _handle_produtor(self, payload: dict[str, Any]) -> dict[str, Any]:
        task = payload.get("task")
        if task == "break_briefing":
            briefing = str(payload.get("briefing_bruto") or "").strip()
            elenco_keys = list((payload.get("elenco") or {}).keys())
            sentences = [s.strip() for s in re.split(r"[.!?]+", briefing) if s.strip()]
            if not sentences:
                sentences = [briefing or "Cena inicial gerada automaticamente pelo Produtor."]
            non_narrator = [k for k in elenco_keys if k.lower() != "narrador"]
            cenas_out: list[dict[str, Any]] = []
            for idx, sent in enumerate(sentences[:6], start=1):
                cid = f"c{idx:02d}"
                if idx % 2 == 0 and non_narrator:
                    char_id = non_narrator[0]
                    cenas_out.append(
                        {
                            "cena_id": cid,
                            "tipo": TipoCena.FALA_EM_CENA.value,
                            "falante": char_id,
                            "texto_fala": sent,
                            "emocao_voz": "intenso, natural",
                            "usar_ref_personagem": char_id,
                            "prompt_keyframe": f"Medium close-up of [{char_id}] speaking in cinematic lighting",
                            "prompt_movimento": "Subtle natural head motion while talking",
                            "precisa_lipsync": True,
                            "continuar_cena_anterior": False,
                            "transicao_saida": "cut",
                        }
                    )
                else:
                    cenas_out.append(
                        {
                            "cena_id": cid,
                            "tipo": TipoCena.NARRACAO_OFF.value,
                            "falante": "narrador",
                            "texto_fala": sent,
                            "emocao_voz": "calmo, narrativo",
                            "prompt_keyframe": f"Wide establishing shot matching: {sent[:90]}",
                            "prompt_movimento": "Slow cinematic push-in camera motion",
                            "precisa_lipsync": False,
                            "continuar_cena_anterior": idx > 1,
                            "transicao_saida": "cut",
                        }
                    )
            return {"cenas": cenas_out}

        if task == "post_mortem":
            dlq_list = payload.get("takes_em_dlq", [])
            gargalos = (
                [f"{len(dlq_list)} take(s) enviados para revisao humana em /99_ERROS/"]
                if dlq_list
                else ["Nenhum take caiu em DLQ; pipeline estabilizado."]
            )
            return {
                "resumo_aprendizados": [
                    "Relogio mestre de audio garantiu contagem deterministica de frames.",
                    "Isolamento Dual-GPU manteve cuda:0 limpa entre ondas.",
                ],
                "gargalos_detectados": gargalos,
                "recomendacoes_proximo_episodio_muse": [
                    "Enviar ficha_visual detalhada para todos os personagens com fala_em_cena.",
                ],
            }

        return {}

    def _handle_continuidade(self, payload: dict[str, Any], images: list[bytes]) -> dict[str, Any]:
        prev = payload.get("estado_visual_atual") or {}
        ficha = payload.get("ficha_visual") or prev.get("roupa_travada") or "figurino base consistente"
        frame_sig = hashlib.md5(images[0]).hexdigest()[:6] if images else "init00"
        return {
            "cena_anterior_id": payload.get("cena_id"),
            "take_anterior_id": payload.get("take_id"),
            "roupa_travada": str(ficha)[:120],
            "iluminacao_travada": f"continuidade cromatica ({frame_sig}) alinhada ao estilo_global",
            "cenario_travado": f"ambiente continuo da cena {payload.get('cena_id')}",
            "direcao_olhar": "mantida do frame ancora",
            "nitidez_laplaciano_frame_ancora": float(payload.get("sharpness", 0.0)),
        }

    def _handle_diretor(self, payload: dict[str, Any]) -> dict[str, Any]:
        alvo_id = str(payload["alvo_id"])
        seed_base = int(hashlib.sha256(alvo_id.encode("utf-8")).hexdigest()[:6], 16) % 100_000
        return {
            "seed_sugerida": seed_base,
            "nota_direcao": "enquadramento cinematografico travado com estado_visual_atual",
        }

    def _handle_critico(self, payload: dict[str, Any], images: list[bytes]) -> dict[str, Any]:
        alvo_id = str(payload["alvo_id"])
        if self.critic_hook is not None:
            custom = self.critic_hook(alvo_id, payload, images)
            if custom is not None:
                return custom

        num_frames_gerados = int(payload.get("actual_frames_count", 1))
        num_frames_alvo = int(payload.get("num_frames_alvo", 1))
        falta_conteudo = num_frames_gerados < num_frames_alvo or len(images) == 0

        if falta_conteudo:
            return {
                "nota_media": 5.0,
                "score_fisica": 6.5,
                "score_identidade": 7.0,
                "score_prompt": 5.0,
                "falta_conteudo_ou_curto": True,
                "o_que_ficou_bom": [" Paleta e identidade inicial preservadas"],
                "o_que_falhou": [f"Take curto/incompleto: gerou {num_frames_gerados}/{num_frames_alvo} frames"],
                "ajuste_recomendado": "Regerar completando a contagem exata de frames exigida pelo Relogio Mestre",
                "reduzir_motion_delta": 0.05,
                "adicionar_negativo": "abrupt cut, frozen frame",
                "promover_a_licao_global": False,
            }

        return {
            "nota_media": 8.4,
            "score_fisica": 8.1,
            "score_identidade": 8.6,
            "score_prompt": 8.5,
            "falta_conteudo_ou_curto": False,
            "o_que_ficou_bom": ["Fisica coerente", "Ancora facial estavel", "Iluminacao fiel ao estilo_global"],
            "o_que_falhou": [],
            "ajuste_recomendado": "Nenhuma correcao necessaria",
            "reduzir_motion_delta": 0.0,
            "adicionar_negativo": None,
            "promover_a_licao_global": False,
        }


class InternalCrewOrchestrator:
    """Roteador 100% deterministico em Python sobre o VLM unico na cuda:1.

    Ordem de turnos fixa: Produtor -> Continuidade -> Diretor -> Motor (cuda:0) -> Critico (cuda:1).
    """

    def __init__(self, vlm: VLMAdapter | None = None) -> None:
        self.vlm: VLMAdapter = vlm or MockVLMAdapter()
        self.turn_history: list[tuple[CrewRole, str]] = []

    def produtor_gerar_roteiro(self, manifest: JobManifest) -> list[CenaSpec]:
        self.turn_history.append((CrewRole.PRODUTOR, f"roteiro:{manifest.job_id}"))
        raw = self.vlm.infer_structured(
            role=CrewRole.PRODUTOR,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.PRODUTOR],
            payload={
                "task": "break_briefing",
                "briefing_bruto": manifest.briefing_bruto,
                "estilo_global": manifest.estilo_global,
                "elenco": {k: v.model_dump() for k, v in manifest.elenco.items()},
            },
        )
        cenas_raw = raw.get("cenas", [])
        return [CenaSpec.model_validate(c) for c in cenas_raw]

    def produtor_decidir_turno(
        self,
        *,
        alvo_id: str,
        tentativa_atual: int,
        max_tentativas: int,
        ultima_avaliacao: AvaliacaoCritico | None,
    ) -> DecisaoProdutor:
        """Decisao deterministica do Produtor sobre continuar, gerar mais, refazer ou enviar a DLQ."""
        self.turn_history.append((CrewRole.PRODUTOR, f"decisao:{alvo_id}:t{tentativa_atual}"))
        orcamento_restante = max(0, max_tentativas - tentativa_atual)

        if ultima_avaliacao is None:
            return DecisaoProdutor(
                acao=OrdemAcaoProdutor.AVANCAR,
                motivo="Iniciar primeira geracao do ativo.",
                tentativa_atual=tentativa_atual,
                orcamento_restante=orcamento_restante,
            )

        if ultima_avaliacao.aprovado:
            return DecisaoProdutor(
                acao=OrdemAcaoProdutor.AVANCAR,
                motivo=f"Aprovado pelo Critico (media={ultima_avaliacao.nota_media:.2f}, fisica={ultima_avaliacao.score_fisica:.2f}).",
                tentativa_atual=tentativa_atual,
                orcamento_restante=orcamento_restante,
            )

        if tentativa_atual >= max_tentativas:
            return DecisaoProdutor(
                acao=OrdemAcaoProdutor.DLQ,
                motivo=f"Orcamento de {max_tentativas} tentativas esgotado; acionar Dead-Letter Queue (/99_ERROS/).",
                tentativa_atual=tentativa_atual,
                orcamento_restante=0,
            )

        if ultima_avaliacao.falta_conteudo_ou_curto:
            return DecisaoProdutor(
                acao=OrdemAcaoProdutor.GERAR_MAIS,
                motivo="Ativo incompleto ou menor que a duracao do Relogio Mestre; gerar mais automaticamente.",
                tentativa_atual=tentativa_atual,
                orcamento_restante=orcamento_restante,
            )

        return DecisaoProdutor(
            acao=OrdemAcaoProdutor.REFAZER,
            motivo=f"Nota abaixo do minimo; aplicar ajuste cirurgico do Diretor (tentativa {tentativa_atual + 1}/{max_tentativas}).",
            tentativa_atual=tentativa_atual,
            orcamento_restante=orcamento_restante,
        )

    def continuidade_atualizar_quadro(
        self,
        *,
        cena: CenaSpec,
        take_id: str,
        frame_bytes: bytes | None,
        sharpness_score: float,
        estado_atual: EstadoVisualAtual,
        manifest: JobManifest,
    ) -> EstadoVisualAtual:
        self.turn_history.append((CrewRole.CONTINUIDADE, f"continuidade:{take_id}"))
        ficha = None
        if cena.usar_ref_personagem and cena.usar_ref_personagem in manifest.elenco:
            ficha = manifest.elenco[cena.usar_ref_personagem].ficha_visual

        raw = self.vlm.infer_structured(
            role=CrewRole.CONTINUIDADE,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.CONTINUIDADE],
            payload={
                "cena_id": cena.cena_id,
                "take_id": take_id,
                "ficha_visual": ficha,
                "sharpness": sharpness_score,
                "estado_visual_atual": estado_atual.model_dump(),
            },
            images=[frame_bytes] if frame_bytes else [],
        )
        return EstadoVisualAtual.model_validate(raw)

    def diretor_emitir_ordem(
        self,
        *,
        alvo_id: str,
        cena: CenaSpec,
        manifest: JobManifest,
        studio_brain: StudioBrain,
        compact_memory: dict[str, Any],
        tentativa_idx: int,
        num_frames_alvo: int,
        is_keyframe: bool = False,
        ordem_anterior: OrdemGeracaoDiretor | None = None,
        feedback_critico: AvaliacaoCritico | None = None,
    ) -> OrdemGeracaoDiretor:
        """Emite parametros exatos para a cuda:0 aplicando licoes do studio e ajuste cirurgico em retries."""
        self.turn_history.append((CrewRole.DIRETOR, f"ordem:{alvo_id}:t{tentativa_idx}"))
        vlm_hint = self.vlm.infer_structured(
            role=CrewRole.DIRETOR,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.DIRETOR],
            payload={
                "alvo_id": alvo_id,
                "cena_id": cena.cena_id,
                "tentativa_idx": tentativa_idx,
                "is_keyframe": is_keyframe,
                "compact_memory": compact_memory,
            },
        )

        preset_key = "keyframe_default" if is_keyframe else "video_default"
        preset = studio_brain.presets_aprovados.get(preset_key, {})
        base_cfg = float(preset.get("cfg_scale", 3.5))
        base_steps = int(preset.get("steps", 4 if is_keyframe else 24))
        base_motion = float(preset.get("motion_strength", 0.45))

        ficha_char = ""
        if cena.usar_ref_personagem and cena.usar_ref_personagem in manifest.elenco:
            ficha_char = manifest.elenco[cena.usar_ref_personagem].ficha_visual or ""

        base_scene_prompt = cena.prompt_keyframe or cena.prompt_movimento
        if ficha_char and f"[{cena.usar_ref_personagem}]" in base_scene_prompt:
            base_scene_prompt = base_scene_prompt.replace(f"[{cena.usar_ref_personagem}]", ficha_char)
        elif ficha_char:
            base_scene_prompt = f"{ficha_char}. {base_scene_prompt}"

        estado_vis = compact_memory.get("estado_visual", {})
        continuity_tag = estado_vis.get("iluminacao_travada", "")

        prompt_pos = f"{base_scene_prompt}, {cena.prompt_movimento}, {manifest.estilo_global}"
        if continuity_tag:
            prompt_pos = f"{prompt_pos}, {continuity_tag}"

        prompt_neg = manifest.prompt_negativo_global
        ajustes: list[str] = []

        # Se a cena e de dialogo/fala_em_cena, aplica regra permanente do studio_brain
        if cena.tipo == TipoCena.FALA_EM_CENA and base_motion > 0.45:
            base_motion = 0.45
            ajustes.append("regra_studio:dialogo_motion_le_0.45")

        # Incorpora licoes globais promovidas durante a sessao
        for licao in studio_brain.licoes_universais[-3:]:
            if "negativo:" in licao.lower():
                termo = licao.split(":", 1)[1].strip()
                if termo and termo not in prompt_neg:
                    prompt_neg = f"{prompt_neg}, {termo}"
            ajustes.append(f"licao_global:{licao[:45]}")

        seed_base = int(vlm_hint.get("seed_sugerida", 1024))

        if tentativa_idx > 1 and ordem_anterior is not None and feedback_critico is not None:
            # Preserva o que ficou bom e aplica ajuste cirurgico deterministico
            kept = ", ".join(feedback_critico.o_que_ficou_bom[:2]).strip()
            if kept:
                prompt_pos = f"{ordem_anterior.prompt_positivo_en} (keep: {kept})"
            delta = feedback_critico.reduzir_motion_delta if feedback_critico.reduzir_motion_delta > 0 else 0.15
            novo_motion = round(max(0.10, ordem_anterior.motion_strength - delta), 3)
            novo_seed = ordem_anterior.seed + 7919 * tentativa_idx
            prompt_neg = ordem_anterior.prompt_negativo_en
            if feedback_critico.adicionar_negativo:
                extra_neg = feedback_critico.adicionar_negativo.strip()
                if extra_neg and extra_neg not in prompt_neg:
                    prompt_neg = f"{prompt_neg}, {extra_neg}"
            elif feedback_critico.o_que_falhou:
                defect = feedback_critico.o_que_falhou[0][:50]
                prompt_neg = f"{prompt_neg}, {defect}"

            ajustes.extend(
                [
                    f"reduziu_motion:{ordem_anterior.motion_strength:.2f}->{novo_motion:.2f}",
                    f"trocou_seed:{ordem_anterior.seed}->{novo_seed}",
                    "adicionou_defeito_ao_negativo",
                ]
            )
            if feedback_critico.falta_conteudo_ou_curto:
                ajustes.append(f"completar_frames_exatos:{num_frames_alvo}")

            return OrdemGeracaoDiretor(
                alvo_id=alvo_id,
                prompt_positivo_en=prompt_pos,
                prompt_negativo_en=prompt_neg,
                cfg_scale=ordem_anterior.cfg_scale,
                steps=min(60, ordem_anterior.steps + 4),
                motion_strength=novo_motion,
                seed=novo_seed,
                num_frames_alvo=num_frames_alvo,
                ajustes_aplicados=ajustes,
            )

        return OrdemGeracaoDiretor(
            alvo_id=alvo_id,
            prompt_positivo_en=prompt_pos,
            prompt_negativo_en=prompt_neg,
            cfg_scale=base_cfg,
            steps=base_steps,
            motion_strength=base_motion,
            seed=seed_base,
            num_frames_alvo=num_frames_alvo,
            ajustes_aplicados=ajustes,
        )

    def critico_avaliar(
        self,
        *,
        alvo_id: str,
        sampled_frames: list[bytes],
        ordem_diretor: OrdemGeracaoDiretor,
        manifest: JobManifest,
        tentativa_idx: int,
        actual_frames_count: int,
    ) -> AvaliacaoCritico:
        """Avalia até 4 frames equidistantes e aplica regra deterministica de aprovacao em Python."""
        self.turn_history.append((CrewRole.CRITICO, f"avaliar:{alvo_id}:t{tentativa_idx}"))
        frames_4 = sampled_frames[:4]
        raw = self.vlm.infer_structured(
            role=CrewRole.CRITICO,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.CRITICO],
            payload={
                "alvo_id": alvo_id,
                "tentativa_idx": tentativa_idx,
                "prompt_alvo": ordem_diretor.prompt_positivo_en,
                "motion_strength": ordem_diretor.motion_strength,
                "num_frames_alvo": ordem_diretor.num_frames_alvo,
                "actual_frames_count": actual_frames_count,
            },
            images=frames_4,
        )

        nota_media = float(raw.get("nota_media", 0.0))
        score_fisica = float(raw.get("score_fisica", 0.0))
        score_identidade = float(raw.get("score_identidade", nota_media))
        score_prompt = float(raw.get("score_prompt", nota_media))
        falta_conteudo = bool(raw.get("falta_conteudo_ou_curto", False)) or (
            actual_frames_count < ordem_diretor.num_frames_alvo
        )

        # Regra deterministica da especificacao: media >= nota_minima_media (7.0) e score_fisica >= nota_minima_fisica (6.0)
        aprovado = (
            (nota_media >= manifest.nota_minima_media)
            and (score_fisica >= manifest.nota_minima_fisica)
            and (not falta_conteudo)
        )

        return AvaliacaoCritico(
            alvo_id=alvo_id,
            nota_media=nota_media,
            score_fisica=score_fisica,
            score_identidade=score_identidade,
            score_prompt=score_prompt,
            aprovado=aprovado,
            falta_conteudo_ou_curto=falta_conteudo,
            o_que_ficou_bom=list(raw.get("o_que_ficou_bom", [])),
            o_que_falhou=list(raw.get("o_que_falhou", [])),
            ajuste_recomendado=str(raw.get("ajuste_recomendado", "")),
            reduzir_motion_delta=float(raw.get("reduzir_motion_delta", 0.15)),
            adicionar_negativo=raw.get("adicionar_negativo"),
            promover_a_licao_global=bool(raw.get("promover_a_licao_global", False)),
            licao_global_texto=raw.get("licao_global_texto"),
        )

    def produtor_gerar_post_mortem(
        self,
        *,
        manifest: JobManifest,
        plano_lacunas: PlanoLacunas,
        relatorio: RelatorioExecucao,
        licoes_promovidas: list[str],
    ) -> PostMortemProducao:
        self.turn_history.append((CrewRole.PRODUTOR, f"post_mortem:{manifest.job_id}"))
        raw = self.vlm.infer_structured(
            role=CrewRole.PRODUTOR,
            system_prompt=ROLE_SYSTEM_PROMPTS[CrewRole.PRODUTOR],
            payload={
                "task": "post_mortem",
                "job_id": manifest.job_id,
                "takes_em_dlq": relatorio.takes_em_dlq,
                "licoes_promovidas": licoes_promovidas,
            },
        )
        return PostMortemProducao(
            job_id=manifest.job_id,
            nivel_completude_entrada=plano_lacunas.nivel_completude,
            resumo_aprendizados=list(raw.get("resumo_aprendizados", [])),
            licoes_promovidas_studio_brain=licoes_promovidas,
            gargalos_detectados=list(raw.get("gargalos_detectados", [])),
            recomendacoes_proximo_episodio_muse=list(raw.get("recomendacoes_proximo_episodio_muse", [])),
        )
