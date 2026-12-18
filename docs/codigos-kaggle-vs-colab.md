# Códigos Kaggle x Colab — são os mesmos para montar no Colab?

Conferência somente leitura do Smurf, a pedido do Rondinele (15/12 22h26), enquanto o teste Flux/Tuto carrega no Kaggle. Zero Colab/GPU/API gastos. Progresso: 100%.

Base conferida: `fabrica-integrada/` (Carbon + roteador Groq→Gemma4→local, 48/48 testes mock, teste real 2/2), arquitetura mestre, relatório de testes/modelos e o que mudou na pasta (estudo Colab Wan2.2 vs LTX-2.5 21h11 + correção do Pedro 21h22: Colab 200 créditos/mês, A100, sem quantizar).

## Resposta curta

**O cérebro é o mesmo; a "tomada" muda.** Cerca de 80% do código reaproveita direto (contratos, fila, memória, roteador, montagem). O que muda é a camada de runtime: 1 GPU em vez de 2, pesos no Drive/disco local em vez de datasets Kaggle, secrets do Colab em vez de Kaggle Secrets, e o motor de vídeo bf16 (Wan completo) em vez de GGUF Q4. Não é reescrever a Fábrica: é um adapter Colab + perfil de runtime.

## O que é igual / reaproveita direto

| Peça | Por quê reaproveita |
|---|---|
| `schemas.py` (contratos, máquina de estados, registry) | Python puro/Pydantic, sem path de Kaggle exceto defaults do registry |
| `llm_router.py` + `router_crew_adapter.py` | Stdlib-only, chaves por env; Groq/Gemma são APIs externas, iguais nos dois |
| `gap_analyzer.py`, `memory_manager.py` | Lógica/checkpoint/watchdog, sem GPU |
| `drive_bus.py` (fila/memória no Drive) | Drive já é a fonte única nos dois; service account igual |
| `stages/stage_assembly.py` (FFmpeg) e `stage_tts_clock.py` | FFmpeg existe no Colab; relógio do áudio é lógica |
| Testes (48) | Mock, rodam em qualquer Python 3.12+ |
| Modo A batch (acorda → roda → desliga) | Conceito igual; muda quem acorda (Kaggle API x Colab API/MCP) |

## O que muda (adapter Colab)

1. **GPU única**: código exige `cuda:1` para o VLM (`internal_crew.py` levanta erro sem 2ª GPU) e registry fixa `cuda:0/cuda:1`. No Colab A100 é 1 placa: cérebro já saiu para API (roteador), então VLM local vira sequencial (carrega, julga, descarrega) ou só API. Gerador usa `cuda:0` sozinho, com mais VRAM.
2. **Paths**: defaults `/kaggle/input/video-factory-weights|wheels` (`schemas.py`) viram `/content/...` (disco local rápido) com Drive montado só para fila/checkpoint/resultado. Pesos grandes NÃO rodam direto do Drive montado (lento).
3. **Persistência**: Kaggle = datasets privados montados instantâneos (zero redownload). Colab = sem dataset equivalente: pesos ou ficam no Drive (consome armazenamento da conta, cópia lenta a cada sessão) ou baixam do HF a cada sessão (Wan bf16 ~57 GB experts + encoder: tempo de download come crédito). Estratégia: preparar tudo antes, ligar A100, lote, salvar, desligar.
4. **Secrets**: `get_secret()` lê env ou `kaggle_secrets.UserSecretsClient`. No Colab: `google.colab.userdata` ou env injetada via API/MCP. Mesmos nomes (`GROQ_API_KEY`, `GEMINI_API_KEY`, service account), outra gaveta. Rondinele cola, ninguém vê.
5. **Motor de vídeo**: Kaggle T4 = Wan2.2 GGUF Q4_K_S (já baixado, 24,49 GB). Colab A100 sem quantizar = Wan2.2 bf16 completo (~57 GB experts; 720p pico ~59,7 GB segundo estudo da pasta): cabe na A100 80 GB, risco OOM na 40 GB (parar e decidir fp8/offload). LTX-2.5 (22B, mín. ~32 GB, licença com teto de receita) segue rebaixado; Wan é o padrão nos dois.
6. **Wheels**: os 2,59 GB gerados no Kaggle são para o Python/CUDA de lá (3.13). Colab tem outra imagem: gerar wheels lá ou pip install direto (internet liberada); não reaproveitar o dataset de wheels cegamente.
7. **Acordar pela API**: Kaggle = `kaggle kernels push` com token por agente. Colab = API/MCP oficial (`colaboratory.googleapis.com/mcp`, create/delete runtime, execute_code), exige projeto Google Cloud + OAuth. Modo B (FastAPI+cloudflared) é arriscado no Colab (túnel/web UI podem ser encerrados); batch é o caminho.
8. **Créditos**: Kaggle 30 h/semana grátis previsível. Colab 200 créditos/mês: registrar saldo antes/depois de cada lote; sessão esquecida ligada queima crédito (regra do Rondinele: terminou, desconecta).

## Alterações mínimas (lista)

1. `RuntimeProfile` (kaggle_2xt4 | colab_a100_80_bf16 | colab_a100_40_bloqueado_bf16) injetando devices, paths e motor.
2. `get_secret()` ganhar backend Colab (`google.colab.userdata`) mantendo env primeiro.
3. VLM local sem exigir `cuda:1`: device configurável + modo sequencial com descarga de VRAM.
4. Manifesto de pesos comum (repo/arquivo/tamanho/SHA/licença) com dois conjuntos: GGUF Q4 (Kaggle) e bf16 (Colab), download seletivo por perfil.
5. Entrypoint Colab fino (monta Drive, copia pesos p/ `/content`, roda o mesmo pipeline, salva resultado, desliga) reusando `kaggle_entrypoint.py` como núcleo.
6. Requirements Colab próprio, gerado/testado na imagem do Colab.

## Riscos

- A100 40 GB com Wan bf16 = OOM no meio do lote e crédito queimado; confirmar VRAM real antes de baixar 57 GB.
- Download/cópia de pesos a cada sessão pode custar mais crédito que a geração; lote grande por sessão.
- Drive da conta tem limite de armazenamento; 57 GB de pesos + resultados podem estourar (conta de envio já teve armazenamento cheio).
- Adapters pesados ainda são TODO nos dois lados: código igual não significa geração pronta; Flux no Kaggle é a primeira prova real.
- Ordem vigente do Rondinele: Kaggle rodando primeiro, Colab depois. Adapter Colab é preparação, não troca de casa.
