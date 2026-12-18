# Fábrica Autônoma de Vídeo (Meta Muse + Google Drive + Kaggle Dual-GPU T4 ×2)

Implementação completa em **Python 3.11+** da especificação em `arquitetura-mestre.txt`, unificando:
- **Áudio como Relógio Mestre** (síntese e normalização `-14 LUFS` na Onda 1 + cálculo matemático exato de sub-takes e frames na Onda 2).
- **Barramento Resiliente no Google Drive** (fila, memória em 3 camadas, checkpoints por take/cena, escrita atômica com `.bak` + auto-recuperação, trava `session_lock.json` com heartbeat e hidratação **Lazy Pull**).
- **Isolamento Dual-GPU (`2× T4`)**: `cuda:0` executa 1 único motor gerador pesado por onda com descarga explícita de VRAM (`Cuda0VRAMGuard`); `cuda:1` hospeda 1 único VLM 4-bit residente operando 4 agentes por *Role-Switching* (`ProdutorDeLinha`, `SupervisorDeContinuidade`, `DiretorTecnico`, `CriticoVisual`).
- **Autonomia e Sobrevivência**: loop determinístico de retry cirúrgico e *gerar-mais* até o orçamento de tentativas, fallback íntegro para Dead-Letter Queue (`/99_ERROS/`), Watchdog preventivo de `11h15m` + `SIGTERM`/`atexit` e retomada sem refazer takes já aprovados.

---

## 1. Mapa dos Módulos

| Módulo | Responsabilidade |
| :--- | :--- |
| `schemas.py` | Contratos JSON tipados/validados (`JobManifest`, `PlanoLacunas`, `TimelinePlan`, `StudioBrain`, `JobMemory`, mensagens dos agentes, `RCALog`, `RelatorioExecucao`, `PostMortemProducao`), `ModelRegistryConfig` e `JobStateMachine`. |
| `drive_bus.py` | Cliente Drive via Service Account (`GDRIVE_SERVICE_ACCOUNT_B64`), `LocalDriveBackend` offline, escrita atômica `.bak`, trava `session_lock.json` (TTL 10 min / heartbeat 5 min) e `lazy_pull_job_context`. |
| `memory_manager.py` | Memória em 3 camadas, checkpoints atômicos por cena/take, compactação *Rolling Summary* (>15 itens → 5–8 regras + `archive_log.jsonl`), promoção para `studio_brain.json` e Watchdog de `11h15m`. |
| `gap_analyzer.py` | Triagem determinística de pedidos `COMPLETO`, `PARCIAL` ou `SO_BRIEFING`, gerando roteiro em cenas, atribuindo vozes do catálogo e agendando keyframes faltantes em `plano_lacunas.json`. |
| `internal_crew.py` | VLM residente na `cuda:1` com *Role-Switching* de custo zero e roteador 100% determinístico em Python (aprovação: `nota_media >= 7.0` e `score_fisica >= 6.0`). |
| `stages/stage_tts_clock.py` | **Onda 1** (TTS + normalização `-14 LUFS` + anti-silêncio) e **Onda 2** (Relógio Mestre WAV/`ffprobe` → `timeline_plan.json`). |
| `stages/stage_visual_video.py` | **Onda 3** (Keyframes + pausa opcional com `contact_sheet.jpg`), **Onda 4** (Vídeo + extrator do frame mais nítido por Variância de Laplaciano + loop QC + DLQ) e **Onda 5** (Lip-Sync seletivo onde `precisa_lipsync = true`). |
| `stages/stage_assembly.py` | **Onda 6** (FFmpeg com `setpts` limitado entre `0.92x` e `1.08x`, ducking `-12 dB` via `sidechaincompress`, relatórios finais e webhook único). |
| `kaggle_entrypoint.py` | Orquestrador ponta a ponta (`MODE="BATCH"`, `MODE="MOTOR_QUEUE"` e `MODE="SERVER"` autenticado via Bearer Token + túnel publicando `/00_CONTROLE/kaggle_endpoint.json`, incluindo rotas `/v1/motor/...`). |
| `job_queue.py` | **Fila única do motor** com `job_id`, `agente_dono`, `tipo` (`imagem`/`video`/`voz`), prioridade/fura-fila auditado, idempotência (`payload_hash`), lock único + heartbeat, checkpoint por etapa, output na pasta do job + aviso ao dono e DLQ sem travar a fila. |
| `engine_manager.py` | **Gerenciador 1-motor-por-vez na GPU** (`SingleGPUEngineManager`), `LocalWeightsCache` (zero download em runtime) e `SingleAdapterManager` (adapters/datasets privados um por vez). |
| `image_qc.py` | Camada mockável de **QC e correção de imagem pré-Wan** (`PreVideoQCGate`, `DefaultImageQCValidator`, `MockImageCorrector`). |
| `llm_router.py` | Roteador `Groq → Gemma 4 → Local` quota-aware com `OnDemandLocalModelAdapter` (modelo de reserva só carrega sob demanda em falha/exaustão de API e descarrega ao terminar). |
| `build_kaggle_datasets.py` | Script auxiliar dry-run para estruturar os Datasets privados `video-factory-weights` e `video-factory-wheels` (Zero Redownload). |

---

## 2. Instalação e Como Rodar os Testes Locais/Mock

O núcleo e toda a suíte de testes rodam **100% offline com a biblioteca padrão do Python 3.11+** (zero GPU, zero rede, zero segredos reais):

```bash
# Verificar versao do Python (>= 3.11)
python3 --version

# Executar toda a suite de testes locais/mock via unittest (stdlib)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Ou via pytest, caso esteja instalado no ambiente:
pytest -v
```

Para preparar localmente (em modo *dry-run*, sem publicar nada) o layout dos pacotes privados do Kaggle:

```bash
python3 build_kaggle_datasets.py --output-dir ./dist_kaggle_bundles --kaggle-user seu-usuario
```

---

## 3. Estrutura de Pastas no Google Drive

Crie uma pasta raiz no Google Drive (ex.: `Fabrica_Video_Autonoma`) e compartilhe como **Editor** com o e-mail da Service Account:

```text
Fabrica_Video_Autonoma/
├── 00_CONTROLE/
│   ├── kaggle_endpoint.json       # URL publica e status ONLINE/OFFLINE (Modo SERVER)
│   └── session_lock.json          # Trava de concorrencia com heartbeat (5 min / TTL 10 min)
├── 00_MEMORIA_STUDIO/
│   ├── studio_brain.json          # Regras permanentes provadas por modelo e presets
│   └── vozes_padrao_catalogo.json # Catalogo de vozes fallback
├── 01_FILA/{job_id}/
│   ├── job_manifest.json          # Contrato de entrada validado
│   ├── plano_lacunas.json         # Resultado da triagem automatica
│   ├── timeline_plan.json         # Plano matematico de sub-takes e frames (Relogio Mestre)
│   ├── assets/                    # Imagens base, referencias faciais, vozes e trilha
│   └── memory/
│       ├── job_memory.json        # Checkpoint incremental (+ job_memory.json.bak)
│       └── archive_log.jsonl      # Historico bruto compactado pelo Rolling Summary
├── 02_AUDIO/{job_id}/             # Falas sintetizadas e normalizadas (-14 LUFS): c01.wav...
├── 03_KEYFRAMES/{job_id}/         # Keyframes aprovados e contact_sheet.jpg
├── 04_TAKES_APROVADOS/{job_id}/   # Sub-takes aprovados (.mp4) e frames mais nitidos (_last_frame.png)
├── 05_FINAL/{job_id}/             # video_final.mp4, relatorio_execucao.json, post_mortem_producao.json
└── 99_ERROS/{job_id}/             # Dead-Letter Queue: melhor_tentativa.mp4 e rca_log.json
```

---

## 4. Como Ligar no Kaggle Depois (Zero Redownload)

1. **Empacotar Wheels e Pesos Privados** (uma única vez em máquina com rede):
   - Gere os diretórios com `python3 build_kaggle_datasets.py`.
   - Baixe as wheels compatíveis com a imagem Python/CUDA do Kaggle (`pip download -r dist_kaggle_bundles/video-factory-wheels/requirements-wheels.txt -d dist_kaggle_bundles/video-factory-wheels`).
   - Posicione os pesos quantizados nas subpastas indicadas em `weights_registry_manifest.json` e suba ambos como **Datasets Privados** (`video-factory-weights` e `video-factory-wheels`).
2. **Configurar Kaggle Secrets** (no Notebook Kaggle com acelerador **GPU T4 ×2**):
   - `GDRIVE_ROOT_FOLDER_ID`: ID da pasta raiz no Google Drive.
   - `GDRIVE_SERVICE_ACCOUNT_B64`: JSON da Service Account em Base64 (`base64 -w0 sa.json`).
   - `WORKER_API_TOKEN`: Token Bearer forte (>= 32 caracteres aleatórios) para o `MODE=SERVER`.
   - `WEBHOOK_NOTIFY_URL`: URL opcional do webhook para aviso único final/aprovação.
3. **Acionar Produção**:
   - **Modo A (`MODE=BATCH`)**: Dispare via `kaggle kernels push`; o worker processa `/01_FILA/`, grava `/05_FINAL/`, libera `session_lock.json` e encerra sozinho poupando a cota semanal de 30h.
   - **Modo B (`MODE=SERVER`)**: Inicie com `MODE=SERVER ENABLE_CLOUDFLARED=1 python3 kaggle_entrypoint.py`; a URL pública será publicada em `/00_CONTROLE/kaggle_endpoint.json` exigindo `Authorization: Bearer <WORKER_API_TOKEN>` em todas as rotas (`/v1/health`, `/v1/jobs`, `/v1/jobs/{id}/assets`, `/v1/jobs/{id}/status`, `/v1/jobs/{id}/approve`, `/v1/system/shutdown`).

---

## 5. Segurança

- **Zero segredo no código ou repositório**: credenciais são lidas exclusivamente via variáveis de ambiente ou `kaggle_secrets.UserSecretsClient`.
- **`.env.example` contém apenas placeholders** e `.gitignore` bloqueia `.env`, `*service_account*.json` e `kaggle.json`.
- **Comparação em tempo constante**: `hmac.compare_digest` protege o Bearer token contra *timing attacks*.
- **Proteção contra Path Traversal**: `normalize_drive_path` e `LocalDriveBackend` rejeitam qualquer caminho contendo `..`.

---

## 6. Fila Única do Motor, Contrato de Pedidos e Troca de Motor

### 6.1 Como um Agente Pede Imagem, Vídeo ou Voz (Contrato Simples)

Qualquer agente da equipe entra pela fila única via `POST /v1/motor/jobs` (com `Authorization: Bearer <WORKER_API_TOKEN>`) ou via `MotorJobQueue.enqueue(...)`:

```json
{
  "agente_dono": "smurf",
  "tipo": "video",
  "prioridade": 5,
  "prazo_iso": "2026-12-16T18:00:00Z",
  "pagante": false,
  "horario_agente_slot": "14:00",
  "adapter_id": null,
  "payload": {
    "prompt": "detetive noir caminhando na chuva, 35mm",
    "fps": 24,
    "duration_sec": 4.0
  }
}
```

- **Tipos aceitos (`tipo`)**: `"imagem"`, `"video"`, `"voz"`.
- **Idempotência**: o motor calcula `payload_hash` (SHA-256 canônico de `agente_dono + tipo + payload`). Reenvios do mesmo pedido retornam o `job_id` existente (`deduplicated: true`) e **nunca executam 2×**.
- **Prioridade e Fura-Fila**: ordenação por `(pagante, prioridade 1..10, prazo_iso, horario_agente_slot, ordem de chegada)`. Pedidos `pagante=true` ou urgentes registram auditoria em `fura_fila_log`.
- **Rotas da API do Motor**:
  - `POST /v1/motor/jobs` — enfileira pedido de imagem/vídeo/voz.
  - `GET /v1/motor/jobs/{job_id}/status` — consulta posição na fila, etapa atual, `%`, tempo decorrido, `output_paths` e `dlq_path`.
  - `GET /v1/motor/queue` — lista fila ordenada + estado atual do motor na GPU.
  - `POST /v1/motor/process-next` — processa o próximo job da fila (1 por vez sob lock).

### 6.2 Estados do Job na Fila Única

| Estado | Significado |
| :--- | :--- |
| `ENFILEIRADO` | Aguardando vez na fila (`posicao_fila >= 1`). |
| `RODANDO` | Em execução exclusiva sob `session_lock.json` com heartbeat (`posicao_fila = 0`). |
| `PAUSADO` | Interrompido com checkpoint atômico salvo (`/01_FILA/{job_id}/motor_checkpoint.json`); retoma da próxima etapa pendente sem refazer trabalho pronto. |
| `CONCLUIDO` | Artefatos entregues em `/01_FILA/{job_id}/output/` + `owner_notification.json` + aviso enviado ao `agente_dono`. |
| `DLQ` | Falha isolada (ex.: QC pré-Wan irrecuperável ou erro de motor) registrada em `/99_ERROS/{job_id}/motor_dlq.json` + aviso ao dono, **sem travar o próximo job da fila**. |
| `CANCELADO` | Job cancelado antes da execução. |

### 6.3 Troca de Motor (1 por Vez), Cache Local, QC Pré-Wan e Reserva Sob Demanda

1. **Um motor pesado por vez na GPU**: `SingleGPUEngineManager` garante `max_simultaneous_loaded <= 1`. Ao alternar entre `imagem`, `video` e `voz`, executa obrigatoriamente `UNLOAD(motor_atual)` → `gc.collect()` + `torch.cuda.empty_cache()` (`VRAM_CLEAR`) → `LOAD(novo_motor)`.
2. **Zero download em runtime**: `LocalWeightsCache` resolve pesos exclusivamente no diretório local montado (`allow_download=False`); tentativas de download levantam `DownloadProhibitedError` e pesos ausentes levantam `WeightsCacheMissError`.
3. **Adapters/datasets privados um por vez**: `SingleAdapterManager` desmonta o adapter anterior antes de montar o próximo, sempre a partir do cache local.
4. **QC/correção antes do Wan**: todo pedido `tipo="video"` passa por `PreVideoQCGate` antes de carregar o motor de vídeo. Imagens borradas/inválidas tentam correção automática; se continuarem reprovadas, o job vai para DLQ sem desperdiçar GPU do Wan.
5. **Modelo de reserva sob demanda (`OnDemandLocalModelAdapter`)**: no `llm_router.py`, o fallback local inicia descarregado (`is_loaded=False`), nunca carrega quando Groq/Gemma atendem a chamada, e ao ser acionado em falha/exaustão das APIs carrega sob demanda e descarrega imediatamente no `finally`.

---

## 7. Próximos Passos e Pontas Soltas (TODO Honesto)

Os adapters de produção (`ConfigurableCuda0TTSAdapter`, `ConfigurableCuda0KeyframeAdapter`, `ConfigurableCuda0VideoAdapter`, `ConfigurableCuda0LipSyncAdapter` e `ConfigurableCuda1VLMAdapter`) estão isolados com `ModelRegistryConfig` configurável e marcados com `validated_on_kaggle_t4=False`:
1. **Ligar motores reais ao `SingleGPUEngineManager`**: hoje `engine_manager.py` traz implementações mock (`MockImageEngine`, `MockVideoEngine`, `MockVoiceEngine`) para validação offline; conectar os pipelines reais (FLUX/SDXL, Wan 2.1/LTX, Chatterbox/Qwen3-TTS) apontando para `/kaggle/input/video-factory-weights/`.
2. **Conectar corretor de imagem real no `PreVideoQCGate`**: substituir `MockImageCorrector` por pipeline real de restauração/inpainting/upscale ou re-geração direcionada antes do Wan.
3. **Homologar VRAM e wheels na Tesla T4 (`TODO(T4-VALIDATION)`)**: medir pico real de VRAM (< 14.5 GB na `cuda:0` e < 6.5 GB na `cuda:1`) e fixar wheels CUDA 12.x em `video-factory-wheels`.
4. **Integração de aviso externo por agente**: hoje o aviso ao `agente_dono` grava `owner_notification.json` no Drive e dispara callback/webhook; falta mapear o canal específico de cada agente (ex.: fila/webhook/Telegram por `agente_dono`).
5. **Validar `ffmpeg`/`ffprobe` e `cloudflared` na imagem Kaggle** antes de ativar `USE_MOCK_ENGINES=0`.
