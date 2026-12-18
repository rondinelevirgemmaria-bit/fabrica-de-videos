# Fábrica de Vídeos

Projeto pessoal de **Rondinele da Silva Haddad**: uma fábrica autônoma de vídeo que roda em GPU gratuita do **Kaggle** (2× NVIDIA T4, 16 GB cada), acionada **pela API, sem abrir o navegador**. O agente principal prepara o pedido, a máquina acorda, processa, devolve o arquivo e desliga — sem gastar GPU quando ninguém chama.

> Estado honesto: fila, roteador de modelos e testes estão provados; o motor real de imagem/vídeo roda em kernels separados (Flux/Wan) e a integração completa em um único pacote ainda está em evolução. Mock provado não é vídeo real — este README separa o que está provado do que falta.

## Como funciona

```
Agente principal (prepara roteiro + imagens-base + payload JSON)
        │  Kaggle API: kernels push (kernel-metadata.json + kernel.py)
        ▼
Kaggle acorda (GPU T4 x2, internet on, kernel privado)
        │  1. Fila única: um motor por vez, dono em cada pedido, dedup por hash
        │  2. Keyframes: FLUX.1-schnell (GGUF) img2img a partir da imagem-base
        │  3. QC da imagem (identidade/personagem) antes de animar
        │  4. Vídeo: Wan2.2 I2V A14B (GGUF) anima cada parte (frames = múltiplo de 4 + 1)
        │  5. Montagem FFmpeg + checkpoint por parte
        ▼
Agente baixa a saída pela API (kernels output), confere e apresenta
```

### Chamadas pela API (o jeito que chamamos)

1. **Enviar o trabalho** — `POST /kernels/push` com `kernel-metadata.json` (`id`, `enable_gpu: true`, `enable_internet: true`, `is_private: true`) e o código do kernel. O payload da tarefa (roteiro, prompts, imagem-base em base64) vai dentro do próprio kernel ou como dataset privado.
2. **Acompanhar** — `GET /kernels/status/<usuario>/<slug>`: a API só diz rodando/concluído/erro; progresso interno exige checkpoint gravado pelo próprio kernel (lição aprendida: porcentagem por tempo é estimativa, não medição).
3. **Baixar o resultado** — `GET /kernels/output/<usuario>/<slug>`: baixa MP4/PNG/logs da pasta de saída.
4. **Segredos** — nunca no código: Kaggle Secrets (`UserSecretsClient`) dentro do kernel e cofre seguro fora dele. Este repositório não contém nenhuma chave, token ou senha — só nomes de variáveis e mocks de teste.

Exemplo de metadados em [`examples/kernel-metadata.example.json`](examples/kernel-metadata.example.json) e de payload em [`examples/payload.example.json`](examples/payload.example.json).

## O que roda lá dentro

| Peça | Modelo/ferramenta | Papel |
|---|---|---|
| Keyframes | FLUX.1-schnell GGUF Q5_K_S + T5/CLIP (ComfyUI-GGUF) | img2img copiando a imagem-base oficial — identidade vem da âncora, não de prompt+seed |
| Vídeo | Wan2.2 I2V A14B GGUF (high+low experts) | anima cada parte; prompt descreve movimento/emoção/câmera |
| QC | Qwen2.5-VL + OpenCV (desenho) | conferir personagem antes de gastar GPU animando |
| Cérebro texto | Groq → Gemma 4 → modelo local (roteador) | roteiro, auditoria, memória; um modelo fixo por tarefa, sem rodízio de chaves |
| Voz | Qwen3-TTS / ZONOS3-Mini / Kokoro (licença comercial) | narração pt-BR em teste A/B |
| Fila | `fila-motor/job_queue.py` + `engine_manager.py` | um motor por vez, dono do pedido, dedup, retomada |

Pesos dos modelos **não** estão neste repositório: são baixados em kernels de CPU e guardados como versões/datasets privados do Kaggle (Flux ~13,7 GB, Wan ~24,5 GB, vozes ~20 GB), para não baixar de novo a cada execução.

## Lições de engenharia (medidas, não teoria)

- **VRAM**: Flux (~13,7 GB) e Wan (pico ~13,2 GB) não cabem residentes juntos numa T4 de 16 GB. Sequência certa: keyframes → descarregar Flux → QC → carregar Wan uma vez → animar → descarregar. Descarregar não deleta; o peso continua baixado. Detalhe em [`docs/analise-tempo-vram-imagem-video.md`](docs/analise-tempo-vram-imagem-video.md).
- **Qualidade**: render real de 5 partes levou 5h11 para 20,31 s e saiu deformado (poucos steps sem LoRA destilada, prompt sobrecarregado, sem QC). Regra que ficou: **nenhum render de 5 partes antes de bancada de 1 parte aprovada**.
- **Identidade**: personagem consistente vem de copiar a base oficial (img2img) e aprovar folha de contato antes de animar; txt2img acerta a cena e troca o personagem.
- **Observabilidade primeiro**: checkpoint por parte e log de etapa antes de otimizar velocidade.
- **Kaggle × Colab**: o cérebro reaproveita ~80%; muda o soquete (GPU, caminhos, segredos, como acorda). Comparação em [`docs/codigos-kaggle-vs-colab.md`](docs/codigos-kaggle-vs-colab.md).
- **Fila**: desenho completo em [`docs/sistema-fila-motor.md`](docs/sistema-fila-motor.md).

## Estrutura

```
src/          motor tipado (fabrica_videos.engine) com as regras validadas
tests/        testes do motor, incluindo estresse só com biblioteca padrão
fabrica/      pacote integrado: entrypoint Kaggle, roteador LLM, schemas, stages, testes
fila-motor/   fila única do motor (job_queue, engine_manager, image_qc) + testes
docs/         análises de VRAM/tempo, fila, Kaggle×Colab e auditoria de código
examples/     kernel-metadata e payload de exemplo (sem segredos)
```

## Testes

```bash
cd fabrica && python3 -m pytest tests/ -q   # mocks, zero rede, zero GPU
cd ../fila-motor && python3 -m pytest tests/ -q
```

Resultados medidos no desenvolvimento: pacote integrado 48/48 testes mock + teste real de roteador 2/2; fila 29/29 dentro do Kaggle (CPU, zero GPU).

Auditoria de código do projeto inteiro (achados, dívida conhecida e roteiro
de afinação) em [`docs/auditoria-2026-12-18.md`](docs/auditoria-2026-12-18.md).

## Licenças

- Código deste repositório: MIT (ver `LICENSE`).
- FLUX.1-schnell: Apache-2.0. Wan2.2: Apache-2.0. Quantizações GGUF são trabalho da comunidade — confira a licença do quantizador antes de uso comercial.
- Nenhum peso de modelo é redistribuído aqui.

## Segurança

- Nenhuma chave/token/senha neste repositório (auditado antes de publicar; valores de teste são mocks).
- Segredos só via Kaggle Secrets / variáveis de ambiente / cofre seguro.
- Kernels privados; um token por agente; nada de pooling de limites entre contas.
