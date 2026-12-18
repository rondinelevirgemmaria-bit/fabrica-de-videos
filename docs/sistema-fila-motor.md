# Sistema de fila dentro do motor — desenho Smurf 2026-12-16
Pedido do Rondinele: varios agentes pedem; o modelo la dentro identifica de quem e cada pedido, faz por fila, uma tarefa de cada vez, devolve por fila.
## Como a engenharia esta hoje
Carbon + roteador Groq->Gemma4->local, contratos JSON, checkpoint por cena, modelos salvos em notebooks Kaggle, pedido via kernel push API, maquina acorda/processa/desliga. Falta a fila unica com dono.
## Fila proposta
1. Cada pedido entra com job_id unico + agente dono + tipo (imagem/video/voz) + prioridade/prazo + hash do payload (idempotencia: mesmo pedido nao roda 2x).
2. Fila no Drive 01_FILA (manifest JSON por job) ou tabela simples; lock unico do motor: so um job por vez na placa.
3. Motor pega o primeiro da fila, marca rodando com heartbeat, executa em ondas sequenciais descarregando VRAM, checkpoint por etapa.
4. Terminou: output na pasta do job + aviso ao dono, marca concluido, pega o proximo. Falhou: DLQ com erro, nao trava a fila.
5. Horarios dos agentes viram prioridade suave; prazo/pagante fura com registro.
6. Status por job_id via API/arquivo: posicao na fila, % , etapa, tempo.
