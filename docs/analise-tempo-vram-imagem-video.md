# Análise tempo/VRAM imagem x vídeo — 16/12/2026
Nada mudado, zero GPU gasto nesta análise.

## Números reais nossos
- Flux imagem: 157s no ComfyUI (135s carga + 22s/4 steps); kernel API completo 325s.
- Flux GGUF 8,26GB + T5 fp8 4,89GB + CLIP/VAE ~0,58GB = ~13,7GB em disco; residentes disputam T4 16GB.
- Wan2.2 A14B GGUF Q4: experts 8,75+8,75GB, encoder 6,74GB, VAE 0,25GB; pico medido antes ~13,2GB VRAM sozinho.
- Pedido Muse1: kernel completou 316s para quadro; relato 60-90min para vídeo 10s não tem log de steps/resolução/frames aqui, então não dá para atribuir 100% a uma causa.

## Hipótese do Rondinele: certa no desenho
Imagem+vídeo residentes na mesma placa somam >16GB com ativações/latentes. Resultado: offload para RAM, recarregamentos repetidos via PCIe, fragmentação e possível thrashing. Isso pode transformar minutos em dezenas de minutos, principalmente alternando experts high/low do Wan.
Descarregar não deleta: pesos continuam baixados no Kaggle; só saem da VRAM. Recarregar já baixado custa leitura+transferência+inicialização: nossa carga Flux mediu ~135s na primeira vez; recargas seguintes tendem a ser menores com cache, mas ainda dezenas de segundos por troca. Trocar uma vez por onda é barato perto de offload a cada step.

## Outras causas prováveis do 60-90min
Wan A14B em T4 é pesado: 10s a 16fps = 161 frames; resolução, steps, CFG, dois experts e VAE decode dominam. Sem log, também podem ter pesado instalação/setup, cópia de pesos, retries e fila. Comparação: imagem 4 steps levou 22s de difusão; vídeo são dezenas de steps sobre latente temporal, outra ordem de grandeza.

## Desenho sequencial (já é a arquitetura Carbon)
1. Onda imagem cuda:0: carrega Flux, gera todos keyframes, salva, descarrega (del, gc, empty_cache, IPC collect), confere VRAM livre.
2. Onda correção/QC leve, descarrega.
3. Onda vídeo cuda:0: carrega Wan high, roda trecho, troca low uma vez, VAE decode, descarrega.
4. VLM/QC na cuda:1 ou API externa, nunca disputando cuda:0.
5. Agrupar por modelo: todos keyframes antes de qualquer vídeo; nada de alternar imagem-vídeo-imagem.
6. Telemetria por onda: t carga, t steps, pico VRAM, offload bytes, resolução/frames/steps. Sem isso, tempo vira chute.

## Veredito
Implementar descarregamento sequencial é correto e barato; provavelmente corta a parte de thrashing, mas não promete vídeo 10s rápido em T4: o custo base do Wan continua. Primeiro teste deve medir mesmo pedido com telemetria, antes/depois.
