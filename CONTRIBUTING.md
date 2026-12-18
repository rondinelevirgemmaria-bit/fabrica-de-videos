# Contribuindo

- Rode `python -m pytest -q` e `ruff check src tests` antes de abrir PR.
- Nenhum segredo no código: credencial só via Kaggle Secrets / ambiente / cofre.
- Mudança no pipeline precisa dizer o que foi medido (tempo, VRAM, qualidade), não só o que foi imaginado.
- Mock provado não é vídeo real: rotule o estado (provado / mock / falta ligar).
