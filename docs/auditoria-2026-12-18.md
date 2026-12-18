# Auditoria de código — 18/12/2026

Auditoria do projeto inteiro antes da publicação: 44 arquivos Python,
cerca de 26 mil linhas, 29 arquivos únicos e 15 duplicados idênticos
entre `fabrica/` e `fila-motor/`. Revisão assistida por modelo
(NVIDIA Nemotron-3-Ultra-550B) com checklist de auditoria sênior e
conferência humana das conclusões.

## Diagnóstico

- Risco geral: nível 2, com pontos de nível 3 em persistência/lock,
  roteador de modelos (quota, segredos, checkpoint) e barramento de estado.
- `compileall` OK. Testes de estresse do motor: 3 testes OK.
  pytest/ruff/mypy rodam no CI; não afirmamos resultado local sem executar.

## Achados principais

1. **Duplicação** entre `fabrica/` e `fila-motor/` é a maior dívida técnica.
2. **`llm_router.py`** tem mais de 4 mil linhas e precisa ser quebrado por
   responsabilidade (quota, checkpoint, provedores, compliance).
3. **Tratamento de erro**: dezenas de `except Exception`, alguns silenciosos.
   Falha precisa ser alta e específica, nunca devolver dado plausível para lixo.
4. **Mock/TODO no caminho principal** deve sair; mock só em teste.
5. **Pontos fortes**: validar antes de gastar GPU, frames múltiplo de 4+1,
   checkpoint por parte, fila única com um motor por vez, idempotência e
   nomes do domínio em português — regras nascidas de erro real medido.

## Correção aplicada e provada

- `src/fabrica_videos/engine.py`: `frames < 1` agora é rejeitado
  (antes `-3` passava, porque `-3 % 4 == 1` em Python).
- `tests/test_stress_engine.py`: volume de 10 mil tarefas, dado sujo falha
  alto sem gastar GPU e falha de rede propaga. Só biblioteca padrão.

## Roteiro de afinação

1. Cortar a duplicação: uma árvore só, o resto vira import.
2. Quebrar o roteador por responsabilidade.
3. Tirar mock/TODO do caminho principal.
4. Zerar `except Exception` silencioso.
5. Bancada de 1 parte aprovada antes de qualquer render completo.
