# Experimentos — Destilação de Datasets em Cenários de Baixo Recurso Computacional

Repositório experimental do TCC 2 (FAETI/UNIR — José Estevão Marques Rocha).

## Estrutura do Projeto

```text
experimentos/
├── pyproject.toml          # Dependências gerenciadas via uv
├── scripts/
│   └── check_env.py        # Verificação de PyTorch, CUDA e VRAM na RTX 4050
├── src/
│   ├── utils.py            # Sementes determinísticas, medição de VRAM/tempo e logs CSV
│   ├── data.py             # CIFAR-10 com padronização RGB (média/desvio padrão do treino)
│   ├── models.py           # ConvNet-3 (Zhao et al.), ResNet-18 (32x32) e VGG-11 (InstanceNorm)
│   ├── losses.py           # Distância de emparelhamento de gradientes Eq. 10 (Zhao et al.)
│   ├── baselines.py        # Seleção Aleatória (Random) e Coreset Herding
│   ├── synthesize_dc.py    # Algoritmo 1: Dataset Condensation com Gradient Matching (DC)
│   ├── evaluate.py         # Treinamento do zero + Acurácia Top-1, F1-Macro, Matriz de Confusão
│   └── stress_mtt.py       # Bloco 3: Teste de estresse do MTT (experts + unrolling em 6 GB)
├── data/                   # CIFAR-10 (baixado automaticamente; ignorado no Git)
└── results/                # Logs CSV, conjuntos destilados (.pt) e figuras
```

## Setup Rápido

```bash
uv sync
uv run python scripts/check_env.py
```
