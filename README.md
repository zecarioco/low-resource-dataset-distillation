# Destilação de Conjuntos de Dados para Treinamento de Redes Neurais em Cenários de Baixo Recurso Computacional

**Uma Análise Empírica de Compressão, Transferibilidade e Custo Espaço-Temporal**

Monografia de Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação — FAETI / Universidade Federal de Rondônia, UNIR, Porto Velho, 2026).

- **Autor:** José Estevão Marques Rocha
- **Orientador:** Prof. Lucas Marques da Cunha

---

## Visão Geral

Este repositório reúne a **monografia em LaTeX (`abnTeX2`)** e o **_pipeline_ experimental completo em PyTorch** desenvolvidos para avaliar empiricamente técnicas de **Destilação de Conjuntos de Dados (*Dataset Distillation / Condensation*)** sob restrição real de *hardware* de consumo (**GPU única NVIDIA GeForce RTX 4050 Laptop com 6 GB de VRAM e 60 W de TDP**).

A pesquisa responde a três perguntas centrais sobre o *dataset* **CIFAR-10**:
1. **PQ1 (Compressão vs. Acurácia e Custo):** qual o *trade-off* entre compressão extrema (`IPC ∈ {1, 10, 50, 100}`), acurácia Top-1, tempo de síntese/treinamento e pico de VRAM no método de **Emparelhamento de Gradientes (DC)** frente à seleção aleatória (*Random*), *coreset* (*Herding*) e conjunto completo (*Whole Dataset*)?
2. **PQ2 (Transferência entre Arquiteturas):** conjuntos destilados usando `ConvNet-3` generalizam para arquiteturas mais profundas (`VGG-11` e `ResNet-18`, todas com `InstanceNorm`)?
3. **PQ3 (Viabilidade em 6 GB de VRAM — DC vs. MTT):** quais os limites práticos de memória, tempo *offline* e disco do **Emparelhamento de Trajetórias (MTT)** frente ao **DC** em uma GPU de 6 GB?

---

## Estrutura do Repositório

```text
.
├── CITATION.cff          # Metadados de citação e referências estruturadas (CFF 1.2.0)
├── README.md
├── monografia/           # Texto completo da monografia em LaTeX (template abnTeX2 FAETI/UNIR)
│   ├── utfpr-tcc.tex     # Arquivo principal de compilação
│   ├── estrutura/        # Capítulos pré-textuais, textuais e pós-textuais
│   ├── dados/            # Figuras, quadros, tabelas e algoritmos
│   └── base-referencias.bib
└── experimentos/         # Pipeline reprodutível em Python + PyTorch (gerenciado via uv)
    ├── pyproject.toml    # Dependências fixadas
    ├── uv.lock
    ├── src/
    │   ├── data.py           # Carregamento e normalização do CIFAR-10
    │   ├── models.py         # ConvNet-3, ResNet-18 e VGG-11 (InstanceNorm / GroupNorm)
    │   ├── losses.py         # Distância de cosseno por nó de saída (Eq. 2 de Zhao et al.)
    │   ├── baselines.py      # Seleção Aleatória e Herding (coreset)
    │   ├── synthesize_dc.py  # Algoritmo 1 (DC) com checkpoint resumível atômico
    │   ├── evaluate.py       # Protocolo 3×10 seeds com telemetria de tempo e pico de VRAM
    │   ├── stress_mtt.py     # Teste de estresse de VRAM/OOM e custo offline de experts (MTT)
    │   ├── analyze.py        # Mann-Whitney U, Wilcoxon, Cliff's Delta e figuras 300 DPI
    │   └── utils.py          # Determinismo, medição CUDA e grades visuais
    ├── scripts/
    │   ├── check_env.py      # Verificação do ambiente PyTorch/CUDA
    │   └── run_phase3.py     # Orquestrador resumível dos Blocos 1, 2, 3 e Fase 4
    └── results/              # CSVs consolidados, conjuntos destilados (.pt), grades e figuras
```

---

## Reprodução dos Experimentos

### 1. Ambiente Python (`uv`)
```bash
cd experimentos
uv sync
.venv/bin/python scripts/check_env.py
```

### 2. Execução do *Pipeline* Completo (`--profile full`: `K = 1000`, `batch_real = 256`)
```bash
cd experimentos
# Execução completa resumível (Blocos 1, 2 e 3 + análise estatística e gráficos)
.venv/bin/python scripts/run_phase3.py --profile full

# Exemplo: rodar apenas um IPC específico (ex.: IPC=10)
.venv/bin/python scripts/run_phase3.py --profile full --ipcs 10
```

### 3. Monografia (PDF e Compilação LaTeX)
- **Download da última versão compilada:** [DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf (Release `latest`)](https://github.com/zecarioco/low-resource-dataset-distillation/releases/latest/download/DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf) — atualizado automaticamente via GitHub Actions a cada alteração em `monografia/`.

Para compilar localmente:
```bash
cd monografia
latexmk -pdf utfpr-tcc.tex
```

---

## Referências e Implementações Oficiais

Este repositório contém uma **reimplementação independente em PyTorch moderno** dos algoritmos avaliados, adaptada com medição rigorosa de VRAM/tempo e *checkpoints* resumíveis para GPUs de 6 GB. Os métodos avaliados baseiam-se diretamente nos trabalhos e repositórios oficiais abaixo:

- **Dataset Condensation with Gradient Matching (DC):**
  Bo Zhao, Konda Reddy Mopuri e Hakan Bilen (ICLR 2021).
  Artigo: [arXiv:2006.05929](https://arxiv.org/abs/2006.05929) | Repositório oficial: [`VICO-UoE/DatasetCondensation`](https://github.com/VICO-UoE/DatasetCondensation)
- **Dataset Distillation by Matching Training Trajectories (MTT):**
  George Cazenavette, Tongzhou Wang, Antonio Torralba, Alexei A. Efros e Jun-Yan Zhu (CVPR 2022).
  Artigo: [arXiv:2203.11932](https://arxiv.org/abs/2203.11932) | Repositório oficial: [`GeorgeCazenavette/mtt-distillation`](https://github.com/GeorgeCazenavette/mtt-distillation)
- **Dataset Distillation (DD — Formulação Original):**
  Tongzhou Wang, Jun-Yan Zhu, Antonio Torralba e Alexei A. Efros (2018).
  Artigo: [arXiv:1811.10959](https://arxiv.org/abs/1811.10959) | Repositório oficial: [`SsnL/dataset-distillation`](https://github.com/SsnL/dataset-distillation)
- **Soft-Label Dataset Distillation (SLDD):**
  Ilia Sucholutsky e Matthias Schonlau (IJCNN 2021).
  Artigo: [arXiv:1910.02551](https://arxiv.org/abs/1910.02551)

---

## Licença

Código-fonte sob licença **[MIT](LICENSE)**. Texto da monografia sob **CC BY-SA 4.0**.
