# Destilação de Conjuntos de Dados para Redes Neurais em Baixo Recurso

**Uma Análise Empírica**

Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação — FAETI / Universidade Federal de Rondônia, UNIR, Porto Velho, 2026).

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
├── CITATION.cff              # Metadados de citação e referências estruturadas (CFF 1.2.0)
├── LICENSE                   # Licença MIT do código-fonte
├── README.md
├── tcc                       # CLI de controle dos experimentos (start, pause, stts, audit, log)
├── monografia/               # Texto completo do TCC em LaTeX (template abnTeX2 FAETI/UNIR)
│   ├── utfpr-tcc.tex         # Arquivo principal de compilação
│   ├── gerar_figuras.py      # Geração das 7 figuras vetoriais (PDF 300 DPI) a partir dos CSVs
│   ├── estrutura/            # Capítulos pré-textuais, textuais e pós-textuais
│   ├── dados/                # Figuras vetoriais, quadros e tabelas ABNT
│   └── base-referencias.bib
└── experimentos/             # Pipeline reprodutível em Python + PyTorch (gerenciado via uv)
    ├── pyproject.toml        # Dependências fixadas
    ├── uv.lock
    ├── src/
    │   ├── data.py           # Carregamento e normalização do CIFAR-10
    │   ├── models.py         # ConvNet-3, VGG-11 e ResNet-18 (InstanceNorm2d)
    │   ├── losses.py         # Distância de cosseno por nó de saída (Eq. 2 de Zhao et al.)
    │   ├── baselines.py      # Seleção Aleatória e Herding (coreset)
    │   ├── synthesize_dc.py  # Algoritmo 1 (DC) com checkpoint resumível atômico
    │   ├── evaluate.py       # Protocolo 3×10 seeds com telemetria de tempo e pico de VRAM
    │   ├── stress_mtt.py     # Teste de estresse de VRAM/OOM e custo offline de experts (MTT)
    │   ├── analyze.py        # Mann-Whitney U, Wilcoxon, Cliff's Delta e figuras auxiliares
    │   ├── control.py        # Pausa limpa via SIGTERM / arquivo de sinalização
    │   └── utils.py          # Determinismo, medição CUDA e grades visuais
    ├── scripts/
    │   ├── check_env.py      # Verificação do ambiente PyTorch/CUDA
    │   ├── run_phase3.py     # Orquestrador resumível dos Blocos 1, 2 e 3 (--auto-push)
    │   └── tcc_manager.py    # Backend do CLI ./tcc (status, ETA, pausa e auditoria)
    └── results/              # CSVs consolidados, conjuntos destilados (.pt), matrizes e figuras
```

---

## Resumo dos Resultados (CIFAR-10, GPU de 6 GB)

Todos os experimentos utilizam o perfil completo (`K = 1000`, `batch_real = 256`, $N = 30$ execuções por cenário). O nível `IPC = 100` está em execução.

| Cenário (`ConvNet-3` nativa) | Seleção Aleatória | *Herding* (*Coreset*) | **DC (Gradientes)** | VRAM Treino (DC) | *Speedup* vs. Completo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IPC 1** (0,02% dos dados) | 15,52 ± 1,44% | 21,10 ± 0,97% | **27,98 ± 0,56%** | 25,6 MB | 1.359× |
| **IPC 10** (0,20% dos dados) | 26,52 ± 0,64% | 34,26 ± 0,85% | **44,49 ± 0,56%** | 204,9 MB | 170× |
| **IPC 50** (1,00% dos dados) | 43,98 ± 0,49% | 48,90 ± 0,57% | **53,76 ± 0,51%** | 518,9 MB | 33,6× |
| **IPC 100** (2,00% dos dados) | *em curso* | *em curso* | *em curso* | — | — |
| **Conjunto Completo** (50k) | — | — | **81,25 ± 0,04%** | 518,9 MB | 1,0× |

- **Significância estatística:** todas as 18 comparações pareadas em `IPC ∈ {1, 10, 50}` são significativas ($\alpha = 0{,}01$; na `ConvNet-3`, $p = 3{,}0 \times 10^{-11}$ e Delta de Cliff $= +1{,}000$).
- **Transferência entre arquiteturas (PQ2):** em `IPC 50`, o DC cai abaixo do *Herding* na `VGG-11` (`29,11%` vs. `31,45%`) e na `ResNet-18` (`20,21%` vs. `26,80%`).
- **Estresse de 6 GB — MTT vs. DC (PQ3):** o MTT exigiu **17,65 horas de GPU** e **12,20 GB em disco** para pré-computar 200 trajetórias de especialistas e sofreu **CUDA OOM em 15 de 24 cenários**, enquanto o DC operou abaixo de **1,85 GB de VRAM** sem disco auxiliar.

---

## Reprodução dos Experimentos

### 1. Ambiente Python (`uv`)
```bash
cd experimentos
uv sync
.venv/bin/python scripts/check_env.py
```

### 2. Execução do *Pipeline* Completo (`--profile full`: `K = 1000`, `batch_real = 256`)

A execução pode ser gerenciada em segundo plano pelo CLI `./tcc` (com *checkpoints* atômicos, pausa limpa e telemetria de GPU/CPU/ETA) ou diretamente pelo orquestrador:

```bash
# Via CLI de gerenciamento (na raiz do repositório)
./tcc start                # Inicia ou retoma a execução com checkpoints automáticos
./tcc stts                 # Exibe telemetria de hardware, progresso por IPC e ETA
./tcc pause                # Pausa limpa salvando o checkpoint da iteração atual
./tcc audit                # Audita integridade dos CSVs (NaNs, duplicatas e cobertura)

# Ou diretamente via Python (em experimentos/)
cd experimentos
.venv/bin/python scripts/run_phase3.py --profile full
.venv/bin/python scripts/run_phase3.py --profile full --ipcs 10
```

### 3. Figuras e Monografia (PDF e Compilação LaTeX)
- **Download da última versão compilada:** [DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf (Release `latest`)](https://github.com/zecarioco/low-resource-dataset-distillation/releases/latest/download/DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf) — atualizado automaticamente via GitHub Actions a cada alteração em `monografia/`.

Para regerar as figuras vetoriais a partir dos CSVs e compilar localmente:
```bash
experimentos/.venv/bin/python monografia/gerar_figuras.py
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
