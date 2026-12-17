# Destilação de Conjuntos de Dados para Redes Neurais em Baixo Recurso: Uma Análise Empírica

Trabalho de Conclusão de Curso (Bacharelado em Ciência da Computação — FAETI / Universidade Federal de Rondônia, UNIR, Porto Velho, 2026).

Autor: José Estevão Marques Rocha  
Orientador: Prof. Dr. Lucas Marques da Cunha

## Visão geral

Este repositório reúne o texto do TCC em LaTeX (`abnTeX2`) e o código experimental em PyTorch usados para avaliar técnicas de Destilação de Conjuntos de Dados (*Dataset Distillation / Condensation*) em uma única GPU de consumo (NVIDIA GeForce RTX 4050 Laptop, 6 GB de VRAM, 60 W de TDP).

Os experimentos no CIFAR-10 investigam três perguntas:

1. **PQ1 (Compressão vs. acurácia e custo):** qual o compromisso entre compressão (`IPC ∈ {1, 10, 50, 100}`), acurácia Top-1, tempo de síntese/treino e pico de VRAM no Emparelhamento de Gradientes (DC) em comparação com seleção aleatória, *Herding* (*coreset*) e conjunto completo?
2. **PQ2 (Transferência entre arquiteturas):** conjuntos destilados com `ConvNet-3` generalizam para arquiteturas mais profundas (`VGG-11` e `ResNet-18`, todas com `InstanceNorm2d`)?
3. **PQ3 (Viabilidade em 6 GB de VRAM):** quais os limites de memória, tempo *offline* e disco do Emparelhamento de Trajetórias (MTT) frente ao DC em uma placa de 6 GB?

## Estrutura do repositório

```text
.
├── CITATION.cff              # Metadados de citação e referências estruturadas (CFF 1.2.0)
├── LICENSE                   # Licença MIT do código-fonte
├── README.md
├── tcc                       # CLI de controle dos experimentos (start, pause, stts, audit, log)
├── apresentacao/             # Slides da defesa em LaTeX Beamer (tema Moloch)
│   ├── apresentacao.tex      # Apresentação com destaques progressivos
│   └── assets/               # Logotipos institucionais (UNIR, FAETI, CCOMP)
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

## Resumo dos resultados

Todos os experimentos foram concluídos no perfil completo (`K = 1000`, `batch_real = 256`, N = 30 execuções por cenário no CIFAR-10, 1.089 modelos avaliados).

| Cenário (`ConvNet-3` nativa) | Seleção aleatória | *Herding* (*coreset*) | DC (gradientes) | VRAM treino (DC) | *Speedup* vs. completo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| IPC 1 (0,02% dos dados) | 15,52 ± 1,44% | 21,10 ± 0,97% | **27,98 ± 0,56%** | 25,6 MB | 1.359× |
| IPC 10 (0,20% dos dados) | 26,52 ± 0,64% | 34,26 ± 0,85% | **44,49 ± 0,56%** | 204,9 MB | 170× |
| IPC 50 (1,00% dos dados) | 43,98 ± 0,49% | 48,90 ± 0,57% | **53,76 ± 0,51%** | 518,9 MB | 33,6× |
| IPC 100 (2,00% dos dados) | 50,57 ± 0,81% | **54,60 ± 0,67%** | 53,77 ± 0,66% | 518,9 MB | 16,9× |
| Conjunto completo (50k) | — | — | **81,25 ± 0,04%** | 518,9 MB | 1,0× |

Todas as 24 comparações pareadas em `IPC ∈ {1, 10, 50, 100}` são estatisticamente significativas (α = 0,01). Na `ConvNet-3`, o DC vence até IPC 50 (p = 3,0 × 10⁻¹¹, Delta de Cliff = +1,000), mas satura em IPC 100 (53,77%, diferença de +0,006 p.p. sobre IPC 50, p = 0,739) após 27,85 h de síntese e fica atrás do *Herding* (54,60% em 3,7 min de seleção). Na transferência entre arquiteturas, o DC cai abaixo do *Herding* em IPC 50 e IPC 100 tanto na `VGG-11` (38,03% vs. 44,50%) quanto na `ResNet-18` (23,70% vs. 31,57%).

No teste de estresse em 6 GB, o MTT exigiu 17,65 horas de GPU e 12,20 GB em disco para pré-computar 200 trajetórias de especialistas e sofreu CUDA Out of Memory em 15 de 24 cenários. O DC concluiu todos os quatro níveis abaixo de 3,12 GB de VRAM alocada, sem armazenamento auxiliar. Na prática, em GPUs de 6 GB, o DC clássico compensa entre IPC 1 e IPC 50 na arquitetura nativa quando o conjunto é reutilizado dezenas de vezes; a partir de IPC 100 ou em transferência para arquiteturas mais profundas, o *Herding* entrega acurácia superior em poucos minutos.

## Reprodução dos experimentos

### 1. Ambiente Python (`uv`)

```bash
cd experimentos
uv sync
.venv/bin/python scripts/check_env.py
```

### 2. Execução do pipeline completo (`K = 1000`, `batch_real = 256`)

O CLI `./tcc` gerencia a execução em segundo plano com checkpoints atômicos, pausa limpa e leitura de GPU, CPU e tempo restante. Também é possível chamar o orquestrador diretamente:

```bash
# Via CLI (na raiz do repositório)
./tcc start                # Inicia ou retoma a execução com checkpoints automáticos
./tcc stts                 # Exibe telemetria de hardware, progresso por IPC e ETA
./tcc pause                # Pausa limpa salvando o checkpoint da iteração atual
./tcc audit                # Audita integridade dos CSVs (NaNs, duplicatas e cobertura)

# Ou diretamente via Python (em experimentos/)
cd experimentos
.venv/bin/python scripts/run_phase3.py --profile full
.venv/bin/python scripts/run_phase3.py --profile full --ipcs 10
```

### 3. Figuras, PDF do TCC e slides da defesa

Os PDFs compilados mais recentes ficam disponíveis na release `latest`, atualizados pelo GitHub Actions a cada alteração em `monografia/` ou `apresentacao/`:

- Monografia: [DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf](https://github.com/zecarioco/low-resource-dataset-distillation/releases/latest/download/DestilacaoDatasetsBaixoRecurso_MarquesRocha.pdf)
- Apresentação: [ApresentacaoTCC_MarquesRocha.pdf](https://github.com/zecarioco/low-resource-dataset-distillation/releases/latest/download/ApresentacaoTCC_MarquesRocha.pdf)

Para gerar novamente as figuras vetoriais a partir dos CSVs e compilar localmente:

```bash
experimentos/.venv/bin/python monografia/gerar_figuras.py
cd monografia && latexmk -pdf utfpr-tcc.tex
cd ../apresentacao && latexmk -pdf apresentacao.tex
```

## Referências e implementações oficiais

O código deste repositório reimplementa os algoritmos em PyTorch moderno com medição de VRAM e tempo e checkpoints resumíveis para GPUs de 6 GB, com base nos trabalhos e repositórios abaixo:

- **Dataset Condensation with Gradient Matching (DC):** Bo Zhao, Konda Reddy Mopuri e Hakan Bilen (ICLR 2021). [arXiv:2006.05929](https://arxiv.org/abs/2006.05929) | [`VICO-UoE/DatasetCondensation`](https://github.com/VICO-UoE/DatasetCondensation)
- **Dataset Distillation by Matching Training Trajectories (MTT):** George Cazenavette, Tongzhou Wang, Antonio Torralba, Alexei A. Efros e Jun-Yan Zhu (CVPR 2022). [arXiv:2203.11932](https://arxiv.org/abs/2203.11932) | [`GeorgeCazenavette/mtt-distillation`](https://github.com/GeorgeCazenavette/mtt-distillation)
- **Dataset Distillation (DD):** Tongzhou Wang, Jun-Yan Zhu, Antonio Torralba e Alexei A. Efros (2018). [arXiv:1811.10959](https://arxiv.org/abs/1811.10959) | [`SsnL/dataset-distillation`](https://github.com/SsnL/dataset-distillation)
- **Soft-Label Dataset Distillation (SLDD):** Ilia Sucholutsky e Matthias Schonlau (IJCNN 2021). [arXiv:1910.02551](https://arxiv.org/abs/1910.02551)

## Licença

Código-fonte sob licença [MIT](LICENSE). Texto do TCC sob CC BY-SA 4.0.
