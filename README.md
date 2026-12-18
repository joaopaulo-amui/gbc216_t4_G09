# gbc216\_t4\_G09

* João Paulo Costa Amui
* Pedro Netto Neves
* Sabrina Ferreira Costa



\---



\# Detecção de Linhas de Cultivo — Processamento Digital de Imagens



Trabalho Final da disciplina de \*\*Processamento Digital de Imagens (PDI)\*\* focado na análise e detecção de linhas de cultivo em imagens agrícolas reais do dataset \*\*CRDLD v3.0\*\* (`JunfengGaolab/CropRowDetection`), contemplando diferentes culturas, estágios de crescimento e condições adversas de campo.



\---



\## Estrutura de Pastas do Projeto



```text

PDI-TF-DeteccaoLinhasDeCultivo/

├── README.md                            # Documentação geral do projeto

├── .gitignore                           # Arquivos e pastas locais ignorados pelo Git

├── .venv/                               # Ambiente virtual Python (local, não versionado)

├── Dataset/                             # Repositório base do dataset (local, não versionado)

│   └── CropRowDetection/                # Clone do CRDLD v3.0 (JunfengGaolab/CropRowDetection)

├── src/                                 # Código modular do pipeline de PDI

│   ├── \_\_init\_\_.py

│   ├── loader.py                        # Loader BGR/RGB + coordenadas de ground truth

│   ├── export\_annotations.py            # Exportador de rastreabilidade (CSV/JSON) e GT padronizado

│   ├── color\_histograms.py              # Etapa 3: conversão RGB/HSV/Lab + histogramas por canal

│   ├── vegetation\_indices.py            # Etapa 3: ExG (float32), Lab -a\*, HSV e normalização uint8

│   └── preprocessing.py                 # Etapa 4: suavização (Gauss/Mediana), contraste (HistEq/CLAHE) e API uint8

└── data/

&#x20;   ├── rastreabilidade\_imagens.md       # Tabela de rastreabilidade das 15 imagens (Markdown)

&#x20;   ├── annotations/                     # Artefatos estruturados para compartilhamento (Integrante 3)

&#x20;   │   ├── README.md                    # Especificação do formato de coordenadas do GT

&#x20;   │   ├── rastreabilidade\_imagens.csv  # Rastreabilidade em CSV

&#x20;   │   ├── rastreabilidade\_imagens.json # Rastreabilidade em JSON

&#x20;   │   └── ground\_truth\_linhas.json     # Polilinhas (x, y) padronizadas das 15 imagens

&#x20;   ├── raw/                             # 15 imagens brutas padronizadas (Imagem\_0.png a Imagem\_14.png)

&#x20;   └── processed/                       # Saídas visuais dos experimentos da Etapa 1

&#x20;       ├── histograms/                  # Painéis de histogramas RGB, HSV e Lab por canal

&#x20;       ├── vegetation\_indices/          # Painéis comparativos ExG, Lab -a\*, HSV H e S

&#x20;       └── preprocessing/               # Painéis antes/depois de suavização e realce de contraste

```



\---



\## Rastreabilidade das Imagens e Anotações (Etapa 2)



A tabela completa está em \[`data/rastreabilidade\_imagens.md`](data/rastreabilidade\_imagens.md) e exportada em formato estruturado em \[`data/annotations/rastreabilidade\_imagens.csv`](data/annotations/rastreabilidade\_imagens.csv) e \[`data/annotations/rastreabilidade\_imagens.json`](data/annotations/rastreabilidade\_imagens.json).



\- \*\*Subconjunto de avaliação:\*\* 15 imagens RGB (`.png`, \*\*1280 × 720 px\*\*), sendo \*\*8 de milho\*\* (`maize`) e \*\*7 de beterraba-açucareira\*\* (`sugar\_beet`), com \*\*5 linhas anotadas\*\* por imagem.

\- \*\*Ground truth para o Integrante 3:\*\* exportado em \[`data/annotations/ground\_truth\_linhas.json`](data/annotations/ground\_truth\_linhas.json) e documentado em \[`data/annotations/README.md`](data/annotations/README.md) (coordenadas `0-based` `\[x, y]`, direção base -> horizonte, versão original `points` e recortada `points\_clipped`).



| Nível de dificuldade | Quantidade | Imagens | Principais desafios de PDI |

| :--- | :---: | :--- | :--- |

| \*\*Baixa (Referência)\*\* | 4 | `Imagem\_2`, `Imagem\_4`, `Imagem\_7`, `Imagem\_10` | Linhas contínuas, bom contraste vegetação/solo e iluminação controlada. |

| \*\*Baixa–Média / Média\*\* | 5 | `Imagem\_0`, `Imagem\_3`, `Imagem\_5`, `Imagem\_8`, `Imagem\_9` | Estágio inicial com baixa luz, falhas (\*discontinuities\*), trilha de pneu (\*tramline\*) e daninha isolada. |

| \*\*Alta\*\* | 4 | `Imagem\_1`, `Imagem\_6`, `Imagem\_11`, `Imagem\_13` | Mudas muito pequenas sobre palhada, curvatura/declive, daninhas moderadas, sol forte com sombras e brilho especular. |

| \*\*Muito Alta (Extremos)\*\* | 2 | `Imagem\_12`, `Imagem\_14` | Infestação densa de ervas daninhas (`Imagem\_12`) e sombra frontal intensa com falhas severas (`Imagem\_14`). |



\---



\## Execução do Pipeline (Etapa 1: Etapas 2, 3 e 4)



\### 1. Ambiente virtual



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install numpy matplotlib opencv-python

```



\### 2. Executar módulos via CLI



```powershell

\# Etapa 2 — Exportar rastreabilidade (CSV/JSON) e ground truth padronizado

.\\.venv\\Scripts\\python.exe -m src.export\_annotations



\# Validar o loader em todas as 15 imagens

.\\.venv\\Scripts\\python.exe -m src.loader --all



\# Etapa 3 — Histogramas por canal em RGB, HSV e Lab

.\\.venv\\Scripts\\python.exe -m src.color\_histograms



\# Etapa 3 — Índices/canais de vegetação (ExG float32, Lab -a\*, HSV) normalizados em uint8

.\\.venv\\Scripts\\python.exe -m src.vegetation\_indices



\# Etapa 4 — Experimentos de suavização (Gauss/Mediana) e contraste (HistEq/CLAHE)

.\\.venv\\Scripts\\python.exe -m src.preprocessing --map exg

.\\.venv\\Scripts\\python.exe -m src.preprocessing --map lab\_neg\_a 0 2 6 12 13 14

```



\### 3. Interface de entrega (`uint8`, `0–255`) para Thresholding e Morfologia



```python

from src.loader import load\_sample

from src.preprocessing import PreprocessConfig, preprocess\_image



sample = load\_sample(2)  # image\_bgr, image\_rgb, rows (GT)

config = PreprocessConfig(

&#x20;   source\_map="lab\_neg\_a",   # ou "exg"

&#x20;   norm\_method="percentile", # "minmax", "percentile" ou "fixed"

&#x20;   smooth\_method="gaussian", # "none", "gaussian" ou "median"

&#x20;   kernel\_size=5,

&#x20;   contrast\_method="none",   # "none", "hist\_eq" ou "clahe"

)

result = preprocess\_image(sample.image\_bgr, config)

mapa\_u8 = result.processed\_u8  # np.ndarray (720, 1280), dtype=uint8, faixa \[0, 255]

```

---

# Status do Projeto e Divisão de Tarefas — Detecção de Linhas de Cultivo (PDI)

Este documento consolida o progresso atual do trabalho final da disciplina de **Processamento Digital de Imagens (PDI)**, utilizando o dataset **CRDLD v3.0** (`JunfengGaolab/CropRowDetection`), e organiza as entregas e responsabilidades entre os **três integrantes** do grupo.

---

## 1. Visão Geral do Progresso Atual

- **Dataset definido e padronizado:** 15 imagens RGB (`1280 × 720 px`, `Imagem_0.png` a `Imagem_14.png`), abrangendo culturas de milho (`maize`, 8 amostras) e beterraba-açucareira (`sugar_beet`, 7 amostras), cada uma com **5 linhas anotadas** no *ground truth*.
- **Critérios de avaliação estabelecidos:**
  - Qualidade e consistência da segmentação vegetação/solo sem ajuste manual por imagem.
  - Justificativa técnica das escolhas de PDI (espaços de cor, índices de vegetação, filtragem, thresholding e morfologia).
  - Métricas quantitativas frente ao *ground truth* (erro angular $\Delta\theta$, deslocamento transversal em pixels e taxa de detecção/precisão de linhas) e estudos de ablação.
- **Pipeline base (Frente 1) implementado e documentado:** carregamento, exportação de anotações, análise de histogramas em múltiplos espaços de cor, geração de mapas de vegetação e pré-processamento entregues com interface padronizada (`uint8`, faixa `[0, 255]`).

---

## 2. Divisão de Responsabilidades e Status por Integrante

### Integrante 1 — Dados, Análise de Espaços de Cor, Índices de Vegetação e Pré-processamento
*Status: **Concluído (base experimental e interface de entrega prontas)***

- **Curadoria e Rastreabilidade (`Etapa 2`):**
  - Organização do subconjunto estratificado de 15 imagens categorizadas em 4 níveis de dificuldade (Baixa, Baixa–Média/Média, Alta e Muito Alta), cobrindo cenários com baixa iluminação, falhas nas fileiras, trilhas de pneu, curvatura, brilho especular, sombras frontais e infestação de ervas daninhas.
  - Implementação do loader `src/loader.py` e do exportador `src/export_annotations.py`, gerando a tabela de rastreabilidade (`rastreabilidade_imagens.md`, `.csv` e `.json`) e convertendo as anotações originais para o formato padronizado `ground_truth_linhas.json` (coordenadas `0-based` `[x, y]`, direção base $\rightarrow$ horizonte).
- **Análise de Espaços de Cor e Índices de Vegetação (`Etapa 3`):**
  - Implementação do módulo `src/color_histograms.py` para análise comparativa dos canais em **RGB**, **HSV** e **CIE Lab**, avaliando o impacto de sombras e a separabilidade estatística (critério de Fisher) entre a faixa das fileiras e o fundo.
  - Implementação do módulo `src/vegetation_indices.py` para cálculo em ponto flutuante (`float32`) do índice **ExG** (*Excess Green*, $\text{ExG} = 2g - r - b$) e extração do canal **`Lab -a*`** (e componentes HSV), com funções explícitas de normalização (`minmax`, `percentile`, `fixed`) para `uint8` (`[0, 255]`).
- **Pré-processamento e Interface de Integração (`Etapa 4`):**
  - Implementação do módulo `src/preprocessing.py` comparando filtros espaciais de suavização (**Gaussiano** e **Mediana**) e técnicas de realce de contraste (**Equalização de Histograma** e **CLAHE**).
  - Entrega da função padronizada `preprocess_image(image_bgr, config)` retornando a matriz `processed_u8` (`720 × 1280`, `uint8`, `[0, 255]`) para consumo direto da etapa de segmentação.

---

### Integrante 2 — Segmentação (Thresholding) e Morfologia Matemática
*Status: **Em andamento / Próxima etapa do pipeline***

- **Consumo da Entrada Padronizada:**
  - Receber os mapas pré-processados (`processed_u8`, `uint8` `[0, 255]`) gerados pela pipeline do Integrante 1 (testando principalmente as variantes baseadas em `lab_neg_a` e `exg`).
- **Segmentação Binária (Limiarização Global vs. Local):**
  - Implementar e comparar **limiarização global automática pelo método de Otsu** (maximização da variância entre classes) e **limiarização adaptativa local** (variando tamanho de janela `block_size` e constante `C`).
  - Avaliar o comportamento de cada método nos cenários críticos do subconjunto (sombras projetadas e brilho especular na `Imagem_13`, sombra frontal na `Imagem_14`, baixa luz/palhada na `Imagem_0` e `Imagem_1` e ervas daninhas na `Imagem_12`).
- **Refinamento com Morfologia Matemática:**
  - Aplicar operações morfológicas (**abertura** para remover ruídos isolados de solo/daninhas esparsas e **fechamento** para conectar falhas dentro da mesma fileira de cultivo), testando diferentes formatos e tamanhos de elementos estruturantes.
- **Entrega para o Integrante 3:**
  - Fornecer as máscaras binárias limpas (`0` e `255`, `uint8`) e os painéis visuais de ablação (Otsu vs. Adaptativo; com vs. sem Morfologia) para extração das retas e composição do relatório.

---

### Integrante 3 — Extração Geométrica das Linhas, Avaliação contra Ground Truth e Consolidação
*Status: **Em andamento / Integração final***

- **Extração das Linhas de Cultivo:**
  - Receber a máscara binária refinada pelo Integrante 2 e extrair as linhas de cultivo por meio de técnicas geométricas (como Transformada de Hough, fatiamento horizontal com centroides de componentes conexas ou ajuste de retas/regressão robusta considerando a convergência em perspectiva).
  - Gerar visualizações finais sobrepondo as linhas detectadas e o *ground truth* sobre as imagens originais.
- **Avaliação Quantitativa contra o Ground Truth:**
  - Utilizar o arquivo `data/annotations/ground_truth_linhas.json` exportado pelo Integrante 1 para calcular as métricas objetivas nas 15 imagens:
    - Erro angular médio ($\Delta\theta$) entre linhas estimadas e anotadas.
    - Deslocamento transversal em pixels ao longo da altura da imagem.
    - Taxa de acerto / precisão e recall das 5 fileiras por imagem.
- **Integração End-to-End e Documentação Final:**
  - Consolidar o script/notebook unificado rodando o fluxo completo de ponta a ponta sem ajuste manual por imagem.
  - Organizar o relatório técnico final e estruturar a apresentação com os resultados comparativos, estudos de ablação e análise de falhas.

---

## 3. Pontos de Sincronização Entre as Frentes

1. **Integrante 1 $\rightarrow$ Integrante 2:** Entrega de `result.processed_u8` (`np.ndarray`, `shape=(720, 1280)`, `dtype=uint8`, valores em `[0, 255]`) via `src.preprocessing.preprocess_image`.
2. **Integrante 1 $\rightarrow$ Integrante 3:** Entrega de `data/annotations/ground_truth_linhas.json` (5 polilinhas por imagem em coordenadas `0-based` `[x, y]`, base $\rightarrow$ horizonte) e da tabela `rastreabilidade_imagens.csv/.json`.
3. **Integrante 2 $\rightarrow$ Integrante 3:** Entrega das máscaras binárias segmentadas (`shape=(720, 1280)`, `dtype=uint8`, valores `{0, 255}`) para extração das retas e cálculo das métricas finais.

