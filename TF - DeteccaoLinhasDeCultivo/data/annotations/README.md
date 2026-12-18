# Anotações Padronizadas e Rastreabilidade (Etapa 2)

Esta pasta contém os artefatos estruturados de rastreabilidade e *ground truth* das 15 imagens de avaliação (`data/raw/Imagem_0.png` a `Imagem_14.png`), prontos para consumo direto nas etapas de avaliação e cálculo de métricas (**Integrante 3**), sem depender do download do repositório externo `Dataset/CropRowDetection`.

## Arquivos gerados

- [`rastreabilidade_imagens.csv`](rastreabilidade_imagens.csv) e [`rastreabilidade_imagens.json`](rastreabilidade_imagens.json): registro estruturado contendo `ID`, `arquivo`, `arquivo_original`, `subconjunto_crdld`, `cultura`, `cenario_dificuldade`, `principal_caracteristica` e `observacoes`.
- [`ground_truth_linhas.json`](ground_truth_linhas.json): coordenadas padronizadas das 5 linhas de cultivo anotadas em cada imagem, extraídas das anotações LabelMe JSON (v6.3.1) do **CRDLD v3.0**.

## Formato de `ground_truth_linhas.json`

- **Sistema de coordenadas:** pixels em ponto flutuante `0-based` no formato `[x, y]`, com origem `(0, 0)` no canto superior esquerdo (`x` horizontal em `[0, 1279]`, `y` vertical em `[0, 719]`).
- **Orientação das linhas:** todas as linhas estão ordenadas **de baixo para cima** (`start_point` próximo à câmera/base da imagem -> `end_point` próximo ao horizonte/topo).
- **Tipos de geometria:**
  - `shape_type: "line"`: linha reta definida por 2 pontos (`[start_point, end_point]`);
  - `shape_type: "linestrip"`: polilinha definida por 3 ou 4 pontos acompanhando pequenas curvaturas/perspectiva.
- **Identificação espacial (`label`):** `center_row`, `left_row_1`, `left_row_2`, `right_row_1` e `right_row_2` (a ordem no array preserva o `group_id` 1-based original do CRDLD).
- **Pontos fora das bordas:** 5 imagens (`IDs 8, 9, 11, 12, 14`) preservam coordenadas originais levemente fora dos limites (ex.: `y = -0.5`, `x = -4.8` ou `x = 1280.4`). Para conveniência, cada linha expõe tanto `points` (original) quanto `points_clipped` (limitado a `[0, W-1] × [0, H-1]`).
- **Espessura padrão de máscara binária:** `6 px` (mesma convenção do CRDLD v3.0).

## Exemplo de consumo em Python (Integrante 3)

```python
import json
from pathlib import Path
import numpy as np

gt = json.loads(Path("data/annotations/ground_truth_linhas.json").read_text(encoding="utf-8"))

for img in gt["images"]:
    image_id = img["image_id"]
    for row in img["rows"]:
        label = row["label"]
        pts = np.asarray(row["points_clipped"], dtype=np.float64)  # shape (N, 2) -> (x, y)
        p_inicio = row["start_point"]  # base da imagem
        p_fim = row["end_point"]       # topo/horizonte
```

Para regenerar estes arquivos a partir do dataset original e da tabela Markdown:

```powershell
.\.venv\Scripts\python.exe -m src.export_annotations
```
