"""Exportação estruturada da rastreabilidade e das anotações (ground truth).

Lê a tabela em ``data/rastreabilidade_imagens.md`` e as anotações LabelMe JSON
do CRDLD v3.0, gerando arquivos padronizados em ``data/annotations/``:
- ``rastreabilidade_imagens.csv`` e ``rastreabilidade_imagens.json``
- ``ground_truth_linhas.json`` (coordenadas (x, y) prontas para o Integrante 3)
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List

from src.loader import (
    DEFAULT_TRACEABILITY_PATH,
    PROJECT_ROOT,
    load_sample,
)

DEFAULT_ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"

_FULL_TABLE_ROW_RE = re.compile(
    r"^\|\s*\*\*(\d+)\*\*\s*"
    r"\|\s*`([^`]+)`\s*"
    r"\|\s*`([^`]+)`\s*\(`([^`]+)`\)\s*"
    r"\|\s*([^|]+?)\s*"
    r"\|\s*([^|]+?)\s*"
    r"\|\s*([^|]+?)\s*"
    r"\|\s*([^|]+?)\s*\|$"
)


def _strip_markdown(text: str) -> str:
    """Remove marcações simples de negrito/itálico/código do Markdown."""
    cleaned = text.replace("**", "").replace("*", "").replace("`", "")
    return " ".join(cleaned.split())


def parse_full_traceability(
    traceability_path: Path = DEFAULT_TRACEABILITY_PATH,
) -> List[Dict[str, object]]:
    """Extrai todos os campos da tabela de rastreabilidade em Markdown."""
    rows: List[Dict[str, object]] = []
    for line in traceability_path.read_text(encoding="utf-8").splitlines():
        match = _FULL_TABLE_ROW_RE.match(line.strip())
        if not match:
            continue
        rows.append(
            {
                "ID": int(match.group(1)),
                "arquivo": match.group(2).strip(),
                "arquivo_original": match.group(3).strip(),
                "subconjunto_crdld": match.group(4).strip(),
                "cultura": _strip_markdown(match.group(5)),
                "cenario_dificuldade": _strip_markdown(match.group(6)),
                "principal_caracteristica": _strip_markdown(match.group(7)),
                "observacoes": _strip_markdown(match.group(8)),
            }
        )

    assert len(rows) > 0, f"Nenhuma linha encontrada em {traceability_path}"
    rows.sort(key=lambda r: int(r["ID"]))
    return rows


def export_traceability(
    records: List[Dict[str, object]],
    output_dir: Path = DEFAULT_ANNOTATIONS_DIR,
) -> None:
    """Salva o registro estruturado de rastreabilidade em CSV e JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "rastreabilidade_imagens.csv"
    json_path = output_dir / "rastreabilidade_imagens.json"

    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    json_path.write_text(
        json.dumps(
            {
                "dataset": "CRDLD v3.0 (CropRow Detection Lincoln Dataset)",
                "total_images": len(records),
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def export_ground_truth(
    records: List[Dict[str, object]],
    output_dir: Path = DEFAULT_ANNOTATIONS_DIR,
) -> Dict[str, object]:
    """Exporta as coordenadas padronizadas das linhas anotadas para avaliação."""
    output_dir.mkdir(parents=True, exist_ok=True)
    images_payload: List[Dict[str, object]] = []

    for rec in records:
        image_id = int(rec["ID"])
        sample = load_sample(image_id)

        rows_payload: List[Dict[str, object]] = []
        has_oob = False
        for row in sample.rows:
            pts = [[round(float(x), 4), round(float(y), 4)] for x, y in row.points]
            pts_clipped = [
                [
                    round(float(min(max(x, 0.0), sample.width - 1)), 4),
                    round(float(min(max(y, 0.0), sample.height - 1)), 4),
                ]
                for x, y in row.points
            ]
            if pts != pts_clipped:
                has_oob = True

            rows_payload.append(
                {
                    "label": row.label,
                    "group_id": row.group_id,
                    "shape_type": row.shape_type,
                    "num_points": len(pts),
                    "start_point": pts[0],
                    "end_point": pts[-1],
                    "points": pts,
                    "points_clipped": pts_clipped,
                }
            )

        images_payload.append(
            {
                "image_id": sample.image_id,
                "arquivo": sample.filename,
                "original_filename": sample.original_filename,
                "subset_crdld": rec["subconjunto_crdld"],
                "crop": sample.crop,
                "cenario_dificuldade": rec["cenario_dificuldade"],
                "width": sample.width,
                "height": sample.height,
                "num_rows": len(rows_payload),
                "has_out_of_bounds_points": has_oob,
                "rows": rows_payload,
            }
        )

    payload: Dict[str, object] = {
        "schema_version": "1.0",
        "source_dataset": "CRDLD v3.0 (LabelMe JSON 6.3.1)",
        "coordinate_system": {
            "origin": "top-left (0, 0)",
            "indexing": "0-based floating-point pixels [x, y]",
            "x_range": "[0, width - 1]",
            "y_range": "[0, height - 1]",
            "row_direction": "bottom-to-top (start_point near camera, end_point near horizon)",
            "default_mask_line_width_px": 6,
            "notes": (
                "Algumas imagens possuem pontos levemente fora das bordas (ex.: y=-0.5 ou x=1280.4) "
                "preservados do LabelMe original; utilize 'points_clipped' se a métrica exigir pontos "
                "estritamente dentro da imagem."
            ),
        },
        "total_images": len(images_payload),
        "images": images_payload,
    }

    gt_path = output_dir / "ground_truth_linhas.json"
    gt_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    records = parse_full_traceability()
    export_traceability(records)
    gt_payload = export_ground_truth(records)

    oob_ids = [
        img["image_id"]
        for img in gt_payload["images"]
        if img["has_out_of_bounds_points"]
    ]
    print(f"Rastreabilidade exportada: {len(records)} registros (CSV e JSON).")
    print(
        f"Ground truth exportado: {gt_payload['total_images']} imagens em "
        f"data/annotations/ground_truth_linhas.json."
    )
    print(f"Imagens com pontos fora das bordas (clipping disponível): {oob_ids}")


if __name__ == "__main__":
    main()
