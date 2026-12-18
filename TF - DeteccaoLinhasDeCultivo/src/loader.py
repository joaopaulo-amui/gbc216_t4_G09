"""Loader de imagens e coordenadas de ground truth (CRDLD v3.0).

Carrega uma imagem padronizada de ``data/raw/Imagem_X.png`` e retorna tanto a
versão original em BGR (OpenCV) e RGB (Matplotlib) quanto as coordenadas/linhas
do ground truth anotadas no formato LabelMe JSON do dataset CRDLD v3.0.
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_TRACEABILITY_PATH = PROJECT_ROOT / "data" / "rastreabilidade_imagens.md"
DEFAULT_ANNOTATIONS_JSON = PROJECT_ROOT / "data" / "annotations" / "ground_truth_linhas.json"
DEFAULT_LABELS_DIR = PROJECT_ROOT / "Dataset" / "CropRowDetection" / "labels"

_CROP_TO_ZIP = {
    "maize": "labels_maize_json.zip",
    "sugar_beet": "labels_sb_json.zip",
}

_CROP_ALIASES = {
    "milho": "maize",
    "maize": "maize",
    "beterraba": "sugar_beet",
    "sugar_beet": "sugar_beet",
}

_TABLE_ROW_RE = re.compile(
    r"^\|\s*\*\*(\d+)\*\*\s*"
    r"\|\s*`([^`]+)`\s*"
    r"\|\s*`([^`]+)`\s*\(`([^`]+)`\)\s*"
    r"\|\s*([^|]+?)\s*\|"
)


@dataclass(frozen=True)
class ImageRecord:
    """Metadados de mapeamento entre uma imagem padronizada e o CRDLD v3.0."""

    image_id: int
    filename: str
    original_filename: str
    subset_path: str
    crop: str

    @property
    def json_member_path(self) -> str:
        stem = Path(self.original_filename).stem
        return f"{self.subset_path}/{stem}.json"


@dataclass(frozen=True)
class CropRowLine:
    """Representa uma linha de cultivo anotada no ground truth."""

    label: str
    points: np.ndarray  # shape (N, 2), float64, colunas (x, y)
    shape_type: str
    group_id: int

    @property
    def points_int(self) -> np.ndarray:
        """Coordenadas inteiras (N, 2) em int32 prontas para desenho no OpenCV."""
        return np.rint(self.points).astype(np.int32)


@dataclass
class CropRowSample:
    """Imagem carregada em BGR/RGB acompanhada das linhas do ground truth."""

    image_id: int
    filename: str
    image_path: Path
    original_filename: str
    crop: str
    image_bgr: np.ndarray
    image_rgb: np.ndarray
    rows: List[CropRowLine]

    @property
    def height(self) -> int:
        return int(self.image_bgr.shape[0])

    @property
    def width(self) -> int:
        return int(self.image_bgr.shape[1])

    @property
    def coords(self) -> Dict[str, np.ndarray]:
        """Dicionário ``{label: array(N, 2)}`` com coordenadas ``(x, y)``."""
        return {row.label: row.points for row in self.rows}

    def render_gt_mask(self, line_width: int = 6) -> np.ndarray:
        """Gera a máscara binária (0/255) das linhas do ground truth."""
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        for row in self.rows:
            pts = row.points_int.reshape((-1, 1, 2))
            cv2.polylines(
                mask,
                [pts],
                isClosed=False,
                color=255,
                thickness=line_width,
                lineType=cv2.LINE_AA,
            )
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        return mask

    def draw_gt_overlay(
        self,
        thickness: int = 3,
        use_rgb: bool = False,
        highlight_center: bool = True,
    ) -> np.ndarray:
        """Retorna cópia da imagem com as linhas do ground truth desenhadas."""
        canvas = (self.image_rgb if use_rgb else self.image_bgr).copy()
        for row in self.rows:
            is_center = row.label == "center_row"
            if highlight_center and is_center:
                color = (255, 40, 40) if use_rgb else (40, 40, 255)
            else:
                color = (0, 255, 80) if use_rgb else (80, 255, 0)
            pts = row.points_int.reshape((-1, 1, 2))
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=color,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )
        return canvas


def load_traceability_index(
    traceability_path: Path = DEFAULT_TRACEABILITY_PATH,
) -> Dict[int, ImageRecord]:
    """Lê o mapeamento de imagens a partir de ``data/rastreabilidade_imagens.md``."""
    if not traceability_path.exists():
        raise FileNotFoundError(
            f"Arquivo de rastreabilidade não encontrado: {traceability_path}"
        )

    records: Dict[int, ImageRecord] = {}
    for line in traceability_path.read_text(encoding="utf-8").splitlines():
        match = _TABLE_ROW_RE.match(line.strip())
        if not match:
            continue
        image_id = int(match.group(1))
        filename = match.group(2).strip()
        original_filename = match.group(3).strip()
        subset_path = match.group(4).strip()
        crop_raw = match.group(5).strip().lower()
        crop = _CROP_ALIASES.get(crop_raw)
        if crop is None:
            raise ValueError(f"Cultura não reconhecida na tabela: {crop_raw!r}")

        records[image_id] = ImageRecord(
            image_id=image_id,
            filename=filename,
            original_filename=original_filename,
            subset_path=subset_path,
            crop=crop,
        )

    if not records:
        raise ValueError(
            f"Nenhum registro de imagem encontrado em: {traceability_path}"
        )
    return records


def list_available_ids(
    traceability_path: Path = DEFAULT_TRACEABILITY_PATH,
) -> List[int]:
    """Retorna os IDs de imagem disponíveis em ordem crescente."""
    return sorted(load_traceability_index(traceability_path).keys())


def _resolve_record(
    identifier: Union[int, str, Path],
    records: Dict[int, ImageRecord],
) -> ImageRecord:
    """Resolve um ID, nome de arquivo ou caminho para seu ``ImageRecord``."""
    if isinstance(identifier, int):
        if identifier not in records:
            raise KeyError(
                f"ID {identifier} não encontrado. IDs válidos: {sorted(records.keys())}"
            )
        return records[identifier]

    text = str(identifier).strip()
    if text.isdigit():
        return _resolve_record(int(text), records)

    name = Path(text).name
    stem = Path(text).stem
    for rec in records.values():
        if name in (rec.filename, rec.original_filename) or stem in (
            Path(rec.filename).stem,
            Path(rec.original_filename).stem,
        ):
            return rec

    raise KeyError(
        f"Imagem {identifier!r} não encontrada na tabela de rastreabilidade."
    )


def _read_ground_truth_json(
    record: ImageRecord,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    annotations_json: Path = DEFAULT_ANNOTATIONS_JSON,
) -> dict:
    """Carrega o JSON de anotação associado ao registro (ZIP, diretório ou consolidado)."""
    direct_candidates = [
        labels_dir / f"{Path(record.filename).stem}.json",
        labels_dir / f"{Path(record.original_filename).stem}.json",
        labels_dir / record.json_member_path,
    ]
    for candidate in direct_candidates:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))

    zip_path = labels_dir / _CROP_TO_ZIP[record.crop]
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            member = record.json_member_path
            if member not in zf.namelist():
                raise KeyError(
                    f"Anotação '{member}' não encontrada dentro de {zip_path}."
                )
            return json.loads(zf.read(member).decode("utf-8"))

    # Fallback portável: JSON consolidado versionado em data/annotations/
    if annotations_json.exists():
        consolidated = json.loads(annotations_json.read_text(encoding="utf-8"))
        for entry in consolidated.get("images", []):
            if entry.get("image_id") == record.image_id:
                return {
                    "imageWidth": entry["width"],
                    "imageHeight": entry["height"],
                    "shapes": [
                        {
                            "label": row["label"],
                            "points": row["points"],
                            "shape_type": row["shape_type"],
                            "group_id": row["group_id"],
                        }
                        for row in entry["rows"]
                    ],
                }

    raise FileNotFoundError(
        f"Arquivo de anotações não encontrado em {zip_path} nem em {annotations_json}."
    )


def _parse_rows(gt_json: dict) -> List[CropRowLine]:
    """Converte as formas do JSON LabelMe em uma lista de ``CropRowLine``."""
    rows: List[CropRowLine] = []
    for idx, shape in enumerate(gt_json.get("shapes", []), start=1):
        points = np.asarray(shape["points"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"Formato inválido de pontos na linha '{shape.get('label')}': {points.shape}"
            )
        rows.append(
            CropRowLine(
                label=str(shape.get("label", f"row_{idx}")),
                points=points,
                shape_type=str(shape.get("shape_type", "linestrip")),
                group_id=int(shape.get("group_id") or idx),
            )
        )
    return rows


def load_sample(
    identifier: Union[int, str, Path],
    raw_dir: Path = DEFAULT_RAW_DIR,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    traceability_path: Path = DEFAULT_TRACEABILITY_PATH,
) -> CropRowSample:
    """Carrega uma imagem em BGR/RGB e suas linhas de ground truth.

    Parâmetros
    ----------
    identifier:
        ID inteiro (0..14), nome do arquivo (``"Imagem_0.png"`` / ``"Imagem_0"``),
        caminho (``Path("data/raw/Imagem_0.png")``) ou nome original no CRDLD.
    raw_dir:
        Diretório contendo as imagens brutas.
    labels_dir:
        Diretório contendo os arquivos JSON ou ZIPs de anotações do CRDLD v3.0.
    traceability_path:
        Caminho para ``data/rastreabilidade_imagens.md``.

    Retorna
    -------
    CropRowSample
        Objeto contendo ``image_bgr``, ``image_rgb``, ``rows`` (lista de
        ``CropRowLine``) e ``coords`` (dicionário ``label -> np.ndarray(N, 2)``).
    """
    records = load_traceability_index(traceability_path)
    record = _resolve_record(identifier, records)

    image_path = (
        Path(identifier)
        if isinstance(identifier, (str, Path)) and Path(identifier).is_file()
        else raw_dir / record.filename
    )
    if not image_path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        # Fallback para caminhos com caracteres não-ASCII no Windows
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        image_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)

    assert image_bgr is not None, f"Falha ao carregar a imagem: {image_path}"
    assert image_bgr.dtype == np.uint8, f"Esperado uint8, obtido {image_bgr.dtype}"
    assert image_bgr.ndim == 3 and image_bgr.shape[2] == 3, (
        f"Esperada imagem BGR 3 canais, obtido shape {image_bgr.shape}"
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    gt_json = _read_ground_truth_json(record, labels_dir=labels_dir)
    expected_h = gt_json.get("imageHeight")
    expected_w = gt_json.get("imageWidth")
    actual_h, actual_w = image_bgr.shape[:2]
    if (expected_h is not None and expected_h != actual_h) or (
        expected_w is not None and expected_w != actual_w
    ):
        raise ValueError(
            f"Dimensões divergentes para {record.filename}: "
            f"imagem={(actual_w, actual_h)} vs JSON={(expected_w, expected_h)}"
        )

    rows = _parse_rows(gt_json)

    return CropRowSample(
        image_id=record.image_id,
        filename=record.filename,
        image_path=image_path,
        original_filename=record.original_filename,
        crop=record.crop,
        image_bgr=image_bgr,
        image_rgb=image_rgb,
        rows=rows,
    )


def load_all_samples(
    raw_dir: Path = DEFAULT_RAW_DIR,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    traceability_path: Path = DEFAULT_TRACEABILITY_PATH,
) -> List[CropRowSample]:
    """Carrega todas as imagens registradas na tabela de rastreabilidade."""
    ids = list_available_ids(traceability_path)
    return [
        load_sample(
            image_id,
            raw_dir=raw_dir,
            labels_dir=labels_dir,
            traceability_path=traceability_path,
        )
        for image_id in ids
    ]


def _save_preview(sample: CropRowSample, output_path: Path) -> None:
    """Salva uma visualização comparativa: RGB original, overlay e máscara GT."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    overlay_rgb = sample.draw_gt_overlay(thickness=4, use_rgb=True)
    gt_mask = sample.render_gt_mask(line_width=6)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].imshow(sample.image_rgb)
    axes[0].set_title(f"{sample.filename} — RGB original ({sample.crop})")
    axes[1].imshow(overlay_rgb)
    axes[1].set_title(f"Ground Truth ({len(sample.rows)} linhas)")
    axes[2].imshow(gt_mask, cmap="gray")
    axes[2].set_title("Máscara binária GT (line_width=6)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Carrega imagem (BGR/RGB) e linhas de ground truth do CRDLD v3.0."
    )
    parser.add_argument(
        "identifier",
        nargs="?",
        default="0",
        help="ID (0..14), nome do arquivo ou caminho da imagem (padrão: 0).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Valida o carregamento de todas as imagens registradas.",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Salva figura comparativa (RGB, overlay GT e máscara binária) no caminho indicado.",
    )
    args = parser.parse_args()

    if args.all:
        samples = load_all_samples()
        for sample in samples:
            row_names = ", ".join(row.label for row in sample.rows)
            print(
                f"[{sample.image_id:02d}] {sample.filename:<13} | {sample.crop:<10} | "
                f"BGR={sample.image_bgr.shape} | RGB={sample.image_rgb.shape} | "
                f"linhas={len(sample.rows)} ({row_names})"
            )
        return

    sample = load_sample(args.identifier)
    print(f"ID: {sample.image_id} | Arquivo: {sample.filename} | Cultura: {sample.crop}")
    print(f"Original CRDLD: {sample.original_filename}")
    print(f"BGR shape/dtype: {sample.image_bgr.shape} / {sample.image_bgr.dtype}")
    print(f"RGB shape/dtype: {sample.image_rgb.shape} / {sample.image_rgb.dtype}")
    print(f"Linhas do ground truth ({len(sample.rows)}):")
    for row in sample.rows:
        pts_str = ", ".join(f"({x:.1f}, {y:.1f})" for x, y in row.points)
        print(f"  - {row.label:<12} [{row.shape_type:<9}, group={row.group_id}]: {pts_str}")

    if args.save_preview is not None:
        _save_preview(sample, args.save_preview)
        print(f"Preview salvo em: {args.save_preview}")


if __name__ == "__main__":
    main()
