"""Cálculo de índices e canais de vegetação (Etapa 3) e normalização para uint8.

Implementa em ponto flutuante (``float32``) para evitar overflow/truncamento:
- **ExG (Excess Green):** ``2g - r - b`` a partir do RGB normalizado
  (``r = R/(R+G+B)``, ``g = G/(R+G+B)``, ``b = B/(R+G+B)``, tratando ``R+G+B = 0``).
- **Canais individuais relevantes de Lab e HSV:** ``Lab -a*`` (invertido para que
  valores maiores indiquem vegetação mais verde), ``Lab b*``, ``HSV H``,
  ``HSV S`` e ``HSV V``.
- **Função explícita de normalização** ``normalize_to_uint8`` com modos
  ``"minmax"``, ``"percentile"`` e ``"fixed"``, garantindo saída ``uint8`` em
  ``[0, 255]`` pronta para pré-processamento, limiarização e morfologia.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.color_histograms import (
    DEFAULT_GT_BAND_WIDTH,
    compute_fisher_separability,
    convert_color_spaces,
)
from src.loader import (
    PROJECT_ROOT,
    CropRowSample,
    list_available_ids,
    load_sample,
)

DEFAULT_INDICES_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "vegetation_indices"
NormMethod = Literal["minmax", "percentile", "fixed"]


@dataclass
class VegetationMaps:
    """Mapas contínuos (float32) e normalizados (uint8, 0–255) de vegetação."""

    exg_float: np.ndarray          # float32, intervalo teórico [-1.0, 2.0]
    exg_u8: np.ndarray             # uint8, [0, 255]
    lab_neg_a_float: np.ndarray    # float32, 255 - a* (maior = mais verde)
    lab_neg_a_u8: np.ndarray       # uint8, [0, 255]
    hsv_h_u8: np.ndarray           # uint8, canal H original [0, 179]
    hsv_s_u8: np.ndarray           # uint8, canal S original [0, 255]
    hsv_v_u8: np.ndarray           # uint8, canal V original [0, 255]


def normalize_to_uint8(
    array: np.ndarray,
    method: NormMethod = "minmax",
    percentiles: Tuple[float, float] = (1.0, 99.0),
    fixed_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Converte um mapa contínuo/flutuante qualquer para ``uint8`` em ``[0, 255]``.

    Parâmetros
    ----------
    array:
        Matriz 2D (ou N-D) numérica de entrada.
    method:
        - ``"minmax"``: mapeia linearmente ``[min(array), max(array)] -> [0, 255]``.
        - ``"percentile"``: recorta pelos percentis ``(p_low, p_high)`` antes de
          escalar para ``[0, 255]``, reduzindo sensibilidade a outliers/reflexos.
        - ``"fixed"``: utiliza limites fixos ``fixed_range=(vmin, vmax)``,
          preservando a mesma escala física entre imagens distintas.
    percentiles:
        Tupla ``(p_low, p_high)`` usada quando ``method == "percentile"``.
    fixed_range:
        Tupla ``(vmin, vmax)`` obrigatória quando ``method == "fixed"``.

    Retorna
    -------
    np.ndarray
        Mapa normalizado com ``dtype == np.uint8`` no intervalo ``[0, 255]``.
    """
    arr = np.asarray(array, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)

    if method == "minmax":
        vmin = float(np.nanmin(arr))
        vmax = float(np.nanmax(arr))
    elif method == "percentile":
        p_low, p_high = percentiles
        if not (0.0 <= p_low < p_high <= 100.0):
            raise ValueError(f"Percentis inválidos: {percentiles}")
        vmin = float(np.nanpercentile(arr, p_low))
        vmax = float(np.nanpercentile(arr, p_high))
    elif method == "fixed":
        if fixed_range is None or fixed_range[0] >= fixed_range[1]:
            raise ValueError(
                f"fixed_range=(vmin, vmax) com vmin < vmax é obrigatório, recebido: {fixed_range}"
            )
        vmin, vmax = float(fixed_range[0]), float(fixed_range[1])
    else:
        raise ValueError(f"Método de normalização não suportado: {method!r}")

    span = vmax - vmin
    if not np.isfinite(span) or span <= 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = (arr - vmin) / span
    scaled = np.clip(scaled, 0.0, 1.0)
    out = np.rint(scaled * 255.0).astype(np.uint8)
    assert out.dtype == np.uint8
    return out


def compute_exg(image_rgb: np.ndarray) -> np.ndarray:
    """Calcula o índice Excess Green (ExG = 2g - r - b) em ``float32``.

    Utiliza RGB normalizado:
        r = R / (R + G + B), g = G / (R + G + B), b = B / (R + G + B)
    Pixels onde ``R + G + B == 0`` recebem ``r = g = b = 0`` (sem divisão por zero).
    """
    assert image_rgb.ndim == 3 and image_rgb.shape[2] == 3, (
        f"Esperada imagem RGB (H, W, 3), obtido {image_rgb.shape}"
    )
    rgb_f = image_rgb.astype(np.float32)
    r_ch = rgb_f[:, :, 0]
    g_ch = rgb_f[:, :, 1]
    b_ch = rgb_f[:, :, 2]

    channel_sum = r_ch + g_ch + b_ch
    r_norm = np.zeros_like(r_ch, dtype=np.float32)
    g_norm = np.zeros_like(g_ch, dtype=np.float32)
    b_norm = np.zeros_like(b_ch, dtype=np.float32)

    valid = channel_sum > 0.0
    np.divide(r_ch, channel_sum, out=r_norm, where=valid)
    np.divide(g_ch, channel_sum, out=g_norm, where=valid)
    np.divide(b_ch, channel_sum, out=b_norm, where=valid)

    exg = 2.0 * g_norm - r_norm - b_norm
    return exg.astype(np.float32)


def compute_lab_neg_a(image_lab: np.ndarray) -> np.ndarray:
    """Retorna ``255 - a*`` em ``float32`` para que maior intensidade = mais verde."""
    assert image_lab.ndim == 3 and image_lab.shape[2] == 3
    return (255.0 - image_lab[:, :, 1].astype(np.float32)).astype(np.float32)


def compute_vegetation_maps(
    image_bgr: np.ndarray,
    norm_method: NormMethod = "percentile",
    percentiles: Tuple[float, float] = (1.0, 99.0),
) -> VegetationMaps:
    """Computa ExG, Lab (-a*) e canais HSV relevantes em float32 e uint8 [0, 255]."""
    assert image_bgr is not None and image_bgr.dtype == np.uint8
    bundle = convert_color_spaces(image_bgr)

    exg_f = compute_exg(bundle.rgb)
    lab_neg_a_f = compute_lab_neg_a(bundle.lab)

    exg_u8 = normalize_to_uint8(
        exg_f, method=norm_method, percentiles=percentiles
    )
    lab_neg_a_u8 = normalize_to_uint8(
        lab_neg_a_f, method=norm_method, percentiles=percentiles
    )

    return VegetationMaps(
        exg_float=exg_f,
        exg_u8=exg_u8,
        lab_neg_a_float=lab_neg_a_f,
        lab_neg_a_u8=lab_neg_a_u8,
        hsv_h_u8=bundle.hsv[:, :, 0].copy(),
        hsv_s_u8=bundle.hsv[:, :, 1].copy(),
        hsv_v_u8=bundle.hsv[:, :, 2].copy(),
    )


def plot_vegetation_comparison(
    sample: CropRowSample,
    output_path: Optional[Path] = None,
    norm_method: NormMethod = "percentile",
    gt_band_width: int = DEFAULT_GT_BAND_WIDTH,
) -> Dict[str, float]:
    """Salva painel comparando RGB, ExG, Lab (-a*), HSV (H, S) e sobreposição GT."""
    maps = compute_vegetation_maps(sample.image_bgr, norm_method=norm_method)
    gt_mask = sample.render_gt_mask(line_width=gt_band_width)
    bg_mask = cv2.bitwise_not(gt_mask)

    metrics = {
        "ExG (float)": compute_fisher_separability(maps.exg_float, gt_mask, bg_mask),
        "ExG (u8)": compute_fisher_separability(maps.exg_u8, gt_mask, bg_mask),
        "Lab -a* (u8)": compute_fisher_separability(maps.lab_neg_a_u8, gt_mask, bg_mask),
        "HSV H": compute_fisher_separability(maps.hsv_h_u8, gt_mask, bg_mask),
        "HSV S": compute_fisher_separability(maps.hsv_s_u8, gt_mask, bg_mask),
    }

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))

    axes[0, 0].imshow(sample.image_rgb)
    axes[0, 0].set_title(f"{sample.filename} — RGB original ({sample.crop})", fontsize=10.5)

    axes[0, 1].imshow(sample.draw_gt_overlay(thickness=4, use_rgb=True))
    axes[0, 1].set_title("Referência — Linhas de Cultivo (GT)", fontsize=10.5)

    im_exg = axes[0, 2].imshow(maps.exg_u8, cmap="viridis", vmin=0, vmax=255)
    axes[0, 2].set_title(
        f"ExG normalizado ({norm_method}, uint8)\n"
        f"raw=[{maps.exg_float.min():.2f}, {maps.exg_float.max():.2f}] | Fisher={metrics['ExG (u8)']:.3f}",
        fontsize=9.8,
    )
    fig.colorbar(im_exg, ax=axes[0, 2], fraction=0.046, pad=0.03)

    im_a = axes[1, 0].imshow(maps.lab_neg_a_u8, cmap="viridis", vmin=0, vmax=255)
    axes[1, 0].set_title(
        f"Lab -a* normalizado ({norm_method}, uint8)\n"
        f"Fisher={metrics['Lab -a* (u8)']:.3f} (maior = mais verde)",
        fontsize=9.8,
    )
    fig.colorbar(im_a, ax=axes[1, 0], fraction=0.046, pad=0.03)

    im_h = axes[1, 1].imshow(maps.hsv_h_u8, cmap="hsv", vmin=0, vmax=179)
    axes[1, 1].set_title(
        f"HSV — Canal H [0–179]\nFisher={metrics['HSV H']:.3f}",
        fontsize=9.8,
    )
    fig.colorbar(im_h, ax=axes[1, 1], fraction=0.046, pad=0.03)

    im_s = axes[1, 2].imshow(maps.hsv_s_u8, cmap="magma", vmin=0, vmax=255)
    axes[1, 2].set_title(
        f"HSV — Canal S [0–255]\nFisher={metrics['HSV S']:.3f}",
        fontsize=9.8,
    )
    fig.colorbar(im_s, ax=axes[1, 2], fraction=0.046, pad=0.03)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Etapa 3 — Índices e Canais de Vegetação — ID {sample.image_id} ({sample.filename})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)

    return metrics


def _resolve_ids(identifiers: Optional[Sequence[str]]) -> List[int]:
    if not identifiers:
        return list_available_ids()
    return [load_sample(item).image_id for item in identifiers]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calcula ExG (float32), Lab (-a*) e canais HSV e salva painéis comparativos."
    )
    parser.add_argument(
        "identifiers",
        nargs="*",
        help="IDs (0..14) ou nomes de arquivos. Se omitido, processa todas as 15 imagens.",
    )
    parser.add_argument(
        "--norm",
        choices=("minmax", "percentile"),
        default="percentile",
        help="Modo de normalização para uint8 [0, 255] (padrão: percentile 1–99%).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_INDICES_OUTPUT_DIR,
        help=f"Diretório de saída (padrão: {DEFAULT_INDICES_OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    ids = _resolve_ids(args.identifiers)
    agg: Dict[str, List[float]] = {}

    for image_id in ids:
        sample = load_sample(image_id)
        out_file = args.output_dir / f"indices_{Path(sample.filename).stem}.png"
        scores = plot_vegetation_comparison(
            sample,
            output_path=out_file,
            norm_method=args.norm,
        )
        for k, v in scores.items():
            agg.setdefault(k, []).append(v)

        print(
            f"[{sample.image_id:02d}] {sample.filename:<13} ({sample.crop:<10}) | "
            f"ExG_f={scores['ExG (float)']:.3f} | ExG_u8={scores['ExG (u8)']:.3f} | "
            f"Lab_-a*_u8={scores['Lab -a* (u8)']:.3f} | H={scores['HSV H']:.3f} | "
            f"S={scores['HSV S']:.3f}"
        )

    if len(ids) > 1:
        print("\nSeparabilidade média (Fisher: faixa GT vs. fundo) — Etapa 3:")
        for k, vals in sorted(
            agg.items(), key=lambda kv: float(np.mean(kv[1])), reverse=True
        ):
            print(f"  - {k:<14}: {float(np.mean(vals)):.4f}")


if __name__ == "__main__":
    main()
