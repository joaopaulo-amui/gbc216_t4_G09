"""Experimentos de pré-processamento (Etapa 4): suavização espacial e contraste.

Opera sobre mapas de vegetação em ``uint8`` ``[0, 255]`` produzidos pela Etapa 3
(``exg`` ou ``lab_neg_a``) e oferece:
- Suavização espacial: ``cv2.GaussianBlur`` e ``cv2.medianBlur`` com kernels
  ``3x3``, ``5x5`` e ``7x7``.
- Realce de contraste: equalização global de histograma (``cv2.equalizeHist``)
  e CLAHE (``cv2.createCLAHE``), monitorando explicitamente a amplificação de
  ruído no solo e em sombras.
- Interface reutilizável (``PreprocessConfig`` + ``preprocess_image``) com
  entrada BGR ``uint8`` e saída garantida em ``uint8`` ``[0, 255]`` para a etapa
  seguinte de limiarização e morfologia.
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
    DEFAULT_SHADOW_V_THRESHOLD,
    compute_channel_histogram,
    compute_fisher_separability,
    convert_color_spaces,
)
from src.loader import (
    PROJECT_ROOT,
    CropRowSample,
    list_available_ids,
    load_sample,
)
from src.vegetation_indices import NormMethod, compute_vegetation_maps

DEFAULT_PREPROC_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessing"
DEFAULT_KERNELS: Tuple[int, ...] = (3, 5, 7)

SourceMapName = Literal["exg", "lab_neg_a"]
SmoothMethod = Literal["none", "gaussian", "median"]
ContrastMethod = Literal["none", "hist_eq", "clahe"]


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuração padronizada do pré-processamento para a etapa de thresholding."""

    source_map: SourceMapName = "exg"
    norm_method: NormMethod = "percentile"
    norm_percentiles: Tuple[float, float] = (1.0, 99.0)
    smooth_method: SmoothMethod = "gaussian"
    kernel_size: int = 5
    contrast_method: ContrastMethod = "none"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)


@dataclass
class PreprocessResult:
    """Saída padronizada da Etapa 4 (``uint8`` 0–255) para limiarização/morfologia."""

    source_map: str
    raw_map_u8: np.ndarray        # mapa de vegetação normalizado (uint8, 0–255)
    processed_u8: np.ndarray      # mapa final pré-processado (uint8, 0–255)
    config: PreprocessConfig


@dataclass(frozen=True)
class MapQualityMetrics:
    """Métricas quantitativas para comparar preservação de linhas vs. ruído no fundo."""

    fisher_gt_bg: float
    bg_std: float
    shadow_std: float
    gt_mean: float
    bg_mean: float


def _validate_u8_2d(map_u8: np.ndarray) -> None:
    assert map_u8.ndim == 2, f"Esperado mapa 2D (H, W), obtido {map_u8.shape}"
    assert map_u8.dtype == np.uint8, f"Esperado uint8, obtido {map_u8.dtype}"


def _validate_odd_kernel(ksize: int) -> None:
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"Tamanho de kernel deve ser ímpar >= 3, recebido: {ksize}")


def apply_gaussian_blur(map_u8: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Aplica suavização Gaussiana ``cv2.GaussianBlur`` com kernel ``ksize x ksize``."""
    _validate_u8_2d(map_u8)
    _validate_odd_kernel(ksize)
    out = cv2.GaussianBlur(map_u8, (ksize, ksize), sigmaX=0)
    _validate_u8_2d(out)
    return out


def apply_median_blur(map_u8: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Aplica filtro de mediana ``cv2.medianBlur`` com janela ``ksize x ksize``."""
    _validate_u8_2d(map_u8)
    _validate_odd_kernel(ksize)
    out = cv2.medianBlur(map_u8, ksize)
    _validate_u8_2d(out)
    return out


def apply_hist_equalization(map_u8: np.ndarray) -> np.ndarray:
    """Aplica equalização global de histograma (``cv2.equalizeHist``)."""
    _validate_u8_2d(map_u8)
    out = cv2.equalizeHist(map_u8)
    _validate_u8_2d(out)
    return out


def apply_clahe(
    map_u8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Aplica equalização adaptativa local (CLAHE) com limite de contraste explícito."""
    _validate_u8_2d(map_u8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    out = clahe.apply(map_u8)
    _validate_u8_2d(out)
    return out


def extract_candidate_map_u8(
    image_bgr: np.ndarray,
    source_map: SourceMapName = "exg",
    norm_method: NormMethod = "percentile",
    percentiles: Tuple[float, float] = (1.0, 99.0),
) -> np.ndarray:
    """Extrai o mapa candidato (``exg`` ou ``lab_neg_a``) normalizado em ``uint8``."""
    maps = compute_vegetation_maps(
        image_bgr, norm_method=norm_method, percentiles=percentiles
    )
    if source_map == "exg":
        return maps.exg_u8
    if source_map == "lab_neg_a":
        return maps.lab_neg_a_u8
    raise ValueError(f"source_map desconhecido: {source_map!r}")


def preprocess_image(
    image_bgr: np.ndarray,
    config: PreprocessConfig = PreprocessConfig(),
) -> PreprocessResult:
    """Executa o pipeline completo de realce de vegetação + pré-processamento.

    Interface oficial de entrega da Etapa 1/4 para a etapa seguinte de
    limiarização e morfologia: recebe ``image_bgr`` (``uint8``) e retorna
    ``PreprocessResult.processed_u8`` em ``uint8`` ``[0, 255]``.
    """
    raw_u8 = extract_candidate_map_u8(
        image_bgr,
        source_map=config.source_map,
        norm_method=config.norm_method,
        percentiles=config.norm_percentiles,
    )

    current = raw_u8.copy()
    if config.smooth_method == "gaussian":
        current = apply_gaussian_blur(current, ksize=config.kernel_size)
    elif config.smooth_method == "median":
        current = apply_median_blur(current, ksize=config.kernel_size)
    elif config.smooth_method != "none":
        raise ValueError(f"smooth_method inválido: {config.smooth_method!r}")

    if config.contrast_method == "hist_eq":
        current = apply_hist_equalization(current)
    elif config.contrast_method == "clahe":
        current = apply_clahe(
            current,
            clip_limit=config.clahe_clip_limit,
            tile_grid_size=config.clahe_tile_grid_size,
        )
    elif config.contrast_method != "none":
        raise ValueError(f"contrast_method inválido: {config.contrast_method!r}")

    _validate_u8_2d(current)
    return PreprocessResult(
        source_map=config.source_map,
        raw_map_u8=raw_u8,
        processed_u8=current,
        config=config,
    )


def evaluate_map_quality(
    map_u8: np.ndarray,
    gt_mask: np.ndarray,
    bg_mask: np.ndarray,
    shadow_mask: np.ndarray,
) -> MapQualityMetrics:
    """Calcula separabilidade GT/fundo e desvio-padrão de ruído no solo e em sombras."""
    fisher = compute_fisher_separability(map_u8, gt_mask, bg_mask)
    gt_vals = map_u8[gt_mask > 0].astype(np.float64)
    bg_vals = map_u8[bg_mask > 0].astype(np.float64)
    sh_vals = map_u8[shadow_mask > 0].astype(np.float64)

    return MapQualityMetrics(
        fisher_gt_bg=fisher,
        bg_std=float(bg_vals.std()) if bg_vals.size > 0 else 0.0,
        shadow_std=float(sh_vals.std()) if sh_vals.size > 0 else 0.0,
        gt_mean=float(gt_vals.mean()) if gt_vals.size > 0 else 0.0,
        bg_mean=float(bg_vals.mean()) if bg_vals.size > 0 else 0.0,
    )


def run_smoothing_experiment(
    sample: CropRowSample,
    source_map: SourceMapName = "exg",
    kernels: Sequence[int] = DEFAULT_KERNELS,
    output_path: Optional[Path] = None,
) -> Dict[str, MapQualityMetrics]:
    """Compara Gaussiano vs. Mediana (3x3, 5x5, 7x7) e salva painel visual."""
    raw_u8 = extract_candidate_map_u8(sample.image_bgr, source_map=source_map)
    bundle = convert_color_spaces(sample.image_bgr)
    gt_mask = sample.render_gt_mask(line_width=DEFAULT_GT_BAND_WIDTH)
    bg_mask = cv2.bitwise_not(gt_mask)
    shadow_mask = (bundle.hsv[:, :, 2] < DEFAULT_SHADOW_V_THRESHOLD).astype(np.uint8) * 255

    variants: Dict[str, np.ndarray] = {"Original": raw_u8}
    for k in kernels:
        variants[f"Gauss {k}x{k}"] = apply_gaussian_blur(raw_u8, ksize=k)
    for k in kernels:
        variants[f"Mediana {k}x{k}"] = apply_median_blur(raw_u8, ksize=k)

    metrics = {
        name: evaluate_map_quality(img, gt_mask, bg_mask, shadow_mask)
        for name, img in variants.items()
    }

    if output_path is not None:
        ncols = 1 + len(kernels)
        fig, axes = plt.subplots(2, ncols, figsize=(4.4 * ncols, 7.6))

        # Linha 0: Original + Gaussiano
        axes[0, 0].imshow(raw_u8, cmap="gray", vmin=0, vmax=255)
        m0 = metrics["Original"]
        axes[0, 0].set_title(
            f"Original ({source_map})\nFisher={m0.fisher_gt_bg:.3f} | σ_fundo={m0.bg_std:.1f}",
            fontsize=9.5,
        )
        for col, k in enumerate(kernels, start=1):
            key = f"Gauss {k}x{k}"
            m = metrics[key]
            axes[0, col].imshow(variants[key], cmap="gray", vmin=0, vmax=255)
            axes[0, col].set_title(
                f"{key}\nFisher={m.fisher_gt_bg:.3f} | σ_fundo={m.bg_std:.1f}",
                fontsize=9.5,
            )

        # Linha 1: RGB com GT + Mediana
        axes[1, 0].imshow(sample.draw_gt_overlay(thickness=3, use_rgb=True))
        axes[1, 0].set_title(f"{sample.filename} — RGB + GT ({sample.crop})", fontsize=9.5)
        for col, k in enumerate(kernels, start=1):
            key = f"Mediana {k}x{k}"
            m = metrics[key]
            axes[1, col].imshow(variants[key], cmap="gray", vmin=0, vmax=255)
            axes[1, col].set_title(
                f"{key}\nFisher={m.fisher_gt_bg:.3f} | σ_fundo={m.bg_std:.1f}",
                fontsize=9.5,
            )

        for ax in axes.ravel():
            ax.axis("off")

        fig.suptitle(
            f"Etapa 4 — Suavização Espacial ({source_map}) — ID {sample.image_id} ({sample.filename})",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

    return metrics


def run_contrast_experiment(
    sample: CropRowSample,
    source_map: SourceMapName = "exg",
    pre_smooth_ksize: int = 5,
    output_path: Optional[Path] = None,
) -> Dict[str, MapQualityMetrics]:
    """Compara mapa original vs. Equalização Global vs. CLAHE (2.0 e 4.0) + histogramas."""
    raw_u8 = extract_candidate_map_u8(sample.image_bgr, source_map=source_map)
    base_u8 = (
        apply_gaussian_blur(raw_u8, ksize=pre_smooth_ksize)
        if pre_smooth_ksize >= 3
        else raw_u8
    )

    bundle = convert_color_spaces(sample.image_bgr)
    gt_mask = sample.render_gt_mask(line_width=DEFAULT_GT_BAND_WIDTH)
    bg_mask = cv2.bitwise_not(gt_mask)
    shadow_mask = (bundle.hsv[:, :, 2] < DEFAULT_SHADOW_V_THRESHOLD).astype(np.uint8) * 255
    has_shadow = float(np.count_nonzero(shadow_mask)) / shadow_mask.size >= 0.01

    variants: Dict[str, np.ndarray] = {
        f"Base ({source_map}+G{pre_smooth_ksize})": base_u8,
        "HistEq global": apply_hist_equalization(base_u8),
        "CLAHE (clip=2.0)": apply_clahe(base_u8, clip_limit=2.0, tile_grid_size=(8, 8)),
        "CLAHE (clip=4.0)": apply_clahe(base_u8, clip_limit=4.0, tile_grid_size=(8, 8)),
    }

    metrics = {
        name: evaluate_map_quality(img, gt_mask, bg_mask, shadow_mask)
        for name, img in variants.items()
    }

    if output_path is not None:
        names = list(variants.keys())
        fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 7.6))
        x = np.arange(256)

        for col, name in enumerate(names):
            img = variants[name]
            m = metrics[name]
            axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
            shadow_txt = f" | σ_somb={m.shadow_std:.1f}" if has_shadow else ""
            axes[0, col].set_title(
                f"{name}\nFisher={m.fisher_gt_bg:.3f} | σ_fundo={m.bg_std:.1f}{shadow_txt}",
                fontsize=9.2,
            )
            axes[0, col].axis("off")

            hist_all = compute_channel_histogram(img, 256, normalize=True)
            hist_gt = compute_channel_histogram(img, 256, mask=gt_mask, normalize=True)
            axes[1, col].fill_between(x, hist_all, color="#666666", alpha=0.28, label="Imagem")
            axes[1, col].plot(x, hist_all, color="#444444", linewidth=1.1)
            axes[1, col].plot(
                x, hist_gt, color="#006400", linestyle="--", linewidth=1.4, label="Faixa GT"
            )
            if has_shadow:
                hist_sh = compute_channel_histogram(
                    img, 256, mask=shadow_mask, normalize=True
                )
                axes[1, col].plot(
                    x, hist_sh, color="#1a237e", linestyle=":", linewidth=1.5, label="Sombra"
                )
            axes[1, col].set_xlim(0, 255)
            axes[1, col].set_xlabel("Intensidade (uint8)", fontsize=8.5)
            if col == 0:
                axes[1, col].set_ylabel("Frequência rel.", fontsize=8.5)
                axes[1, col].legend(loc="upper right", fontsize=7.5)
            axes[1, col].grid(True, linestyle="--", alpha=0.25)

        fig.suptitle(
            f"Etapa 4 — Realce de Contraste ({source_map}) — ID {sample.image_id} ({sample.filename})",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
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
        description="Executa experimentos comparativos de suavização e contraste (Etapa 4)."
    )
    parser.add_argument(
        "identifiers",
        nargs="*",
        help="IDs (0..14) ou nomes de arquivos. Se omitido, processa todas as 15 imagens.",
    )
    parser.add_argument(
        "--map",
        dest="source_map",
        choices=("exg", "lab_neg_a"),
        default="exg",
        help="Mapa candidato de vegetação (padrão: exg).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PREPROC_OUTPUT_DIR,
        help=f"Diretório de saída dos painéis (padrão: {DEFAULT_PREPROC_OUTPUT_DIR}).",
    )
    args = parser.parse_args()

    ids = _resolve_ids(args.identifiers)
    smooth_agg: Dict[str, List[MapQualityMetrics]] = {}
    contrast_agg: Dict[str, List[MapQualityMetrics]] = {}

    for image_id in ids:
        sample = load_sample(image_id)
        stem = Path(sample.filename).stem
        smooth_out = args.output_dir / f"smooth_{args.source_map}_{stem}.png"
        contrast_out = args.output_dir / f"contrast_{args.source_map}_{stem}.png"

        s_metrics = run_smoothing_experiment(
            sample, source_map=args.source_map, output_path=smooth_out
        )
        c_metrics = run_contrast_experiment(
            sample, source_map=args.source_map, output_path=contrast_out
        )

        for k, m in s_metrics.items():
            smooth_agg.setdefault(k, []).append(m)
        for k, m in c_metrics.items():
            contrast_agg.setdefault(k, []).append(m)

        print(
            f"[{sample.image_id:02d}] {sample.filename:<13} ({args.source_map}) | "
            f"Orig: F={s_metrics['Original'].fisher_gt_bg:.3f}, σ_bg={s_metrics['Original'].bg_std:.1f} | "
            f"G5: F={s_metrics['Gauss 5x5'].fisher_gt_bg:.3f}, σ_bg={s_metrics['Gauss 5x5'].bg_std:.1f} | "
            f"M5: F={s_metrics['Mediana 5x5'].fisher_gt_bg:.3f}, σ_bg={s_metrics['Mediana 5x5'].bg_std:.1f} | "
            f"CLAHE2: F={c_metrics['CLAHE (clip=2.0)'].fisher_gt_bg:.3f}, σ_bg={c_metrics['CLAHE (clip=2.0)'].bg_std:.1f}"
        )

    if len(ids) > 1:
        print(f"\nResumo médio — Suavização ({args.source_map}, {len(ids)} imagens):")
        for name, mlist in smooth_agg.items():
            f_avg = float(np.mean([m.fisher_gt_bg for m in mlist]))
            bg_avg = float(np.mean([m.bg_std for m in mlist]))
            print(f"  - {name:<14}: Fisher={f_avg:.4f} | σ_fundo={bg_avg:.2f}")

        print(f"\nResumo médio — Realce de Contraste ({args.source_map}, {len(ids)} imagens):")
        for name, mlist in contrast_agg.items():
            f_avg = float(np.mean([m.fisher_gt_bg for m in mlist]))
            bg_avg = float(np.mean([m.bg_std for m in mlist]))
            sh_vals = [m.shadow_std for m in mlist if m.shadow_std > 0]
            sh_avg = float(np.mean(sh_vals)) if sh_vals else 0.0
            print(
                f"  - {name:<18}: Fisher={f_avg:.4f} | σ_fundo={bg_avg:.2f} | σ_sombra={sh_avg:.2f}"
            )


if __name__ == "__main__":
    main()
