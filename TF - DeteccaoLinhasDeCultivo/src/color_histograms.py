"""Conversão de espaços de cor (RGB, HSV, Lab) e análise de histogramas por canal.

Converte as imagens de teste carregadas por ``src/loader.py`` para os espaços
RGB, HSV e CIELAB (Lab) respeitando as faixas do OpenCV em ``uint8``:
- RGB: R, G, B em [0, 255]
- HSV: H em [0, 179]; S e V em [0, 255]
- Lab: L*, a*, b* em [0, 255] (com eixo neutro em 128 para a* e b*)

Gera figuras com os 9 histogramas separados por canal, destacando a distribuição
global da imagem e, opcionalmente, as curvas normalizadas das regiões sobre as
linhas de cultivo (ground truth) e de áreas escuras/sombra para facilitar a
análise de separabilidade entre vegetação, solo e sombra.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from src.loader import (
    PROJECT_ROOT,
    CropRowSample,
    list_available_ids,
    load_sample,
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "histograms"
DEFAULT_SHADOW_V_THRESHOLD = 60
DEFAULT_GT_BAND_WIDTH = 16


@dataclass(frozen=True)
class ChannelSpec:
    """Especificação de um canal em um espaço de cor OpenCV uint8."""

    space: str
    index: int
    name: str
    bins: int
    max_val: int
    color: str
    note: str = ""
    neutral_ref: Optional[int] = None


CHANNEL_SPECS: Tuple[ChannelSpec, ...] = (
    # RGB: 0..255
    ChannelSpec("RGB", 0, "R (Vermelho)", 256, 255, "#d62728"),
    ChannelSpec("RGB", 1, "G (Verde)", 256, 255, "#2ca02c"),
    ChannelSpec("RGB", 2, "B (Azul)", 256, 255, "#1f77b4"),
    # HSV: H em 0..179; S e V em 0..255
    ChannelSpec("HSV", 0, "H (Matiz)", 180, 179, "#17becf", note="Verde ~35–85"),
    ChannelSpec("HSV", 1, "S (Saturação)", 256, 255, "#ff7f0e"),
    ChannelSpec("HSV", 2, "V (Valor / Brilho)", 256, 255, "#7f7f7f"),
    # Lab: L*, a*, b* em 0..255 (neutro = 128 em a* e b*)
    ChannelSpec("Lab", 0, "L* (Luminosidade)", 256, 255, "#555555"),
    ChannelSpec(
        "Lab",
        1,
        "a* (Verde ↔ Vermelho)",
        256,
        255,
        "#2e8b57",
        note="<128: verde | >128: vermelho",
        neutral_ref=128,
    ),
    ChannelSpec(
        "Lab",
        2,
        "b* (Azul ↔ Amarelo)",
        256,
        255,
        "#c99700",
        note="<128: azul | >128: amarelo",
        neutral_ref=128,
    ),
)


@dataclass
class ColorSpaceBundle:
    """Versões convertidas de uma imagem nos espaços RGB, HSV e Lab (uint8)."""

    rgb: np.ndarray
    hsv: np.ndarray
    lab: np.ndarray

    def get_channel(self, space: str, index: int) -> np.ndarray:
        mapping = {"RGB": self.rgb, "HSV": self.hsv, "Lab": self.lab}
        return mapping[space][:, :, index]


def convert_color_spaces(image_bgr: np.ndarray) -> ColorSpaceBundle:
    """Converte uma imagem BGR (uint8) para RGB, HSV e Lab usando OpenCV."""
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Esperado uint8, recebido {image_bgr.dtype}")

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    return ColorSpaceBundle(rgb=rgb, hsv=hsv, lab=lab)


def compute_channel_histogram(
    channel: np.ndarray,
    bins: int,
    mask: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> np.ndarray:
    """Calcula o histograma de um único canal uint8 via ``cv2.calcHist``."""
    hist = cv2.calcHist([channel], [0], mask, [bins], [0, bins]).ravel()
    if normalize:
        total = float(hist.sum())
        if total > 0.0:
            hist = hist / total
    return hist


def build_region_masks(
    sample: CropRowSample,
    bundle: ColorSpaceBundle,
    gt_band_width: int = DEFAULT_GT_BAND_WIDTH,
    shadow_v_threshold: int = DEFAULT_SHADOW_V_THRESHOLD,
) -> Dict[str, np.ndarray]:
    """Cria máscaras auxiliares para inspecionar linhas GT, solo/fundo e sombras."""
    gt_mask = sample.render_gt_mask(line_width=gt_band_width)
    non_gt_mask = cv2.bitwise_not(gt_mask)
    shadow_mask = (bundle.hsv[:, :, 2] < shadow_v_threshold).astype(np.uint8) * 255
    return {
        "gt_rows": gt_mask,
        "background": non_gt_mask,
        "shadow": shadow_mask,
    }


def compute_fisher_separability(
    channel: np.ndarray,
    mask_pos: np.ndarray,
    mask_neg: np.ndarray,
) -> float:
    """Índice de separabilidade de Fisher entre duas regiões: (mu1 - mu2)^2 / (var1 + var2)."""
    vals_pos = channel[mask_pos > 0].astype(np.float64)
    vals_neg = channel[mask_neg > 0].astype(np.float64)
    if vals_pos.size == 0 or vals_neg.size == 0:
        return 0.0
    var_sum = float(vals_pos.var() + vals_neg.var())
    if var_sum <= 1e-12:
        return 0.0
    return float(((vals_pos.mean() - vals_neg.mean()) ** 2) / var_sum)


def plot_sample_histograms(
    sample: CropRowSample,
    output_path: Optional[Path] = None,
    overlay_regions: bool = True,
    gt_band_width: int = DEFAULT_GT_BAND_WIDTH,
    shadow_v_threshold: int = DEFAULT_SHADOW_V_THRESHOLD,
    show: bool = False,
) -> Dict[str, float]:
    """Plota os 9 histogramas (RGB, HSV, Lab) de uma imagem e retorna métricas de separabilidade."""
    bundle = convert_color_spaces(sample.image_bgr)
    masks = build_region_masks(
        sample,
        bundle,
        gt_band_width=gt_band_width,
        shadow_v_threshold=shadow_v_threshold,
    )
    shadow_ratio = float(np.count_nonzero(masks["shadow"])) / masks["shadow"].size

    fig = plt.figure(figsize=(16.5, 11.2))
    gs = gridspec.GridSpec(
        4,
        3,
        height_ratios=[1.15, 1.0, 1.0, 1.0],
        hspace=0.45,
        wspace=0.25,
    )

    # Linha superior: imagem RGB original, overlay GT e mapa de sombras (V < limiar)
    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_rgb.imshow(bundle.rgb)
    ax_rgb.set_title(f"{sample.filename} — RGB original ({sample.crop})", fontsize=10.5)
    ax_rgb.axis("off")

    ax_gt = fig.add_subplot(gs[0, 1])
    ax_gt.imshow(sample.draw_gt_overlay(thickness=4, use_rgb=True))
    ax_gt.set_title("Linhas de cultivo (Ground Truth)", fontsize=10.5)
    ax_gt.axis("off")

    ax_lab_a = fig.add_subplot(gs[0, 2])
    im_a = ax_lab_a.imshow(bundle.lab[:, :, 1], cmap="RdYlGn_r", vmin=90, vmax=165)
    ax_lab_a.set_title("Canal Lab a* (verde < 128 < vermelho)", fontsize=10.5)
    ax_lab_a.axis("off")
    fig.colorbar(im_a, ax=ax_lab_a, fraction=0.046, pad=0.03)

    separability_scores: Dict[str, float] = {}

    for idx, spec in enumerate(CHANNEL_SPECS):
        row = 1 + (idx // 3)
        col = idx % 3
        ax = fig.add_subplot(gs[row, col])

        channel = bundle.get_channel(spec.space, spec.index)
        x = np.arange(spec.bins)

        hist_all = compute_channel_histogram(channel, spec.bins, normalize=True)
        ax.fill_between(x, hist_all, color=spec.color, alpha=0.28, label="Imagem completa")
        ax.plot(x, hist_all, color=spec.color, linewidth=1.3)

        fisher = compute_fisher_separability(
            channel, masks["gt_rows"], masks["background"]
        )
        separability_scores[f"{spec.space}:{spec.name.split()[0]}"] = fisher

        if overlay_regions:
            hist_gt = compute_channel_histogram(
                channel, spec.bins, mask=masks["gt_rows"], normalize=True
            )
            ax.plot(
                x,
                hist_gt,
                color="#006400",
                linestyle="--",
                linewidth=1.5,
                label="Faixa GT (linhas)",
            )
            if shadow_ratio >= 0.01:
                hist_shadow = compute_channel_histogram(
                    channel, spec.bins, mask=masks["shadow"], normalize=True
                )
                ax.plot(
                    x,
                    hist_shadow,
                    color="#1a237e",
                    linestyle=":",
                    linewidth=1.6,
                    label=f"Sombra (V<{shadow_v_threshold}, {shadow_ratio*100:.1f}%)",
                )

        if spec.space == "HSV" and spec.index == 0:
            ax.axvspan(35, 85, color="#2ca02c", alpha=0.10)

        if spec.neutral_ref is not None:
            ax.axvline(
                spec.neutral_ref,
                color="#333333",
                linestyle="-.",
                linewidth=1.0,
                alpha=0.75,
            )

        mean_val = float(channel.mean())
        std_val = float(channel.std())
        title = f"{spec.space} — {spec.name} [0–{spec.max_val}]"
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlim(0, spec.max_val)
        ax.set_ylabel("Frequência rel.", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.25)

        subtitle = f"μ={mean_val:.1f}, σ={std_val:.1f} | Fisher={fisher:.3f}"
        if spec.note:
            subtitle = f"{subtitle} | {spec.note}"
        ax.set_xlabel(subtitle, fontsize=8.0)

        if idx == 0:
            ax.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    fig.suptitle(
        f"Análise de Espaços de Cor (RGB, HSV, Lab) — ID {sample.image_id} ({sample.filename})",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=140, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)

    return separability_scores


def parse_ids(raw_ids: Optional[Sequence[str]]) -> List[int]:
    """Converte argumentos de ID/nome de arquivo em lista ordenada de IDs."""
    if not raw_ids:
        return list_available_ids()
    ids: List[int] = []
    for item in raw_ids:
        sample = load_sample(item)
        ids.append(sample.image_id)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Converte imagens para RGB, HSV e Lab (faixas uint8 do OpenCV) "
            "e plota histogramas separados por canal."
        )
    )
    parser.add_argument(
        "identifiers",
        nargs="*",
        help=(
            "IDs (0..14) ou nomes de arquivos a processar. "
            "Se omitido, processa todas as 15 imagens."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Pasta de saída para as figuras PNG (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--global-only",
        action="store_true",
        help="Plota apenas o histograma global de cada canal (sem sobrepor GT e sombra).",
    )
    parser.add_argument(
        "--shadow-threshold",
        type=int,
        default=DEFAULT_SHADOW_V_THRESHOLD,
        help="Limiar no canal V (HSV) para destacar áreas de sombra (padrão: 60).",
    )
    parser.add_argument(
        "--gt-band-width",
        type=int,
        default=DEFAULT_GT_BAND_WIDTH,
        help="Largura em pixels da faixa sobre o ground truth para amostragem (padrão: 16).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe os gráficos interativamente na tela (além de salvar).",
    )
    args = parser.parse_args()

    if args.show:
        matplotlib.use("TkAgg", force=True)

    image_ids = parse_ids(args.identifiers)
    all_scores: Dict[str, List[float]] = {}

    for image_id in image_ids:
        sample = load_sample(image_id)
        out_file = args.output_dir / f"hist_{Path(sample.filename).stem}.png"
        scores = plot_sample_histograms(
            sample,
            output_path=out_file,
            overlay_regions=not args.global_only,
            gt_band_width=args.gt_band_width,
            shadow_v_threshold=args.shadow_threshold,
            show=args.show,
        )
        for ch, val in scores.items():
            all_scores.setdefault(ch, []).append(val)

        best_ch = max(scores.items(), key=lambda kv: kv[1])
        print(
            f"[{sample.image_id:02d}] {sample.filename:<13} ({sample.crop:<10}) -> "
            f"{out_file.relative_to(PROJECT_ROOT)} | maior separabilidade GT/fundo: "
            f"{best_ch[0]} (Fisher={best_ch[1]:.3f})"
        )

    if len(image_ids) > 1:
        print("\nSeparabilidade média (índice de Fisher: faixa GT vs. fundo) por canal:")
        ranked = sorted(
            ((ch, float(np.mean(vals))) for ch, vals in all_scores.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for ch, mean_fisher in ranked:
            print(f"  - {ch:<8}: {mean_fisher:.4f}")


if __name__ == "__main__":
    main()
