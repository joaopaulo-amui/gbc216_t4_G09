"""avaliação de ponta a ponta nas 15 imagens + figuras do relatório.

Fluxo:

    load_sample (Integrante 1) -> preprocess_image (Integrante 1)
    -> SEGMENTER (Integrante 2, src.segmentation)
    -> detect_lines_* (Integrante 3) -> métricas contra o ground truth

Saídas:
    metricas_configuracoes.csv   uma linha por configuração (ablação)
    metricas_por_imagem.csv      método completo, uma linha por imagem
    overlays/Imagem_k.jpg        sobreposição GT x detecção, método completo
    fig_*.png                    figuras para o relatório e os slides
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.line_detection import (
    HoughConfig, VanishingConfig, detect_lines_hough, detect_lines_vanishing,
    draw_lines, select_central_rows,
)
from src.line_metrics import TOL_DEG, TOL_PX, evaluate_image, gt_polylines, summarize
from src.loader import PROJECT_ROOT, load_all_samples
from src.preprocessing import PreprocessConfig, preprocess_image

# Segmentação do Integrante 2 (funções copiadas do notebook dele para src/segmentation.py)
from src.segmentation import segment_vegetation as SEGMENTER

OUT_DIR = PROJECT_ROOT / "results" / "integrante3"
VP_CFG = VanishingConfig()
HOUGH_CFG = HoughConfig()
TOP = int(round(VP_CFG.top_frac * 720))          # faixa avaliada: abaixo do corte do horizonte

# Cores (paleta categórica validada: slot 1 azul, slot 2 laranja)
C_METHOD, C_CONTROL = "#257de0", "#f47230"


# Configurações comparadas (ablação)

def make_configs() -> Dict[str, Dict]:
    """nome -> {mapa, limiar, morfologia, detector}. A primeira é o controle."""
    from dataclasses import replace
    vp = lambda **kw: (lambda m: detect_lines_vanishing(m, replace(VP_CFG, **kw)))
    hough = lambda m: detect_lines_hough(m, HOUGH_CFG)
    return {
        # pipeline oficial do grupo: Lab -a* (I1) + Otsu + morfologia (I2) + ponto de fuga (I3)
        "Chute fixo (controle)":           dict(detector=None),
        "Hough | Lab | Otsu | morfologia": dict(map="lab_neg_a", thr="otsu", morph=True, detector=hough),
        "Fuga | sem pente periódico":      dict(map="lab_neg_a", thr="otsu", morph=True, detector=vp(periodic=False)),
        "Fuga | sem regressão":            dict(map="lab_neg_a", thr="otsu", morph=True, detector=vp(regression=False)),
        "Fuga | ExG em vez de Lab":        dict(map="exg", thr="otsu", morph=True, detector=vp()),
        "Fuga | adaptativo em vez de Otsu": dict(map="lab_neg_a", thr="adaptive", morph=True, detector=vp()),
        "Fuga | sem morfologia":           dict(map="lab_neg_a", thr="otsu", morph=False, detector=vp()),
        "Fuga | Lab | Otsu | morfologia (completo)": dict(map="lab_neg_a", thr="otsu", morph=True, detector=vp()),
    }


FULL = "Fuga | Lab | Otsu | morfologia (completo)"


def fixed_guess(samples, k: int) -> np.ndarray:
    """Controle: média das fileiras anotadas (por rótulo) nas OUTRAS 14 imagens.

    Não olha a foto. A câmera quase não muda de posição no dataset, então um
    método só é útil se superar esse chute.
    """
    from src.line_detection import clip_line, segment_to_ab
    from src.line_metrics import gt_reference
    acc: Dict[str, List] = {}
    for j, s in enumerate(samples):
        if j == k:
            continue
        for label, _, seg in gt_reference(gt_polylines(s), TOP, s.width, s.height):
            acc.setdefault(label, []).append(segment_to_ab(seg))   # média de (a, b) da reta x = a*y + b
    w, h = samples[k].width, samples[k].height
    segs = [clip_line(*np.mean(v, axis=0), w, h) for v in acc.values()]
    return np.array([sg for sg in segs if sg is not None]).reshape(-1, 4)


def get_mask(sample, map_name: str, thr: str, morph: bool, cache: Dict) -> np.ndarray:
    key = (sample.image_id, map_name, thr, morph)
    if key not in cache:
        pre = preprocess_image(sample.image_bgr, PreprocessConfig(source_map=map_name))
        cache[key] = (pre.processed_u8, SEGMENTER(pre.processed_u8, method=thr, morphology=morph))
    return cache[key][1]


# Execução
def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "overlays").mkdir(exist_ok=True)
    samples = load_all_samples()
    configs = make_configs()
    cache: Dict = {}
    per_cfg: Dict[str, List[Dict]] = {name: [] for name in configs}
    dets: Dict[str, List[np.ndarray]] = {name: [] for name in configs}

    for k, s in enumerate(samples):
        polys = gt_polylines(s)
        for name, c in configs.items():
            if c["detector"] is None:
                det = fixed_guess(samples, k)
            else:
                det = c["detector"](get_mask(s, c["map"], c["thr"], c["morph"], cache))
                det = select_central_rows(det, s.width, s.height)
            dets[name].append(det)
            per_cfg[name].append(evaluate_image(polys, det, s.width, s.height, TOP))
        r = per_cfg[FULL][-1]
        print(f"[{s.image_id:02d}] acertos {r['tp']}/{r['n_gt']}  "
              f"central {r['center_ang']:.2f} graus, {r['center_px']:.1f} px")
        overlay = draw_lines(s.image_bgr, polys, dets[FULL][-1])
        cv2.imwrite(str(OUT_DIR / "overlays" / f"Imagem_{s.image_id}.jpg"), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    # --- tabela da ablação ---
    rows = []
    for name, res in per_cfg.items():
        sm = summarize(res)
        rows.append({"configuracao": name, **{k: round(v, 3) for k, v in sm.items()}})
    write_csv(OUT_DIR / "metricas_configuracoes.csv", rows)
    print("\nConfiguração".ljust(42), "P     R     F1    ang   px    c.ang c.px  c.ok")
    for r in rows:
        print(r["configuracao"].ljust(42),
              " ".join(f"{r[k]:.2f}".ljust(5) for k in
                       ("precisao", "revocacao", "F1", "erro_ang_medio_acertos",
                        "erro_pos_medio_acertos", "central_ang_mediana",
                        "central_px_mediana", "central_ok")))

    # --- tabela por imagem (método completo x controle) ---
    img_rows = []
    for s, r, rc in zip(samples, per_cfg[FULL], per_cfg["Chute fixo (controle)"]):
        img_rows.append({
            "imagem": s.filename, "cultura": s.crop,
            "acertos": r["tp"], "anotadas": r["n_gt"], "detectadas": r["n_det"],
            "F1": round(2 * r["tp"] / max(r["n_det"] + r["n_gt"], 1), 3),
            "F1_chute_fixo": round(2 * rc["tp"] / max(rc["n_det"] + rc["n_gt"], 1), 3),
            "erro_ang_medio": round(float(np.mean(r["ang_errors"])), 2) if r["tp"] else "",
            "erro_pos_medio_px": round(float(np.mean(r["pos_errors"])), 1) if r["tp"] else "",
            "central_ang": round(r["center_ang"], 2), "central_px": round(r["center_px"], 1),
            "central_ok": int(r["center_ok"]), "fileiras_acertadas": " ".join(r["hit_labels"]),
        })
    write_csv(OUT_DIR / "metricas_por_imagem.csv", img_rows)

    make_figures(samples, dets, per_cfg, cache)
    print(f"\nResultados em {OUT_DIR}")


def write_csv(path: Path, rows: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# Figuras
def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_figures(samples, dets, per_cfg, cache) -> None:
    # 1. mosaico das 15 sobreposições
    fig, axes = plt.subplots(5, 3, figsize=(15, 14.5))
    for ax, s, det, r in zip(axes.ravel(), samples, dets[FULL], per_cfg[FULL]):
        ax.imshow(rgb(cv2.resize(draw_lines(s.image_bgr, gt_polylines(s), det), (640, 360))))
        ax.set_title(f"{s.filename}: {r['tp']}/{r['n_gt']} fileiras, central "
                     f"{r['center_ang']:.1f}° / {r['center_px']:.0f} px", fontsize=10)
        ax.axis("off")
    fig.suptitle("Método completo (ponto de fuga + pente + regressão). Verde/vermelho = ground truth "
                 "(vermelho = central), amarelo = detectado", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_mosaico_15_imagens.png", dpi=110)
    plt.close(fig)

    # 2. passo a passo: um caso que funciona (Imagem_0) e um que falha (Imagem_2)
    for k_img, fname in [(0, "fig_passo_a_passo.png"), (2, "fig_falha_otsu_global.png")]:
        s = samples[k_img]
        pre_u8, mask = cache[(s.image_id, "lab_neg_a", "otsu", True)]
        det, d = detect_lines_vanishing(mask, VP_CFG, return_details=True)
        det = select_central_rows(det, s.width, s.height)
        fig = plt.figure(figsize=(15, 9))
        gs = fig.add_gridspec(2, 3)
        panels = [(rgb(s.image_bgr), "1. Imagem original", None),
                  (pre_u8, "2. Mapa Lab -a* pré-processado (Integrante 1)", "gray"),
                  (mask, "3. Máscara: Otsu + morfologia (Integrante 2)", "gray")]
        for i, (im, title, cmap) in enumerate(panels):
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(im, cmap=cmap)
            ax.set_title(title)
            ax.axis("off")
        ax = fig.add_subplot(gs[1, 0:2])
        ax.plot(d.u_centers, d.profile, color=C_METHOD, lw=2)
        for u in d.peaks_u:
            ax.axvline(u, color="#666666", lw=1, ls="--")
        ax.set_xlabel("u = dx/dy da reta que sai do ponto de fuga")
        ax.set_ylabel("fração coberta por vegetação")
        ax.set_title(f"4. Perfil a partir do ponto de fuga ({d.vp[0]:.0f}, {d.vp[1]:.0f}); "
                     f"tracejado = fileiras escolhidas (espaçamento {d.spacing_u:.2f})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5")
        ax = fig.add_subplot(gs[1, 2])
        over = draw_lines(s.image_bgr, gt_polylines(s), det)
        cv2.circle(over, (int(d.vp[0]), int(max(d.vp[1], 4))), 10, (255, 0, 255), -1)
        ax.imshow(rgb(over))
        ax.axhline(d.top, color="white", lw=1, ls=":")
        ax.set_title("5. Resultado (amarelo) x ground truth")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(OUT_DIR / fname, dpi=110)
        plt.close(fig)

    # 3. Hough clássica x ponto de fuga
    ids = [2, 7, 13]
    hough_name = "Hough | Lab | Otsu | morfologia"
    fig, axes = plt.subplots(2, len(ids), figsize=(15, 6.2))
    for col, k in enumerate(ids):
        s = samples[k]
        for row, name in enumerate([hough_name, FULL]):
            r = per_cfg[name][k]
            ax = axes[row, col]
            ax.imshow(rgb(cv2.resize(draw_lines(s.image_bgr, gt_polylines(s), dets[name][k]),
                                     (640, 360))))
            ax.set_title(f"{'Hough clássica' if row == 0 else 'Ponto de fuga'} | {s.filename}: "
                         f"{r['tp']}/{r['n_gt']}", fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_hough_x_fuga.png", dpi=110)
    plt.close(fig)

    # 4. F1 por imagem: método completo x chute fixo
    names = [s.filename.replace(".png", "").replace("Imagem_", "Img ") for s in samples]
    f1 = lambda r: 2 * r["tp"] / max(r["n_det"] + r["n_gt"], 1)
    a = [f1(r) for r in per_cfg[FULL]]
    b = [f1(r) for r in per_cfg["Chute fixo (controle)"]]
    x = np.arange(len(samples))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(x - 0.21, a, 0.4, color=C_METHOD, label="Método completo")
    ax.bar(x + 0.21, b, 0.4, color=C_CONTROL, label="Chute fixo (controle)")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (5 fileiras anotadas)")
    ax.set_title(f"F1 por imagem (acerto: até {TOL_DEG:.0f}° e {TOL_PX:.0f} px)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_f1_por_imagem.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run()
