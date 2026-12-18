""" extração das linhas de cultivo a partir da máscara binária.

    entrada  mask   uint8 (H, W), {0, 255}, vegetação = 255     
    saída    lines  float array (M, 4), uma reta por linha [x1, y1, x2, y2],
                    em pixels da imagem original, com y1 < y2

1. ``detect_lines_hough``: transformada de Hough
   Cada pixel branco vota em todas as retas (rho, theta) que passam por ele.
   Problema: cada fileira é procurada sozinha, e retas que atravessam de uma
   fileira para outra também recebem muitos votos.

2. ``detect_lines_vanishing`` : ponto de fuga + perfil + regressão.
   As fileiras são paralelas no campo, então na foto elas convergem para um
   mesmo ponto de fuga (vx, vy). Toda reta que sai desse ponto pode ser descrita
   por um único número, a inclinação ``u = dx/dy``. O algoritmo:
     a) descarta o topo da foto (horizonte, fileiras coladas);
     b) testa uma grade de pontos de fuga; para cada um, faz o histograma de ``u``
        dos pixels brancos ("projeção vertical corrigida pela perspectiva") e
        fica com o ponto que deixa o perfil mais contrastado (variância/média²);
     c) cada pico do perfil é uma fileira;
     d) refina cada fileira por mínimos quadrados (x = a*y + b) nos pixels
        próximos ao pico.
   É uma votação como a Hough, mas todas as fileiras votam juntas num mesmo
   ponto de fuga.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np


# retas na forma x = a*y + b
def clip_line(a: float, b: float, width: int, height: int) -> Optional[np.ndarray]:
    """Reta x = a*y + b -> segmento [x1, y1, x2, y2] dentro da imagem (ou None).

    Usei x em função de y porque as fileiras são quase verticais na foto """
    xmax, ymax = width - 1.0, height - 1.0
    ys = [0.0, ymax]
    if abs(a) > 1e-9:
        ys += [(0.0 - b) / a, (xmax - b) / a]
    eps = 1e-6
    pts = [(a * y + b, y) for y in ys
           if -eps <= y <= ymax + eps and -eps <= a * y + b <= xmax + eps]
    if len(pts) < 2:
        return None
    pts.sort(key=lambda p: p[1])
    seg = np.array([*pts[0], *pts[-1]], dtype=float)
    return seg if seg[3] - seg[1] > 1.0 else None


def segment_to_ab(seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Segmento(s) [x1, y1, x2, y2] -> coeficientes (a, b) de x = a*y + b."""
    seg = np.asarray(seg, dtype=float)
    a = (seg[..., 2] - seg[..., 0]) / (seg[..., 3] - seg[..., 1] + 1e-9)
    return a, seg[..., 0] - a * seg[..., 1]


def line_angle_deg(seg: np.ndarray) -> np.ndarray:
    """Ângulo em graus em relação à vertical.

    0 = vertical; positivo = a ponta de baixo está à direita da ponta de cima
    (fileiras do lado direito da foto); negativo = fileiras do lado esquerdo.
    """
    seg = np.asarray(seg, dtype=float)
    return np.degrees(np.arctan2(seg[..., 2] - seg[..., 0], seg[..., 3] - seg[..., 1]))


def x_at(seg: np.ndarray, y: float) -> np.ndarray:
    """Coordenada x da reta do segmento na altura y (pode cair fora da foto)."""
    a, b = segment_to_ab(seg)
    return a * y + b


# transformada de Hough
@dataclass(frozen=True)
class HoughConfig:
    top_frac: float = 0.12       # fração do topo descartada (horizonte)
    rho_step: float = 1.0        # resolução de rho (px)
    theta_step_deg: float = 1.0  # resolução de theta (graus)
    votes: int = 150             # mínimo de votos
    max_lines: int = 7
    min_sep_px: float = 60.0     # distância média mínima entre duas retas aceitas
    min_sep_deg: float = 10.0
    max_angle_deg: float = 75.0  # descarta retas quase horizontais


def detect_lines_hough(mask: np.ndarray, cfg: HoughConfig = HoughConfig()) -> np.ndarray:
    """Hough padrão sobre a máscara. Retorna (M, 4).

    As retas vêm ordenadas por votos. Uma fileira larga gera várias retas quase
    iguais, então só aceitamos uma reta nova se ela estiver longe das já aceitas.
    """
    h, w = mask.shape
    top = int(round(cfg.top_frac * h))
    roi = np.ascontiguousarray(mask[top:])
    found = cv2.HoughLines(roi, cfg.rho_step, np.deg2rad(cfg.theta_step_deg), cfg.votes)
    accepted: list = []
    if found is None:
        return np.zeros((0, 4))
    t = np.linspace(0, 1, 9)[:, None]
    for rho, theta in found.reshape(-1, 2):
        if len(accepted) == cfg.max_lines:
            break
        if abs(np.cos(theta)) < 1e-3:                       # reta horizontal
            continue
        # rho = x cos(theta) + y' sin(theta), com y' = y - top  ->  x = a*y + b
        a = -np.tan(theta)
        b = rho / np.cos(theta) - a * top
        if abs(np.degrees(np.arctan(a))) > cfg.max_angle_deg:
            continue
        seg = clip_line(a, b, w, h)
        if seg is None:
            continue
        sample = seg[:2] * (1 - t) + seg[2:] * t
        repeated = any(
            point_line_distance(sample, s).mean() < cfg.min_sep_px
            and abs(line_angle_deg(seg) - line_angle_deg(s)) < cfg.min_sep_deg
            for s in accepted
        )
        if not repeated:
            accepted.append(seg)
    return np.array(accepted).reshape(-1, 4)


def point_line_distance(points: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Distância perpendicular de cada ponto (x, y) à reta que passa pelo segmento."""
    seg = np.asarray(seg, dtype=float)
    d = seg[2:] - seg[:2]
    d = d / np.linalg.norm(d)
    q = np.asarray(points, dtype=float) - seg[:2]
    return np.abs(q[:, 0] * d[1] - q[:, 1] * d[0])


# ponto de fuga + perfil + regressão
@dataclass(frozen=True)
class VanishingConfig:
    top_frac: float = 0.12            # fração do topo descartada (horizonte)
    sample_step: int = 2              # usa 1 a cada 2 pixels em x e em y (4x mais rápido)
    # grade de pontos de fuga, em frações da largura/altura (vy < 0: acima da foto)
    vx_range: Tuple[float, float] = (0.35, 0.70)
    vy_range: Tuple[float, float] = (-0.45, 0.08)
    coarse_step_px: int = 32          # busca grossa ...
    fine_step_px: int = 8             # ... e refinamento em volta do melhor ponto
    # perfil na variável u = dx/dy (inclinação da reta que sai do ponto de fuga)
    u_lim: float = 4.0
    du: float = 0.01
    smooth_sigma_u: float = 0.015
    min_visible: float = 0.12         # ignora retas que quase não aparecem na foto
    # picos
    peak_min_dist_u: float = 0.35
    peak_rel_height: float = 0.45     # fração do percentil 95 do perfil
    # periodicidade: no campo as fileiras têm o mesmo espaçamento, então na variável u
    # elas formam um "pente" u_c + k*delta (k = -rows_per_side..rows_per_side)
    periodic: bool = True
    rows_per_side: int = 2
    spacing_range: Tuple[float, float] = (0.5, 1.7)
    spacing_step: float = 0.01
    anchor_max_dist_u: float = 0.5   # a fileira central fica perto do meio da base
    comb_tol: float = 0.25           # aceita pico a até comb_tol*delta da posição do pente
    # regressão
    regression: bool = True
    band_u: float = 0.08              # pixels a menos de band_u do pico entram na regressão
    vp_weight: float = 0.03           # peso do ponto de fuga como "pixel extra" na regressão
    max_angle_deg: float = 75.0


@dataclass
class VanishingDetails:
    """Informações intermediárias, úteis para figuras do relatório."""

    vp: Tuple[float, float]
    u_centers: np.ndarray
    profile: np.ndarray
    peaks_u: np.ndarray
    top: int
    spacing_u: Optional[float] = None
    score_grid: Optional[np.ndarray] = field(default=None, repr=False)


def _profile(xs, ys, vx, vy, top, height, width, cfg: VanishingConfig, centers):
    """Perfil de cobertura de vegetação ao longo das retas que saem de (vx, vy).

    Para cada reta (bin de u) devolve:
      - cover: fração dos pixels da reta (dentro da foto e abaixo de ``top``) que são vegetação;
      - visible: fração das linhas da imagem em que a reta aparece dentro da foto.
    Cada pixel pesa (H-1-vy)/(y-vy): perto do ponto de fuga as fileiras ficam finas,
    e esse peso compensa a perspectiva (cada linha da imagem conta igual).
    """
    dy = ys - vy
    u = (xs - vx) / dy
    k = np.floor((u + cfg.u_lim) / cfg.du).astype(int)
    ok = (k >= 0) & (k < len(centers))
    base = height - 1 - vy
    green = np.bincount(k[ok], weights=(base / dy[ok]), minlength=len(centers))
    green *= cfg.sample_step ** 2 / (cfg.du * base)      # -> "linhas da imagem cobertas"

    # quantas linhas da imagem (de top até H-1) cada reta atravessa antes de sair pela lateral
    with np.errstate(divide="ignore"):
        lim = np.where(centers > 0, (width - 1 - vx) / centers,
                       np.where(centers < 0, -vx / centers, np.inf))
    y_end = np.minimum(height - 1, vy + lim)
    visible = np.clip(y_end - top + 1, 0, None)

    sig = cfg.smooth_sigma_u / cfg.du
    smooth = lambda v: cv2.GaussianBlur(v.reshape(1, -1).astype(np.float64), (0, 0), sig).ravel()
    green, visible = smooth(green), smooth(visible)
    cover = green / np.maximum(visible, 1.0)
    return cover, visible / (height - top)


def _score(cover, vis, min_visible):
    """Contraste do perfil: variância / média², ponderada pela parte visível."""
    ok = vis > min_visible
    if ok.sum() < 5:
        return -1.0
    m = np.average(cover[ok], weights=vis[ok])
    if m <= 0:
        return -1.0
    return float(np.average((cover[ok] - m) ** 2, weights=vis[ok]) / m ** 2)


def estimate_vanishing_point(xs, ys, top, height, width, cfg: VanishingConfig, centers):
    """Busca em grade (grossa e depois fina) do ponto de fuga de perfil mais contrastado."""
    vy_max = min(cfg.vy_range[1] * height, top - 10)

    def search(vx_vals, vy_vals):
        best, best_vp = -np.inf, None
        for vy in vy_vals:
            if vy >= top - 5:
                continue
            for vx in vx_vals:
                c, v = _profile(xs, ys, vx, vy, top, height, width, cfg, centers)
                s = _score(c, v, cfg.min_visible)
                if s > best:
                    best, best_vp = s, (float(vx), float(vy))
        return best_vp

    vx0, vx1 = cfg.vx_range[0] * width, cfg.vx_range[1] * width
    vy0 = cfg.vy_range[0] * height
    vp = search(np.arange(vx0, vx1 + 1, cfg.coarse_step_px),
                np.arange(vy0, vy_max + 1, cfg.coarse_step_px))
    if vp is None:
        return None
    c, f = cfg.coarse_step_px, cfg.fine_step_px
    return search(np.arange(vp[0] - c, vp[0] + c + 1, f),
                  np.arange(vp[1] - c, min(vp[1] + c, vy_max) + 1, f))


def find_peaks(profile: np.ndarray, min_dist_bins: int, rel_height: float) -> list:
    """Máximos do perfil: pega o maior, apaga a vizinhança e repete."""
    p = profile.copy()
    if p.max() <= 0:
        return []
    cut = rel_height * np.percentile(p[p > 0], 95)
    peaks = []
    while p.max() > cut:
        i = int(np.argmax(p))
        # na borda da região apagada o valor é alto, mas não é um máximo de verdade
        if 0 < i < len(p) - 1 and p[i - 1] > 0 and p[i + 1] > 0:
            peaks.append(i)
        p[max(0, i - min_dist_bins):i + min_dist_bins + 1] = 0
    return sorted(peaks)


def periodic_peaks(profile, centers, peaks, u_target, cfg: VanishingConfig):
    """Escolhe, entre os picos, os que formam um pente igualmente espaçado.

    Testa cada pico perto do meio da base como fileira central (âncora) e cada
    espaçamento delta. A nota é a soma do perfil nas posições âncora + k*delta.
    Picos que caem entre duas fileiras ficam de fora.
    Retorna (índices dos picos escolhidos, delta) ou (peaks, None) se não der.
    """
    if not peaks:
        return peaks, None
    du = centers[1] - centers[0]
    peaks = np.asarray(peaks)
    anchors = [i for i in peaks if abs(centers[i] - u_target) <= cfg.anchor_max_dist_u]
    if not anchors:
        anchors = [int(peaks[np.argmin(np.abs(centers[peaks] - u_target))])]
    ks = np.arange(-cfg.rows_per_side, cfg.rows_per_side + 1)
    best, best_a, best_d = -1.0, None, None
    for a in anchors:
        for delta in np.arange(cfg.spacing_range[0], cfg.spacing_range[1] + 1e-9, cfg.spacing_step):
            win = max(1, int(round(0.1 * delta / du)))
            score = 0.0
            for k in ks:
                j = int(round((centers[a] + k * delta - centers[0]) / du))
                if 0 <= j < len(profile):
                    score += profile[max(0, j - win):j + win + 1].max()
            if score > best:
                best, best_a, best_d = score, a, delta
    chosen = []
    for k in ks:
        target = centers[best_a] + k * best_d
        dist = np.abs(centers[peaks] - target)
        i = int(np.argmin(dist))
        if dist[i] <= cfg.comb_tol * best_d and peaks[i] not in chosen:
            chosen.append(int(peaks[i]))
    return sorted(chosen), best_d


def fit_line(xs, ys, weights, vp, vp_weight):
    """Mínimos quadrados ponderados de x = a*y + b nos pixels de uma fileira.

    O ponto de fuga entra como um ponto extra de peso pequeno: sem ele, uma
    fileira com poucas plantas visíveis poderia girar para qualquer lado.
    """
    x = np.append(xs, vp[0]).astype(float)
    y = np.append(ys, vp[1]).astype(float)
    w = np.append(weights, vp_weight * weights.sum())
    my, mx = np.average(y, weights=w), np.average(x, weights=w)
    a = np.sum(w * (y - my) * (x - mx)) / np.sum(w * (y - my) ** 2)
    return a, mx - a * my


def detect_lines_vanishing(
    mask: np.ndarray,
    cfg: VanishingConfig = VanishingConfig(),
    return_details: bool = False,
):
    """Máscara binária -> fileiras (M, 4). Ver a explicação no topo do arquivo."""
    h, w = mask.shape
    top = int(round(cfg.top_frac * h))
    s = cfg.sample_step
    ys, xs = np.nonzero(mask[top::s, ::s])
    ys, xs = (ys * s + top).astype(float), (xs * s).astype(float)
    centers = -cfg.u_lim + cfg.du * (np.arange(int(round(2 * cfg.u_lim / cfg.du))) + 0.5)
    empty = np.zeros((0, 4))
    if len(ys) < 50:                                     # quase nenhuma vegetação
        return (empty, None) if return_details else empty

    vp = estimate_vanishing_point(xs, ys, top, h, w, cfg, centers)
    if vp is None:
        return (empty, None) if return_details else empty
    vx, vy = vp
    cover, vis = _profile(xs, ys, vx, vy, top, h, w, cfg, centers)
    prof = np.where(vis > cfg.min_visible, cover, 0.0)
    peaks = find_peaks(prof, int(round(cfg.peak_min_dist_u / cfg.du)), cfg.peak_rel_height)
    spacing = None
    if cfg.periodic:
        u_target = (w / 2 - vx) / (h - 1 - vy)           # reta que chega ao meio da base
        peaks, spacing = periodic_peaks(prof, centers, peaks, u_target, cfg)

    u_px = (xs - vx) / (ys - vy)
    weight = (h - 1 - vy) / (ys - vy)
    lines = []
    for i in peaks:
        a, b = centers[i], vx - centers[i] * vy          # reta do ponto de fuga até o pico
        near = np.abs(u_px - centers[i]) < cfg.band_u
        if cfg.regression and near.sum() > 50:
            a, b = fit_line(xs[near], ys[near], weight[near], vp, cfg.vp_weight)
        if abs(np.degrees(np.arctan(a))) > cfg.max_angle_deg:
            continue
        seg = clip_line(a, b, w, h)
        if seg is not None:
            lines.append(seg)
    lines = np.array(lines).reshape(-1, 4)
    if not return_details:
        return lines
    return lines, VanishingDetails(vp=vp, u_centers=centers, profile=prof,
                                   peaks_u=centers[peaks], top=top, spacing_u=spacing)


# Pós-processamento 
def select_central_rows(lines: np.ndarray, width: int, height: int, per_side: int = 2) -> np.ndarray:
    """Mantém a fileira central e ``per_side`` vizinhas de cada lado.

    O ground truth do CRDLD anota exatamente 5 fileiras (central + 2 de cada lado),
    então detecções além delas não podem ser conferidas. A central é a que cruza a
    base da imagem mais perto do meio; as vizinhas são ordenadas pela inclinação.
    """
    if len(lines) == 0:
        return lines
    base = x_at(lines, height - 1)
    order = np.argsort(line_angle_deg(lines))         # da esquerda para a direita
    lines, base = lines[order], base[order]
    c = int(np.argmin(np.abs(base - width / 2)))
    return lines[max(0, c - per_side):c + per_side + 1]


def draw_lines(image_bgr: np.ndarray, gt_polylines=None, det: Optional[np.ndarray] = None,
               center_label: str = "center_row") -> np.ndarray:
    """Sobreposição: verde = ground truth (vermelho = central), amarelo = detectadas."""
    canvas = image_bgr.copy()
    if gt_polylines is not None:
        for label, pts in gt_polylines:
            color = (40, 40, 255) if label == center_label else (80, 255, 0)
            cv2.polylines(canvas, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)],
                          False, color, 6, cv2.LINE_AA)
    if det is not None:
        for sgm in np.rint(det).astype(int).tolist():
            cv2.line(canvas, (sgm[0], sgm[1]), (sgm[2], sgm[3]), (0, 230, 255), 3, cv2.LINE_AA)
    return canvas
