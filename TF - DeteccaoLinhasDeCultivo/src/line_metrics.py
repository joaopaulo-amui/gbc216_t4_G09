"""métricas das linhas detectadas contra o ground truth

O ground truth vem do loader (``src.loader.load_sample``): cada
fileira é uma polilinha de 2 a 4 pontos (x, y), da base para o horizonte, com
rótulo ``center_row``, ``left_row_1``, ``left_row_2``, ``right_row_1`` ou ``right_row_2``.

Métricas (todas medidas só abaixo de ``top``, a mesma faixa que o detector usa):

- erro angular: diferença entre o ângulo da reta detectada e o da reta ajustada
  à fileira anotada (graus);
- erro de posição: distância perpendicular média dos pontos da fileira anotada
  até a reta detectada (pixels);
- acerto: erro angular <= ``tol_deg`` E erro de posição <= ``tol_px``, com
  casamento um para um (cada fileira anotada casa com no máximo uma detectada);
- precisão = acertos / detectadas, revocação = acertos / anotadas, F1;
- fileira central (a que um robô seguiria): erro sem tolerância, comparando a
  ``center_row`` anotada com a detecção mais próxima dela na base da imagem.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.line_detection import clip_line, line_angle_deg, point_line_distance, x_at

Polyline = Tuple[str, np.ndarray]   # (rótulo, pontos (N, 2) em (x, y))

TOL_DEG = 5.0          # tolerância angular de um acerto
TOL_PX = 20.0          # tolerância de posição de um acerto (imagem 1280 x 720)
CENTER_OK_DEG = 2.0    # fileira central "boa o bastante para seguir"
CENTER_OK_PX = 30.0


# Conversão do ground truth 
def gt_polylines(sample) -> List[Polyline]:
    """``CropRowSample`` (src.loader) -> lista de (rótulo, pontos)."""
    return [(row.label, np.asarray(row.points, dtype=float)) for row in sample.rows]


def densify(points: np.ndarray, step: float = 2.0) -> np.ndarray:
    """Amostra a polilinha a cada ~``step`` pixels."""
    out = []
    for p, q in zip(points[:-1], points[1:]):
        n = max(2, int(np.ceil(np.linalg.norm(q - p) / step)))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(p * (1 - t) + q * t)
    out.append(points[-1:])
    return np.concatenate(out)


def fit_segment(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Reta de mínimos quadrados totais (direção de maior variância) -> segmento na imagem."""
    c = points.mean(axis=0)
    d = np.linalg.svd(points - c, full_matrices=False)[2][0]
    if abs(d[1]) < 1e-9:
        d = np.array([1e-9, 1.0])
    a = d[0] / d[1]                                  # x = a*y + b
    seg = clip_line(a, c[0] - a * c[1], width, height)
    return seg if seg is not None else np.r_[c - 50 * d, c + 50 * d]


def gt_reference(polys: Sequence[Polyline], top: int, width: int, height: int):
    """Para cada fileira anotada: pontos densos abaixo de ``top`` e a reta ajustada a eles."""
    ref = []
    for label, pts in polys:
        dense = densify(pts)
        low = dense[dense[:, 1] >= top]
        if len(low) < 5:                             # fileira quase toda acima do corte
            low = dense
        ref.append((label, low, fit_segment(low, width, height)))
    return ref


# Casamento e métricas da imagem
def match(ref, det: np.ndarray, tol_deg: float = TOL_DEG, tol_px: float = TOL_PX):
    """Casamento guloso um para um, do par mais próximo para o mais distante.

    Retorna lista de (índice no gt, índice no det, erro angular, erro de posição).
    """
    cand = []
    for i, (_, pts, seg) in enumerate(ref):
        for j, d in enumerate(det):
            e_ang = float(abs(line_angle_deg(seg) - line_angle_deg(d)))
            e_pos = float(point_line_distance(pts, d).mean())
            if e_ang <= tol_deg and e_pos <= tol_px:
                cand.append((e_pos, e_ang, i, j))
    pairs, used_g, used_d = [], set(), set()
    for e_pos, e_ang, i, j in sorted(cand):
        if i not in used_g and j not in used_d:
            pairs.append((i, j, e_ang, e_pos))
            used_g.add(i)
            used_d.add(j)
    return pairs


def evaluate_image(polys: Sequence[Polyline], det: np.ndarray, width: int, height: int,
                   top: int, tol_deg: float = TOL_DEG, tol_px: float = TOL_PX) -> Dict:
    """Métricas de uma imagem (contagens + erros), prontas para ``summarize``."""
    det = np.asarray(det, dtype=float).reshape(-1, 4)
    ref = gt_reference(polys, top, width, height)
    pairs = match(ref, det, tol_deg, tol_px)
    labels = [r[0] for r in ref]
    r = dict(
        n_gt=len(ref), n_det=len(det), tp=len(pairs),
        ang_errors=[p[2] for p in pairs], pos_errors=[p[3] for p in pairs],
        hit_labels=sorted(labels[p[0]] for p in pairs),
    )
    c = labels.index("center_row") if "center_row" in labels else \
        int(np.argmin(np.abs(x_at(np.array([g[2] for g in ref]), height - 1) - width / 2)))
    g = ref[c][2]
    if len(det):
        j = int(np.argmin(np.abs(x_at(det, height - 1) - x_at(g, height - 1))))
        r["center_ang"] = float(abs(line_angle_deg(det[j]) - line_angle_deg(g)))
        r["center_px"] = float(abs(x_at(det[j], height - 1) - x_at(g, height - 1)))
    else:
        r["center_ang"], r["center_px"] = 90.0, float(width)
    r["center_ok"] = bool(r["center_ang"] <= CENTER_OK_DEG and r["center_px"] <= CENTER_OK_PX)
    return r


def summarize(results: Sequence[Dict]) -> Dict[str, float]:
    """Junta várias imagens: soma acertos/detectadas/anotadas e só depois divide."""
    tp = sum(r["tp"] for r in results)
    nd = sum(r["n_det"] for r in results)
    ng = sum(r["n_gt"] for r in results)
    ang = np.concatenate([r["ang_errors"] for r in results]) if tp else np.array([np.nan])
    pos = np.concatenate([r["pos_errors"] for r in results]) if tp else np.array([np.nan])
    c_ang = np.array([r["center_ang"] for r in results])
    c_px = np.array([r["center_px"] for r in results])
    return {
        "precisao": tp / max(nd, 1),
        "revocacao": tp / max(ng, 1),
        "F1": 2 * tp / max(nd + ng, 1),
        "erro_ang_medio_acertos": float(np.mean(ang)),
        "erro_pos_medio_acertos": float(np.mean(pos)),
        "central_ang_mediana": float(np.median(c_ang)),
        "central_px_mediana": float(np.median(c_px)),
        "central_ok": float(np.mean([r["center_ok"] for r in results])),
    }
