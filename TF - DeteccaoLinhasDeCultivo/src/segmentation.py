"""Integrante 2 (Pedro): segmentação por limiarização + morfologia matemática.

As funções ``limiar_otsu``, ``limiar_adaptativo`` e ``aplicar_morfologia`` foram
copiadas sem mudança de comportamento do notebook ``Trabalho final.ipynb`` do
Integrante 2, para que o pipeline possa importá-las como módulo. Os parâmetros
padrão são os escolhidos por ele no notebook.

Contrato:
    entrada  processed_u8  uint8 (H, W), [0, 255]   (src.preprocessing.preprocess_image)
    saída    mask          uint8 (H, W), {0, 255}, vegetação = 255
"""

from __future__ import annotations

import cv2
import numpy as np


def limiar_otsu(gray_u8: np.ndarray) -> tuple[np.ndarray, float]:
    """Otsu: um único limiar T que maximiza a variância entre as classes."""
    thr, mask = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, float(thr)


def limiar_adaptativo(
    gray_u8: np.ndarray,
    block_size: int = 51,
    c: float = -5.0,
    metodo: str = "gaussian",
) -> np.ndarray:
    """Limiar local: média (ou média gaussiana) da janela block_size x block_size menos C."""
    bs = block_size if block_size % 2 == 1 else block_size + 1
    bs = max(3, bs)
    modo = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if metodo == "gaussian"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(gray_u8, 255, modo, cv2.THRESH_BINARY, bs, c)


def aplicar_morfologia(
    mask_u8: np.ndarray,
    open_size: int = 5,
    close_kx: int = 5,
    close_ky: int = 15,
    open_shape: int = cv2.MORPH_ELLIPSE,
    close_shape: int = cv2.MORPH_RECT,
) -> np.ndarray:
    """Abertura (remove ruído isolado) seguida de fechamento (conecta falhas na fileira)."""
    out = mask_u8.copy()
    if open_size > 0:
        se_open = cv2.getStructuringElement(open_shape, (open_size, open_size))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, se_open, iterations=1)
    if close_kx > 0 and close_ky > 0:
        se_close = cv2.getStructuringElement(close_shape, (close_kx, close_ky))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, se_close, iterations=1)
    return out


def segment_vegetation(
    processed_u8: np.ndarray,
    method: str = "otsu",
    morphology: bool = True,
) -> np.ndarray:
    """Interface usada pelo Integrante 3 (``src/evaluate_lines.py``).

    method: ``"otsu"`` (escolha final do Integrante 2) ou ``"adaptive"``
    (adaptativo gaussiano, janela 51, C = -5).
    """
    assert processed_u8.ndim == 2 and processed_u8.dtype == np.uint8
    if method == "otsu":
        mask, _ = limiar_otsu(processed_u8)
    elif method == "adaptive":
        mask = limiar_adaptativo(processed_u8)
    else:
        raise ValueError(f"method inválido: {method!r}")
    return aplicar_morfologia(mask) if morphology else mask
