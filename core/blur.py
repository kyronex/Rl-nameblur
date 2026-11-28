# core/blur.py
import logging
import cv2
import numpy as np
from config import cfg

log = logging.getLogger("core.blur")

# ─────────────────────────────────────────
# PIXELISATION
# ─────────────────────────────────────────

def _pixelate_roi_copy(src, dst, x1, y1, x2, y2, pixel_size):
    """Pixelate une zone alignée sur la grille globale, de src vers dst."""
    h, w = src.shape[:2]
    pixel_size = max(2, int(pixel_size))
    ax1 = max(0, (x1 // pixel_size) * pixel_size)
    ay1 = max(0, (y1 // pixel_size) * pixel_size)
    ax2 = min(w, ((x2 + pixel_size - 1) // pixel_size) * pixel_size)
    ay2 = min(h, ((y2 + pixel_size - 1) // pixel_size) * pixel_size)
    if ax2 <= ax1 or ay2 <= ay1:
        return

    src_roi = src[ay1:ay2, ax1:ax2]
    if src_roi.size == 0:
        return
    small_w = max(1, (src_roi.shape[1] + pixel_size - 1) // pixel_size)
    small_h = max(1, (src_roi.shape[0] + pixel_size - 1) // pixel_size)
    small = cv2.resize(src_roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    dst_roi = dst[ay1:ay2, ax1:ax2]
    cv2.resize(small, (dst_roi.shape[1], dst_roi.shape[0]),
               dst=dst_roi, interpolation=cv2.INTER_NEAREST)

# ─────────────────────────────────────────
# SNAP / MERGE RECTANGLES
# ─────────────────────────────────────────

def _snap_to_grid(x, y, w, h, grid=8):
    """Aligne le rectangle sur une grille fixe pour éviter le scintillement."""
    sx = (x // grid) * grid
    sy = (y // grid) * grid
    # Étendre w/h pour compenser le snap
    sw = w + (x - sx)
    sh = h + (y - sy)
    # Arrondir w/h au multiple supérieur
    sw = ((sw + grid - 1) // grid) * grid
    sh = ((sh + grid - 1) // grid) * grid
    return sx, sy, sw, sh

def _rects_merge_adjacent(rects, gap=20):
    """
    Fusion simple de rectangles proches / chevauchants.
    Objectif: réduire le nombre de ROI traitées.
    """
    if not rects:
        return []
    # copie mutable
    rects = [tuple(map(int, r)) for r in rects]
    changed = True
    while changed:
        changed = False
        new_rects = []
        used = [False] * len(rects)
        for i in range(len(rects)):
            if used[i]:
                continue
            xi, yi, wi, hi = rects[i]
            x2i = xi + wi
            y2i = yi + hi
            # construire un groupe qu'on fusionne
            cur_x1, cur_y1, cur_x2, cur_y2 = xi, yi, x2i, y2i
            used[i] = True
            for j in range(i + 1, len(rects)):
                if used[j]:
                    continue
                xj, yj, wj, hj = rects[j]
                x2j = xj + wj
                y2j = yj + hj
                # Test "proche" : rectangles qui se touchent/chevauchent à gap près
                # Si gap=0 => fusion seulement si chevauchement.
                intersects_or_close = not (
                    cur_x2 < xj - gap or x2j < cur_x1 - gap or
                    cur_y2 < yj - gap or y2j < cur_y1 - gap
                )
                if intersects_or_close:
                    # union bounding box
                    cur_x1 = min(cur_x1, xj)
                    cur_y1 = min(cur_y1, yj)
                    cur_x2 = max(cur_x2, x2j)
                    cur_y2 = max(cur_y2, y2j)
                    used[j] = True
                    changed = True
            new_rects.append((cur_x1, cur_y1, cur_x2 - cur_x1, cur_y2 - cur_y1))
        rects = new_rects
    return rects

# ─────────────────────────────────────────
# FONCTION PRINCIPALE
# ─────────────────────────────────────────

def apply_blur(src, dst, rects):
    """Floute les rectangles en lisant uniquement src et en écrivant uniquement dst.

    Le drapeau NumPy writeable=False posé à la capture est la protection principale
    de l'immuabilité. La garde dst/src est une assertion défensive journalisée;
    le contrat reste la lecture depuis src et l'écriture dans dst.

    rects : liste de (x, y, w, h).
    """
    if not dst.flags.writeable:
        log.error("apply_blur ignoré : dst n'est pas modifiable")
        return
    if np.may_share_memory(dst, src):
        log.error("apply_blur ignoré : src et dst peuvent partager leur mémoire")
        return
    if not rects:
        return
    blur_mode     = cfg.get("blur.mode",       "pixelate")
    pixel_size    = cfg.get("blur.pixel_size",  15)
    kernel_size   = cfg.get("blur.kernel_size", 31)
    margin        = cfg.get("blur.margin",       0)
    grid          = cfg.get("blur.snap_grid",    8)
    # NEW: param fusion/skip (facultatif, sinon defaults)
    merge_gap     = cfg.get("blur.merge_gap",  20)      # combien d'espace entre zones pour fusionner
    min_roi_area  = cfg.get("blur.min_roi_area", 80)     # ignore les micro-ROIs
    enable_merge  = cfg.get("blur.merge_rects", True)

    h_frame, w_frame = src.shape[:2]
    # 1) préparation rectangles + marge + snap + clamp
    input_rects = rects
    rects = []
    for (x, y, w, h) in input_rects:
        if margin:
            x -= margin
            y -= margin
            w += margin * 2
            h += margin * 2
        if grid > 1:
            x, y, w, h = _snap_to_grid(x, y, w, h, grid)
        # Clamp
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w_frame, int(x + w))
        y2 = min(h_frame, int(y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) * (y2 - y1) < min_roi_area:
            continue
        rects.append((x1, y1, x2 - x1, y2 - y1))
    if not rects:
        return
    # 2) merge pour réduire le nombre de ROI
    if enable_merge and len(rects) > 1:
        rects = _rects_merge_adjacent(rects, gap=merge_gap)
    if not rects:
        return
    # 3) application blur
    if blur_mode == "pixelate":
        for (x1, y1, w, h) in rects:
            x2 = x1 + w
            y2 = y1 + h
            _pixelate_roi_copy(src, dst, x1, y1, x2, y2, pixel_size)
    elif blur_mode == "box":
        ksize = (kernel_size   | 1)  # impair
        # still ROI-based (box blur n'a pas un "full" aussi simple sans coût)
        for (x1, y1, w, h) in rects:
            src_roi = src[y1:y1+h, x1:x1+w]
            dst_roi = dst[y1:y1+h, x1:x1+w]
            if src_roi.size:
                cv2.blur(src_roi, (ksize, ksize), dst=dst_roi)
    elif blur_mode == "fill":
        fill_color = cfg.get("blur.fill_color", [80, 80, 80])
        for (x1, y1, w, h) in rects:
            dst[y1:y1+h, x1:x1+w] = fill_color
    else:
        # gaussian
        ksize = (kernel_size   | 1)
        for (x1, y1, w, h) in rects:
            src_roi = src[y1:y1+h, x1:x1+w]
            dst_roi = dst[y1:y1+h, x1:x1+w]
            if src_roi.size:
                cv2.GaussianBlur(src_roi, (ksize, ksize), 0, dst=dst_roi)
