"""BBVA registration using only stable visual anchors (no OCR or personal data)."""
from dataclasses import dataclass
import math

import cv2
import fitz
import numpy as np

DPI = 145


@dataclass(frozen=True)
class Alignment:
    scale: float
    dx_mm: float
    dy_mm: float
    angle: float  # visual counterclockwise, same convention as preview/export
    inliers: int
    edge_score: float  # structural agreement, NOT a probability
    residual_pt: float

    @property
    def values(self):
        return (self.scale, self.scale, self.dx_mm, self.dy_mm, self.angle)


def reference_anchors(page):
    """Find label area from the digital PDF; never use account values."""
    account = page.search_for("No. de Cuenta")
    customer = page.search_for("No. de Cliente")
    if (page.rotation or len(account) != 1 or len(customer) != 1
            or not page.search_for("BBVA")):
        return None
    labels = account[0] | customer[0]
    if not (250 < labels.x0 < 450 and labels.y1 < 180):
        return None
    cover = bool(page.search_for("Periodo") and page.search_for("Fecha de Corte"))
    # BBVA's fixed logo is common to these layouts. Use only the label-side
    # half of the table, excluding all account/customer numbers and dates.
    logo = fitz.Rect(20, 18, 145, 70)
    table = fitz.Rect(labels.x0 - 6, 44 if cover else labels.y0 - 5,
                      labels.x0 + 112, 141 if cover else labels.y1 + 5)
    return logo, table


def _render(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(DPI / 72, DPI / 72),
                          colorspace=fitz.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


def _bounds(rect):
    return tuple(round(v * DPI / 72) for v in rect)


def _features(image, sift, zones):
    keypoints, descriptors, groups = [], [], []
    for i, zone in enumerate(zones):
        x0, y0, x1, y1 = _bounds(zone)
        mask = np.zeros_like(image)
        mask[y0:y1, x0:x1] = 255
        points, desc = sift.detectAndCompute(image, mask)
        if desc is None:
            raise ValueError("Ancla BBVA sin suficientes rasgos visuales")
        keypoints.extend(points)
        descriptors.extend(desc)
        groups.extend([i] * len(points))
    return keypoints, np.asarray(descriptors, np.float32), np.asarray(groups)


def _edge_agreement(ref, warped, zones):
    """Verify both anchor regions independently, including their geometry."""
    scores = []
    for zone in zones:
        x0, y0, x1, y1 = _bounds(zone)
        a = cv2.Canny(ref[y0:y1, x0:x1], 50, 150) > 0
        b = cv2.Canny(warped[y0:y1, x0:x1], 50, 150) > 0
        if min(a.sum(), b.sum()) < 30:
            return 0.0
        da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 3)
        db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)
        scores.extend([float((db[a] <= 4).mean()), float((da[b] <= 4).mean())])
    return min(scores)


class _Scan:
    def __init__(self, page):
        self.page = page
        self.image = _render(page)
        # Do not globally limit features: a dense transaction table can crowd
        # out the fixed header if the SIFT feature budget is capped.
        self.sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=.015)
        self.points, self.desc = self.sift.detectAndCompute(self.image, None)
        if self.desc is None or len(self.desc) < 2:
            raise ValueError("Escaneo sin suficientes rasgos visuales")

    def match(self, reference, zones):
        ref = _render(reference)
        points, desc, groups = _features(ref, self.sift, zones)
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, self.desc, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2
                and pair[0].distance < .78 * pair[1].distance]
        unique = {}
        for match in sorted(good, key=lambda m: m.distance):
            unique.setdefault(match.trainIdx, match)
        good = list(unique.values())
        if len(good) < 12:
            raise ValueError("Coincidencias insuficientes en las anclas BBVA")
        src = np.float32([self.points[m.trainIdx].pt for m in good])
        dst = np.float32([points[m.queryIdx].pt for m in good])
        group = np.array([groups[m.queryIdx] for m in good])
        matrix, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0,
            maxIters=12000, confidence=.999)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            raise ValueError("Transformacion BBVA inconsistente")
        ok = mask.ravel().astype(bool)
        n = int(ok.sum())
        if n < 12 or n / len(good) < .30:
            raise ValueError("Insuficiente consenso geometrico")
        for i in range(2):
            local = dst[ok & (group == i)]
            if len(local) < 4 or np.ptp(local[:, 0]) < 15:
                raise ValueError("Se requieren coincidencias en logo y tabla")
        scale = float(np.linalg.norm(matrix[:, 0]))
        angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        # Allow quarter turns, but reject arbitrary rotations and implausible
        # scale. Controls currently accept scales from 75% to 190%.
        if not .80 <= scale <= 1.90 or abs(angle - 90 * round(angle / 90)) > 5:
            raise ValueError("Escala o giro BBVA fuera de rango fiable")
        residual = float(np.median(np.linalg.norm(
            src[ok] @ matrix[:, :2].T + matrix[:, 2] - dst[ok], axis=1)))
        if residual > 2.5:
            raise ValueError("Error geometrico excesivo en anclas BBVA")
        warped = cv2.warpAffine(self.image, matrix, (ref.shape[1], ref.shape[0]),
                                borderValue=255)
        score = _edge_agreement(ref, warped, zones)
        if score < .88:
            raise ValueError("Logo o tabla no coinciden tras aplicar la transformacion")
        # Convert the affine origin translation to the existing GUI/export's
        # center-of-page convention, in physical PDF points and millimeters.
        center = np.array([self.page.rect.width, self.page.rect.height]) / 2
        dest = matrix[:, :2] @ center + matrix[:, 2] * 72 / DPI
        dx, dy = (dest - scale * center) * 25.4 / 72
        if abs(dx) > 80 or abs(dy) > 100:
            raise ValueError("Desplazamiento BBVA fuera de los controles")
        return Alignment(scale * 100, float(dx), float(dy), -angle,
                         n, score, residual * 72 / DPI)


def choose_bbva_alignment(ref_doc, scan_page, preferred_index):
    """Use selected reference first, then distinct header geometries if needed.

    Return (alignment, reference index). Raise on ambiguity or weak evidence;
    never fall back to full-page matching for BBVA.
    """
    scan = _Scan(scan_page)
    tried = set()
    candidates = []
    indices = [preferred_index] + [i for i in range(len(ref_doc)) if i != preferred_index]
    for index in indices:
        page = ref_doc[index]
        zones = reference_anchors(page)
        if zones is None:
            continue
        signature = (tuple(page.rect), tuple(tuple(r) for r in zones))
        if signature in tried:
            continue
        tried.add(signature)
        try:
            result = scan.match(page, zones)
        except ValueError:
            continue
        if index == preferred_index:
            return result, index
        candidates.append((result, index))
    if not candidates:
        raise ValueError("Ningun encabezado BBVA coincide de forma fiable; usa ajuste manual")
    candidates.sort(key=lambda c: (c[0].edge_score, c[0].inliers), reverse=True)
    best, index = candidates[0]
    for other, _ in candidates[1:]:
        if (best.edge_score - other.edge_score < .03
                and (abs(best.scale - other.scale) > 1
                     or abs(best.dx_mm - other.dx_mm) > 2
                     or abs(best.dy_mm - other.dy_mm) > 2
                     or abs(best.angle - other.angle) > .5)):
            raise ValueError("Varias geometrias BBVA posibles; selecciona la referencia correcta")
    return best, index
