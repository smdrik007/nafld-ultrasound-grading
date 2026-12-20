"""Remove grey dotted caliper lines (and their + end marks) from greyscale dk mg exports.

The colour-based unmark() can't see them once the export is greyscale. Only bright specks lying on a
long straight dotted line are inpainted, so liver speckle elsewhere is left untouched.
"""
import cv2
import numpy as np


def dotted_line_mask(img):
    top = img.astype(int) - cv2.medianBlur(img, 9).astype(int)
    bright = ((top > 45) & (img > 110)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bright, 8)
    dots = np.zeros_like(bright)
    for i in range(1, n):
        if st[i, 4] <= 12:
            cv2.circle(dots, tuple(int(v) for v in cen[i]), 1, 1, -1)
    lines = cv2.HoughLinesP(dots * 255, 1, np.pi / 180, 12, minLineLength=80, maxLineGap=30)
    band = np.zeros_like(bright)
    for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
        cv2.line(band, (x1, y1), (x2, y2), 1, 7)
        for x, y in ((x1, y1), (x2, y2)):
            cv2.circle(band, (int(x), int(y)), 10, 1, -1)  # + end marks
    faint = ((top > 20) & (img > 80)).astype(np.uint8)  # once the line is found, take its fainter dots too
    return cv2.dilate(faint & band, np.ones((3, 3), np.uint8))


def remove_dots(img):
    m = dotted_line_mask(img)
    return cv2.inpaint(img, m * 255, 3, cv2.INPAINT_TELEA) if m.any() else img


def remove_glyphs(img):
    """Inpaint small near-white overlay glyphs (text, digits, + marks, depth ticks). dk mg only: on other
    machines bright vessel walls pass the same test."""
    top = img.astype(int) - cv2.medianBlur(img, 9).astype(int)
    n, lab, st, _ = cv2.connectedComponentsWithStats(((img >= 200) & (top > 40)).astype(np.uint8), 8)
    keep = [i for i in range(1, n) if st[i, 4] >= 4 and st[i, 3] <= 20 and st[i, 2] <= 60]
    m = np.isin(lab, keep).astype(np.uint8)
    return cv2.inpaint(img, cv2.dilate(m, np.ones((5, 5), np.uint8)) * 255, 3, cv2.INPAINT_TELEA) if m.any() else img


def sector_mask(img):
    """Convex hull of the scan sector: marks left in the black margin (depth numbers, ticks) fall outside."""
    m = cv2.morphologyEx((cv2.medianBlur(img, 5) > 4).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    big = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    out = np.zeros_like(big)
    cv2.fillConvexPoly(out, cv2.convexHull(cv2.findNonZero(big)), 1)
    return out


if __name__ == "__main__":
    a = np.full((300, 200), 60, np.uint8)
    rng = np.random.default_rng(0)
    a = (a + rng.normal(0, 8, a.shape)).clip(0, 255).astype(np.uint8)
    for y in range(40, 260, 8):
        a[y:y + 2, 100:102] = 230
    m = dotted_line_mask(a)
    assert m[40:260, 98:104].sum() > 40 and m[:, :90].sum() == 0
    b = a.copy()
    cv2.putText(b, "LIVER", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    assert (remove_glyphs(b)[140:155, 60:110] < 150).all()
    c = np.zeros((200, 200), np.uint8)
    c[50:150, 50:150] = 80
    c[100:104, 5:8] = 255  # depth tick in the margin
    sm = sector_mask(c)
    assert sm[100, 6] == 0 and sm[100, 100] == 1
    print("caliper_dots self-check ok")
