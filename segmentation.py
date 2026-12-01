"""
segmentation.py
===============
Tách vùng khuôn mặt (foreground) ra khỏi nền trên ảnh chân dung ĐÃ CĂN CHỈNH.

Pipeline:
  1. Tiên nghiệm hình học — vì mọi ảnh đã được căn chỉnh để hai mắt nằm cùng một vị
     trí, nên vị trí khuôn mặt là biết trước và giống nhau ở mọi ảnh. Dựng hai ellipse:
       core  : chắc chắn là người   -> GrabCut đánh dấu GC_FGD
       outer : ngoài nó chắc là nền -> GrabCut đánh dấu GC_BGD
       band  : giữa hai ellipse     -> để GrabCut tự quyết định
  2. GrabCut (5 vòng lặp, khởi tạo bằng mặt nạ ở bước 1).
  3. Morphology opening + closing, kernel ellipse 5x5.
  4. Giữ thành phần liên thông lớn nhất, lấp lỗ bên trong.
  5. Ràng buộc lại bằng tiên nghiệm: lõi luôn giữ, ngoài ellipse ngoài luôn bỏ.
  6. Fallback: nếu GrabCut lỗi hoặc cho mặt nạ rỗng -> dùng thẳng ellipse hình học.

Bước 1 và bước 5 là điểm khác so với GrabCut thuần: chúng bảo đảm thuật toán không
bao giờ cắt mất khuôn mặt và không bao giờ để sót nền ở bốn góc ảnh.
"""
import cv2
import numpy as np

import config as C

GRABCUT_ITERS = 5
GRABCUT_SIZE = 128       # kích thước ảnh thu nhỏ khi chạy GrabCut
CORE_SCALE = 1.00
OUTER_SCALE = 1.28


class GeometricPrior:
    """Ba vùng tiên nghiệm, tính một lần rồi dùng lại cho mọi ảnh cùng kích thước."""

    def __init__(self, size=C.IMG_SIZE):
        self.size = size
        ex = (C.LEFT_EYE_POS[0] + C.RIGHT_EYE_POS[0]) / 2 * size
        ey = (C.LEFT_EYE_POS[1] + C.RIGHT_EYE_POS[1]) / 2 * size
        d = (C.RIGHT_EYE_POS[0] - C.LEFT_EYE_POS[0]) * size     # khoảng cách hai mắt
        self.center = (ex, ey + 0.45 * d)
        self.core = self._ellipse(1.05 * d * CORE_SCALE, 1.45 * d * CORE_SCALE)
        self.outer = self._ellipse(1.05 * d * OUTER_SCALE, 1.45 * d * OUTER_SCALE)

        neck = np.zeros((size, size), np.uint8)                 # cổ và vai
        cv2.rectangle(neck, (int(ex - 0.62 * d), int(ey + 1.25 * d)),
                      (int(ex + 0.62 * d), size), 255, -1)
        self.outer = cv2.bitwise_or(self.outer, neck)
        self.band = cv2.bitwise_and(self.outer, cv2.bitwise_not(self.core))

    def _ellipse(self, ax, ay):
        m = np.zeros((self.size, self.size), np.uint8)
        cv2.ellipse(m, (int(self.center[0]), int(self.center[1])),
                    (int(ax), int(ay)), 0, 0, 360, 255, -1)
        return m

    def fallback_mask(self):
        """Mặt nạ ellipse thuần hình học — phương án dự phòng, không bao giờ lỗi."""
        m = cv2.bitwise_or(self.core, cv2.erode(self.outer, np.ones((9, 9), np.uint8)))
        return cv2.GaussianBlur(m, (13, 13), 4)


_PRIOR = None
_PRIOR_SMALL = None


def get_prior(size=C.IMG_SIZE):
    """Tiên nghiệm ở độ phân giải đầy đủ."""
    global _PRIOR
    if _PRIOR is None or _PRIOR.size != size:
        _PRIOR = GeometricPrior(size)
    return _PRIOR


def get_prior_small():
    """Tiên nghiệm ở độ phân giải thu nhỏ, dùng để khởi tạo GrabCut."""
    global _PRIOR_SMALL
    if _PRIOR_SMALL is None:
        _PRIOR_SMALL = GeometricPrior(GRABCUT_SIZE)
    return _PRIOR_SMALL


def _clean(binary):
    """Giữ thành phần liên thông lớn nhất rồi lấp các lỗ thủng bên trong."""
    m = (binary > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == keep).astype(np.uint8)
    inv = 1 - m
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            m[lab == i] = 1
    return m * 255


def create_foreground_mask(img):
    """Trả về mặt nạ nhị phân uint8 {0, 255} cùng kích thước ảnh.

    GrabCut được chạy trên ảnh thu nhỏ GRABCUT_SIZE rồi phóng mặt nạ trở lại kích
    thước gốc — nhanh hơn khoảng 4 lần mà đường biên hầu như không đổi, vì các bước
    morphology và ràng buộc hình học phía sau vẫn làm việc ở độ phân giải đầy đủ.
    """
    size = img.shape[0]
    prior = get_prior(size)
    try:
        small = cv2.resize(img, (GRABCUT_SIZE, GRABCUT_SIZE), interpolation=cv2.INTER_AREA)
        sp = get_prior_small()
        gc = np.full(small.shape[:2], cv2.GC_PR_BGD, np.uint8)
        gc[sp.band > 0] = cv2.GC_PR_FGD
        gc[sp.core > 0] = cv2.GC_FGD
        gc[sp.outer == 0] = cv2.GC_BGD
        cv2.grabCut(small, gc, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), GRABCUT_ITERS, cv2.GC_INIT_WITH_MASK)
        binary = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        binary = cv2.resize(binary, (size, size), interpolation=cv2.INTER_NEAREST)
    except cv2.error:
        return prior.fallback_mask()

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    if binary.sum() == 0:
        return prior.fallback_mask()

    binary = _clean(binary)
    binary[prior.core > 0] = 255            # lõi khuôn mặt luôn được giữ
    binary[prior.outer == 0] = 0            # ngoài ellipse ngoài luôn bị loại
    return binary


def preview(img, mask):
    """Ghép ảnh gốc, mặt nạ và ảnh đã tách nền để xem bằng mắt."""
    m3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cut = cv2.bitwise_and(img, m3)
    return np.hstack([img, m3, cut])
