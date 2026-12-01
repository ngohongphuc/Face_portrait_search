"""
feature_extractors.py
=====================
Module trích xuất đặc trưng CBIR cho ảnh chân dung phụ nữ.

Sử dụng hoàn toàn Computer Vision cổ điển (KHÔNG dùng Deep Learning):
  - Color   : HSV / CIE-Lab histogram toàn cục + Color Moments + histogram 3 vùng
              (tóc, da, môi)
  - Texture : LBP, EOH, GLCM (Haralick), Gabor filter bank
  - Shape   : Hu Moments + scalar, 10 tỉ lệ hình học từ 5 điểm mốc, HOG
  - Spatial : lưới 4x4, mỗi ô một HSV histogram + LBP histogram cục bộ

Tổng vector raw = 1 286 chiều  ->  L2-normalize  ->  PCA 256 chiều.
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy import stats as sp_stats
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

import config as C
from segmentation import create_foreground_mask
from preprocess import FaceProcessor

warnings.filterwarnings("ignore")

IMG_SIZE = C.IMG_SIZE

# -- Color --
HIST_BINS = 32
REGION_BINS = 8                       # histogram theo vùng tóc / da / môi
# Vùng cố định trên ảnh đã căn chỉnh, theo tỉ lệ (y0, y1, x0, x1)
REGIONS = {
    "hair": (0.00, 0.14, 0.20, 0.80),
    "skin": (0.46, 0.62, 0.28, 0.72),
    "lips": (0.66, 0.76, 0.38, 0.62),
}

# -- LBP --
LBP_RADIUS, LBP_N_POINTS = 1, 8
LBP_BINS = LBP_N_POINTS + 2           # uniform -> 10 bin

# -- EOH --
EOH_BINS = 9

# -- GLCM --
GLCM_DISTANCES = [1]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_LEVELS = 64

# -- Gabor --
GABOR_FREQS = [0.05, 0.1, 0.15, 0.2, 0.25]
GABOR_THETAS = [i * np.pi / 8 for i in range(8)]  # 8 hướng
GABOR_SIZE = 128                  # tính Gabor trên ảnh thu nhỏ cho nhanh
GABOR_KSIZE = 15

# -- Shape --
HOG_CROP, HOG_CELL, HOG_BLOCK, HOG_ORIENT = 64, (16, 16), (2, 2), 9
# HOG: (64/16 - 2 + 1) = 3 -> 3x3 khối, 3*3*(2*2*9) = 324 chiều

GEOMETRY_NAMES = [
    "nose_len/eye_dist", "eye_mouth/eye_dist", "mouth_w/eye_dist",
    "nose_mouth/eye_dist", "face_w/eye_dist", "face_h/face_w",
    "chin/eye_dist", "forehead/eye_dist", "mouth_angle_deg", "yaw_ratio",
]

# -- Spatial --
SPATIAL_GRID = 4
SPATIAL_CELL = IMG_SIZE // SPATIAL_GRID       # 64
SPATIAL_HSV_BINS = 8

DIMS = {"color": 282, "texture": 115, "shape": 345, "spatial": 544}
RAW_DIM = sum(DIMS.values())                  # 1286

# Vị trí của từng nhóm trong vector thô 1 286 chiều.
# Dùng cho bước truy vấn: cắt vector ra để tính độ tương đồng RIÊNG cho từng nhóm,
# nhờ đó hệ thống giải thích được "hai ảnh này giống nhau ở màu sắc hay ở hình dáng".
BLOCK_SLICES = {}
_k = 0
for _ten, _n in DIMS.items():
    BLOCK_SLICES[_ten] = slice(_k, _k + _n)
    _k += _n
del _k, _ten, _n

TEN_NHOM_VN = {"color": "Màu sắc", "texture": "Kết cấu",
               "shape": "Hình dáng", "spatial": "Không gian"}

# 12 KHỐI CON bên trong 4 nhóm. Mỗi khối con là một bộ mô tả độc lập, có đơn vị
# đo riêng, nên phải chuẩn hoá L2 riêng TRƯỚC khi gộp vào nhóm.
#
# Nếu chỉ chuẩn hoá ở mức 4 nhóm thì vẫn còn chênh lệch nghiêm trọng BÊN TRONG
# một nhóm. Ví dụ rõ nhất là nhóm Hình dáng: 11 chiều Hu+scalar có giá trị cỡ
# 2 - 20 (do đã lấy -log10), còn 324 chiều HOG chỉ cỡ 0 - 0,3. Sau khi chuẩn hoá
# cả nhóm một lần, 11 chiều Hu chiếm gần hết độ dài vector và 324 chiều HOG gần
# như bị xoá sổ - trong khi đo riêng thì HOG là khối mang nhiều thông tin định
# danh nhất (Hit@5 = 0,35) còn Hu+scalar gần như không mang gì (Hit@5 = 0,03).
SUB_BLOCKS = [
    ("hsv_toan_cuc",   0,    96,  "color"),
    ("lab_toan_cuc",   96,   96,  "color"),
    ("color_moments",  192,  18,  "color"),
    ("hsv_3_vung",     210,  72,  "color"),
    ("lbp",            282,  10,  "texture"),
    ("eoh",            292,   9,  "texture"),
    ("glcm",           301,  16,  "texture"),
    ("gabor",          317,  80,  "texture"),
    ("hu_scalar",      397,  11,  "shape"),
    ("ti_le_nhan_trac", 408, 10,  "shape"),
    ("hog",            418, 324,  "shape"),
    ("luoi_4x4",       742, 544,  "spatial"),
]
SUB_SLICES = {ten: slice(d, d + n) for ten, d, n, _ in SUB_BLOCKS}


# ===================================================================== #
#  1. HÀM PHỤ                                                            #
# ===================================================================== #

def _hist_channel(channel, mask, bins, vrange):
    """Histogram chuẩn hoá (tổng = 1) cho một kênh ảnh, chỉ tính trên vùng mask."""
    hist = cv2.calcHist([channel], [0], mask, [bins], list(vrange)).flatten().astype(np.float64)
    s = hist.sum()
    return hist / s if s > 0 else hist


def _moments(channel, mask):
    """Mean, Std, Skewness của một kênh trên vùng foreground."""
    px = channel[mask > 0].astype(np.float64)
    if len(px) == 0:
        return np.zeros(3)
    return np.array([px.mean(), px.std(),
                     float(sp_stats.skew(px)) if len(px) > 2 else 0.0])


def _region_mask(shape, box):
    y0, y1, x0, x1 = box
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    return m


# ===================================================================== #
#  2. COLOR FEATURES  (282 chiều)                                        #
# ===================================================================== #

def get_color_features(img, mask):
    """Đặc trưng màu sắc.

      - HSV histogram toàn cục   : 32 bin x 3 kênh = 96
      - Lab histogram toàn cục   : 32 bin x 3 kênh = 96
      - Color Moments HSV + Lab  : 3 kênh x 3 x 2  = 18
      - Histogram 3 vùng tóc/da/môi: 8 bin x 3 kênh x 3 vùng = 72
    Tổng: 282 chiều.
    """
    m8 = (mask > 0).astype(np.uint8) * 255
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    parts = []

    parts.append(_hist_channel(hsv[:, :, 0], m8, HIST_BINS, (0, 180)))
    parts.append(_hist_channel(hsv[:, :, 1], m8, HIST_BINS, (0, 256)))
    parts.append(_hist_channel(hsv[:, :, 2], m8, HIST_BINS, (0, 256)))
    for c in range(3):
        parts.append(_hist_channel(lab[:, :, c], m8, HIST_BINS, (0, 256)))
    for c in range(3):
        parts.append(_moments(hsv[:, :, c], m8))
    for c in range(3):
        parts.append(_moments(lab[:, :, c], m8))

    for box in REGIONS.values():                      # tóc, da, môi
        rm = cv2.bitwise_and(_region_mask(img.shape, box), m8)
        if rm.sum() == 0:
            rm = _region_mask(img.shape, box)         # vùng bị mask cắt hết -> dùng vùng gốc
        parts.append(_hist_channel(hsv[:, :, 0], rm, REGION_BINS, (0, 180)))
        parts.append(_hist_channel(hsv[:, :, 1], rm, REGION_BINS, (0, 256)))
        parts.append(_hist_channel(hsv[:, :, 2], rm, REGION_BINS, (0, 256)))

    return np.concatenate(parts)


# ===================================================================== #
#  3. TEXTURE FEATURES  (115 chiều)                                      #
# ===================================================================== #

def _lbp_histogram(gray, mask):
    """LBP uniform (P=8, R=1) -> 10 bin."""
    lbp = local_binary_pattern(gray, LBP_N_POINTS, LBP_RADIUS, method="uniform")
    px = lbp[mask > 0]
    if len(px) == 0:
        return np.zeros(LBP_BINS)
    hist, _ = np.histogram(px, bins=LBP_BINS, range=(0, LBP_BINS))
    hist = hist.astype(np.float64)
    s = hist.sum()
    return hist / s if s > 0 else hist


def _eoh(gray, mask):
    """Edge Orientation Histogram: Sobel, 9 bin trong [0, 180) độ."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = np.degrees(np.arctan2(gy, gx)) % 180
    mb = mask > 0
    if mb.sum() == 0:
        return np.zeros(EOH_BINS)
    hist, _ = np.histogram(ang[mb], bins=EOH_BINS, range=(0, 180), weights=mag[mb])
    s = hist.sum()
    return hist / s if s > 0 else hist


def _glcm_features(gray, mask):
    """GLCM Haralick: Energy, Contrast, Homogeneity, Correlation x 4 góc = 16 chiều."""
    q = np.clip((gray / 256.0 * GLCM_LEVELS).astype(np.uint8), 0, GLCM_LEVELS - 1)
    q[mask == 0] = 0
    try:
        glcm = graycomatrix(q, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                            levels=GLCM_LEVELS, symmetric=True, normed=True)
        return np.concatenate([graycoprops(glcm, p).flatten()
                               for p in ("energy", "contrast", "homogeneity", "correlation")])
    except Exception:
        return np.zeros(4 * len(GLCM_ANGLES))


_GABOR_KERNELS = None


def _gabor_kernels():
    """Dựng sẵn 40 nhân Gabor (5 tần số x 8 hướng), tính một lần rồi dùng lại."""
    global _GABOR_KERNELS
    if _GABOR_KERNELS is None:
        ks = []
        for freq in GABOR_FREQS:
            lam = 1.0 / freq                  # bước sóng = 1 / tần số
            sigma = 0.56 * lam                # quan hệ chuẩn giữa sigma và bước sóng
            for theta in GABOR_THETAS:
                ks.append(cv2.getGaborKernel((GABOR_KSIZE, GABOR_KSIZE), sigma, theta,
                                             lam, 0.5, 0, ktype=cv2.CV_32F))
        _GABOR_KERNELS = ks
    return _GABOR_KERNELS


def _gabor_features(gray, mask):
    """Gabor filter bank: 5 tần số x 8 hướng, mỗi bộ lọc lấy mean & std = 80 chiều.

    Dùng cv2.filter2D trên ảnh thu nhỏ 128x128. Cách này nhanh hơn
    skimage.filters.gabor hàng trăm lần, trong khi thông tin kết cấu ở thang đo
    này gần như không đổi.
    """
    g = cv2.resize(gray, (GABOR_SIZE, GABOR_SIZE), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (GABOR_SIZE, GABOR_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() == 0:
        return np.zeros(len(GABOR_FREQS) * len(GABOR_THETAS) * 2)

    gf = g.astype(np.float32) / 255.0
    feats = []
    for k in _gabor_kernels():
        px = np.abs(cv2.filter2D(gf, cv2.CV_32F, k))[m]
        feats.extend([float(px.mean()), float(px.std())])
    return np.array(feats, dtype=np.float64)


def get_texture_features(gray, mask):
    """Đặc trưng kết cấu: LBP 10 + EOH 9 + GLCM 16 + Gabor 80 = 115 chiều."""
    return np.concatenate([
        _lbp_histogram(gray, mask),
        _eoh(gray, mask),
        _glcm_features(gray, mask),
        _gabor_features(gray, mask),
    ])


# ===================================================================== #
#  4. SHAPE FEATURES  (345 chiều)                                        #
# ===================================================================== #

def _hu_and_scalars(mask):
    """7 Hu Moments + 4 đại lượng vô hướng của vùng mặt = 11 chiều."""
    mom = cv2.moments(mask)
    hu = cv2.HuMoments(mom).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)        # nén thang giá trị

    h, w = mask.shape
    area_ratio = float((mask > 0).sum()) / (h * w)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        perim = cv2.arcLength(cnt, True)
        a = cv2.contourArea(cnt)
        perim_norm = perim / (2 * (h + w))
        compactness = perim ** 2 / (4 * np.pi * a) if a > 0 else 0.0
        circularity = 4 * np.pi * a / perim ** 2 if perim > 0 else 0.0
    else:
        perim_norm = compactness = circularity = 0.0
    return np.concatenate([hu, [area_ratio, perim_norm, compactness, circularity]])


def geometry_features(lm):
    """10 tỉ lệ nhân trắc học từ 5 điểm mốc. Mọi khoảng cách chia cho khoảng cách hai mắt."""
    if lm is None:
        return np.zeros(len(GEOMETRY_NAMES))
    el, er, n = lm["eye_l"], lm["eye_r"], lm["nose"]
    ml, mr = lm["mouth_l"], lm["mouth_r"]
    x, y, w, h = lm["box"]
    d = np.linalg.norm(er - el) + 1e-9
    E, M = (el + er) / 2, (ml + mr) / 2
    return np.array([
        (n[1] - E[1]) / d,                                   # chiều dài sống mũi
        (M[1] - E[1]) / d,                                   # khoảng mắt - miệng
        np.linalg.norm(mr - ml) / d,                         # độ rộng miệng
        (M[1] - n[1]) / d,                                   # nhân trung
        w / d,                                               # độ rộng mặt
        h / max(w, 1e-9),                                    # tỉ lệ cao / rộng
        (y + h - M[1]) / d,                                  # cằm
        (E[1] - y) / d,                                      # trán
        np.degrees(np.arctan2(mr[1] - ml[1], mr[0] - ml[0])),  # góc khoé miệng
        (n[0] - E[0]) / d,                                   # lệch mũi ngang
    ], dtype=np.float64)


def _hog_features(mask, gray):
    """HOG trên vùng mặt: cắt theo bbox của mask -> 64x64 -> 324 chiều."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return np.zeros(324)
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if crop.size == 0:
        return np.zeros(324)
    crop = cv2.resize(crop, (HOG_CROP, HOG_CROP), interpolation=cv2.INTER_LINEAR)
    try:
        return hog(crop, orientations=HOG_ORIENT, pixels_per_cell=HOG_CELL,
                   cells_per_block=HOG_BLOCK, block_norm="L2-Hys",
                   feature_vector=True).astype(np.float64)
    except Exception:
        return np.zeros(324)


def get_shape_features(mask, gray, lm=None):
    """Đặc trưng hình dáng: Hu + scalar 11 + hình học 10 + HOG 324 = 345 chiều."""
    return np.concatenate([
        _hu_and_scalars(mask),
        geometry_features(lm),
        _hog_features(mask, gray),
    ])


# ===================================================================== #
#  5. SPATIAL FEATURES  (544 chiều)                                      #
# ===================================================================== #

def get_spatial_features(img, mask):
    """Chia ảnh thành lưới 4x4 = 16 ô. Mỗi ô: HSV hist 8x3 = 24 + LBP hist 10 = 34 chiều.
    Ô có dưới 10 điểm foreground được gán vector 0. Tổng 16 x 34 = 544 chiều."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    per_cell = SPATIAL_HSV_BINS * 3 + LBP_BINS            # 34
    out = np.zeros(SPATIAL_GRID ** 2 * per_cell)

    k = 0
    for r in range(SPATIAL_GRID):
        for c in range(SPATIAL_GRID):
            y0, y1 = r * SPATIAL_CELL, (r + 1) * SPATIAL_CELL
            x0, x1 = c * SPATIAL_CELL, (c + 1) * SPATIAL_CELL
            cm = mask[y0:y1, x0:x1]
            if (cm > 0).sum() < 10:
                k += per_cell
                continue
            cm8 = (cm > 0).astype(np.uint8) * 255
            ch, cg = hsv[y0:y1, x0:x1], gray[y0:y1, x0:x1]
            out[k:k + per_cell] = np.concatenate([
                _hist_channel(ch[:, :, 0], cm8, SPATIAL_HSV_BINS, (0, 180)),
                _hist_channel(ch[:, :, 1], cm8, SPATIAL_HSV_BINS, (0, 256)),
                _hist_channel(ch[:, :, 2], cm8, SPATIAL_HSV_BINS, (0, 256)),
                _lbp_histogram(cg, cm8),
            ])
            k += per_cell
    return out


# ===================================================================== #
#  6. HỢP NHẤT                                                           #
# ===================================================================== #

_PROC = None


def _processor():
    global _PROC
    if _PROC is None:
        _PROC = FaceProcessor()
    return _PROC


def chuan_hoa_khoi(v):
    """Đưa MỘT nhóm đặc trưng về độ dài L2 bằng 1.

    Bốn nhóm đặc trưng có đơn vị đo hoàn toàn khác nhau. Các histogram đã được
    chuẩn hoá nên tổng bằng 1, mỗi giá trị chỉ cỡ 0,03 - 0,13. Trong khi đó
    Color Moments là thống kê trực tiếp trên giá trị điểm ảnh 0 - 255 nên mỗi
    giá trị cỡ 50, lớn hơn khoảng 1 000 lần.

    Nếu nối thẳng bốn nhóm rồi mới chuẩn hoá một lần, 18 chiều Color Moments
    (1,4% số chiều) sẽ chiếm hơn 90% phương sai của toàn bộ vector, còn 544
    chiều Spatial (42,3% số chiều) chỉ đóng góp dưới 1%. Nói cách khác ba nhóm
    kia gần như không có tác dụng. Chuẩn hoá riêng từng nhóm TRƯỚC khi nối sẽ
    đưa cả bốn nhóm về cùng một thang đo.
    """
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def extract_blocks(img, lm=None, mask=None):
    """Trích 4 nhóm đặc trưng riêng biệt, mỗi nhóm đã chuẩn hoá L2.

    Trả về dict {"color": (282,), "texture": (115,), "shape": (345,),
    "spatial": (544,)}. Dùng khi cần xem/so sánh từng nhóm một cách độc lập.
    """
    if img.shape[:2] != (IMG_SIZE, IMG_SIZE):
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if mask is None:
        mask = create_foreground_mask(img)
    if lm is None:
        _, lm = _processor().landmarks_on_aligned(img)

    tho = {
        "color":   get_color_features(img, mask),        # 282
        "texture": get_texture_features(gray, mask),     # 115
        "shape":   get_shape_features(mask, gray, lm),   # 345
        "spatial": get_spatial_features(img, mask),      # 544
    }
    tho = {k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in tho.items()}

    # Chuẩn hoá HAI CẤP:
    #   cấp 1 - từng khối con trong 12 khối (xem chú thích SUB_BLOCKS)
    #   cấp 2 - từng nhóm trong 4 nhóm
    moc = {k: 0 for k in DIMS}
    for ten, _, n, nhom in SUB_BLOCKS:
        a = moc[nhom]
        tho[nhom][a:a + n] = chuan_hoa_khoi(tho[nhom][a:a + n])
        moc[nhom] = a + n
    return {k: chuan_hoa_khoi(v) for k, v in tho.items()}


def extract_from_image(img, lm=None, mask=None):
    """Trích đặc trưng từ ảnh BGR 256x256 ĐÃ căn chỉnh.

    Quy trình: 4 nhóm -> chuẩn hoá L2 RIÊNG từng nhóm -> nối thành 1 286 chiều
    -> chuẩn hoá L2 toàn vector. Trả về vector 1 286 chiều có độ dài bằng 1.
    """
    khoi = extract_blocks(img, lm, mask)
    raw = np.concatenate([khoi[k] for k in DIMS])        # giữ đúng thứ tự nhóm
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(raw)
    if norm > 0:
        raw /= norm
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)


def extract_raw_features(image_path) -> Optional[np.ndarray]:
    """Hàm chính dùng cho pha offline: đọc ảnh -> tách nền -> trích 1 286 chiều -> L2."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    return extract_from_image(img)
