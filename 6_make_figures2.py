"""
6_make_figures2.py
==================
Sinh các hình minh hoạ bổ sung cho bản báo cáo mở rộng.

    h_erd.png            sơ đồ quan hệ 6 bảng của cơ sở dữ liệu
    h_bien_do.png        biên độ 12 khối con trước khi chuẩn hoá (thang log)
    h_dac_trung.png      minh hoạ trực quan 4 nhóm đặc trưng trên cùng một ảnh
    bd5_quet_pca.png     chất lượng và chi phí theo số chiều PCA
    bd6_moc_co_so.png    so sánh với các mốc cơ sở
    bd7_quet_k.png       Hit@K, P@K, R@K theo K
    bd8_mo_rong.png      thời gian so khớp theo kích thước CSDL
    bd9_chuan_hoa.png    ảnh hưởng của phép chuẩn hoá
    bd10_phan_tich_loi.png  Hit@K theo số ảnh trong CSDL và theo tỉ lệ mặt nạ
    h_luoi_vi_du.png     lưới nhiều ví dụ truy vấn, cả đúng và sai

Chạy:  python 6_make_figures2.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import config as C

plt.rcParams.update({"font.size": 9, "figure.dpi": 170, "font.family": "DejaVu Sans"})
XANH, CAM, LUC, XAM, VIEN = "#2a7ab0", "#d9742b", "#3fa04a", "#eef2f6", "#5b6b7a"
RA = C.RESULT_DIR
RA.mkdir(parents=True, exist_ok=True)
DA_VE = []


def luu(fig, ten):
    p = RA / ten
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    DA_VE.append(p)
    return p


# ===================================================================== #
def erd():
    """Sơ đồ quan hệ giữa 5 bảng."""
    bang = {
        "images": (3.6, 7.3, ["image_id  PK", "file_name  UNIQUE", "person_id",
                              "split", "rel_path", "source_file",
                              "width, height", "added_at"]),
        "features_raw": (0.9, 4.2, ["image_id  PK, FK", "n_dim = 1286",
                                    "vector  BLOB"]),
        "features_pca": (6.2, 4.2, ["image_id  PK, FK", "n_dim = 256",
                                    "vector  BLOB"]),
        "feature_groups": (0.25, 2.35, ["group_name  PK", "start_index",
                                        "n_dim", "mo_ta"]),
        "pca_model": (6.85, 2.35, ["id  PK", "n_components", "n_samples",
                                   "explained_variance", "trained_at"]),
    }
    W = {"images": 2.8, "features_raw": 2.9,
         "features_pca": 2.9, "feature_groups": 2.5, "pca_model": 2.5}

    fig, ax = plt.subplots(figsize=(7.6, 6.9))
    ax.set_xlim(0, 10); ax.set_ylim(-0.75, 9.4); ax.axis("off")
    hop = {}
    for ten, (x, y, cot) in bang.items():
        w = W[ten]
        h = 0.34 + 0.248 * len(cot)
        hop[ten] = (x, y, w, h)
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y - h), w, h, boxstyle="round,pad=0.03,rounding_size=0.06",
            lw=1.5, ec=VIEN, fc="white", zorder=3))
        ax.add_patch(mpatches.Rectangle((x, y - 0.34), w, 0.34,
                                        fc=XANH, ec=VIEN, lw=1.2, zorder=4))
        ax.text(x + w / 2, y - 0.175, ten, ha="center", va="center",
                color="white", fontsize=9, fontweight="bold", zorder=5)
        for i, c in enumerate(cot):
            dam = "PK" in c or "FK" in c
            ax.text(x + 0.12, y - 0.47 - 0.248 * i, c, va="center", fontsize=7.4,
                    fontweight="bold" if dam else "normal",
                    color="#17405c" if dam else "#333", zorder=5)

    def noi(a, b, nhan):
        xa, ya, wa, ha = hop[a]
        xb, yb, wb, hb = hop[b]
        p0 = (xa + wa / 2, ya - ha)
        p1 = (xb + wb / 2, yb)
        ax.annotate("", xy=p1, xytext=p0, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", lw=1.5, color=CAM,
                                    connectionstyle="arc3,rad=0.0"))
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, nhan, fontsize=7,
                ha="center", color=CAM, zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

    for t in ("features_raw", "features_pca"):
        noi("images", t, "1 : 1")

    ax.text(5, 9.0, "SƠ ĐỒ QUAN HỆ CƠ SỞ DỮ LIỆU ĐẶC TRƯNG",
            ha="center", fontsize=11, fontweight="bold")
    ax.text(5, 0.00,
            "PK = khoá chính   •   FK = khoá ngoại tới images.image_id, ON DELETE CASCADE\n"
            "feature_groups và pca_model là bảng tra cứu độc lập, không gắn với ảnh cụ thể",
            ha="center", fontsize=7.4, color="#555",
            bbox=dict(boxstyle="round,pad=0.4", fc=XAM, ec=VIEN, lw=0.8))
    return luu(fig, "h_erd.png")


# ===================================================================== #
def bien_do():
    """Biên độ trung bình của 12 khối con, thang log — bằng chứng cho lệch đơn vị đo."""
    from feature_extractors import SUB_BLOCKS
    X = np.load(C.DB_DIR / "raw_chua_chuan_hoa.npy")
    ten = [t for t, _, _, _ in SUB_BLOCKS]
    gt = [float(np.abs(X[:, d:d + n]).mean()) for _, d, n, _ in SUB_BLOCKS]
    nhom = [g for _, _, _, g in SUB_BLOCKS]
    mau = {"color": XANH, "texture": CAM, "shape": LUC, "spatial": "#8b5cb8"}

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    b = ax.bar(range(len(ten)), gt, color=[mau[g] for g in nhom])
    ax.set_yscale("log")
    ax.set_xticks(range(len(ten)))
    ax.set_xticklabels([t.replace("_", "\n") for t in ten], fontsize=7)
    ax.set_ylabel("Biên độ trung bình |giá trị|  (thang log)")
    ax.set_title("Chênh lệch đơn vị đo giữa 12 khối con, trước khi chuẩn hoá")
    for r, v in zip(b, gt):
        ax.text(r.get_x() + r.get_width() / 2, v * 1.35, f"{v:.3g}",
                ha="center", fontsize=6.8)
    ax.axhline(min(gt), color="#999", ls=":", lw=1)
    ax.axhline(max(gt), color="#999", ls=":", lw=1)
    ax.annotate(f"chênh {max(gt)/min(gt):,.0f} lần", xy=(len(ten) - 0.5, (max(gt)*min(gt))**.5),
                fontsize=8, ha="right", color="#555")
    ax.legend(handles=[mpatches.Patch(color=mau[k], label=v) for k, v in
                       {"color": "Màu sắc", "texture": "Kết cấu",
                        "shape": "Hình dáng", "spatial": "Không gian"}.items()],
              fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.26))
    ax.grid(axis="y", alpha=.3)
    return luu(fig, "h_bien_do.png")


# ===================================================================== #
def minh_hoa_dac_trung(ten_anh="p0184_02.jpg"):
    """Trực quan hoá 4 nhóm đặc trưng trên cùng một bức ảnh."""
    from skimage.feature import local_binary_pattern
    from segmentation import create_foreground_mask

    img = cv2.imread(str(C.DATASET_DIR / ten_anh))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = create_foreground_mask(img)

    fig, axes = plt.subplots(2, 4, figsize=(8.6, 4.7))
    def dat(ax, m, t, cmap=None):
        ax.imshow(m if cmap else cv2.cvtColor(m, cv2.COLOR_BGR2RGB), cmap=cmap)
        ax.set_title(t, fontsize=8); ax.axis("off")

    dat(axes[0, 0], img, "Ảnh đã căn chỉnh")
    dat(axes[0, 1], mask, "Mặt nạ vùng người", "gray")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dat(axes[0, 2], hsv[:, :, 0], "Kênh Hue (màu sắc)", "hsv")

    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    dat(axes[0, 3], lbp, "Bản đồ LBP (kết cấu)", "viridis")

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, 3)
    dat(axes[1, 0], np.hypot(gx, gy), "Độ lớn gradient (HOG)", "magma")

    k = cv2.getGaborKernel((15, 15), 3.5, 0, 6.0, 0.5, 0, ktype=cv2.CV_32F)
    dat(axes[1, 1], cv2.filter2D(gray.astype(np.float32), -1, k),
        "Đáp ứng Gabor 0°", "coolwarm")

    luoi = img.copy()
    for i in range(1, 4):
        cv2.line(luoi, (i * 64, 0), (i * 64, 256), (255, 255, 255), 1)
        cv2.line(luoi, (0, i * 64), (256, i * 64), (255, 255, 255), 1)
    for r in range(4):
        for c in range(4):
            cv2.putText(luoi, f"{r*4+c+1}", (c * 64 + 4, r * 64 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    dat(axes[1, 2], luoi, "Lưới 4x4 (không gian)")

    ax = axes[1, 3]
    h = cv2.calcHist([hsv], [0], (mask > 0).astype(np.uint8), [32], [0, 180]).ravel()
    ax.bar(range(32), h / h.sum(), color=XANH, width=.9)
    ax.set_title("Histogram Hue 32 bin", fontsize=8)
    ax.set_xticks([]); ax.tick_params(labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.suptitle(f"Trực quan hoá các nhóm đặc trưng trên ảnh {ten_anh}",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    return luu(fig, "h_dac_trung.png")


# ===================================================================== #
def bieu_do_thi_nghiem():
    d = json.load(open(RA / "thi_nghiem.json", encoding="utf-8"))

    # --- bd5: quét PCA -------------------------------------------------
    t = d["tn1_quet_pca"]
    x = [r["so_chieu"] for r in t]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    a1.plot(x, [r["hit1"] for r in t], "o-", color=XANH, label="Hit@1")
    a1.plot(x, [r["hit5"] for r in t], "s-", color=CAM, label="Hit@5")
    a1.plot(x, [r["mrr"] for r in t], "^-", color=LUC, label="MRR")
    a1.set_xscale("log", base=2); a1.set_xticks(x); a1.set_xticklabels(x)
    a1.set_xlabel("Số chiều PCA"); a1.set_ylabel("Giá trị chỉ số")
    a1.set_title("Chất lượng theo số chiều"); a1.legend(fontsize=7.5); a1.grid(alpha=.3)
    a2.plot(x, [r["phuong_sai"] for r in t], "o-", color=XANH, label="Phương sai giữ lại")
    a2.set_xscale("log", base=2); a2.set_xticks(x); a2.set_xticklabels(x)
    a2.set_xlabel("Số chiều PCA"); a2.set_ylabel("Phương sai giữ lại", color=XANH)
    a3 = a2.twinx()
    a3.plot(x, [r["ms_moi_truy_van"] * 1000 for r in t], "s--", color=CAM)
    a3.set_ylabel("Thời gian so khớp (µs)", color=CAM)
    a2.set_title("Chi phí theo số chiều"); a2.grid(alpha=.3)
    fig.tight_layout(); luu(fig, "bd5_quet_pca.png")

    # --- bd6: mốc cơ sở ------------------------------------------------
    t = d["tn2_moc_co_so"]
    ten = [r["ten"].replace(" (", "\n(") for r in t]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(t))
    ax.barh(y - .2, [r["hit1"] for r in t], .38, color=XANH, label="Hit@1")
    ax.barh(y + .2, [r["hit5"] for r in t], .38, color=CAM, label="Hit@5")
    ax.set_yticks(y); ax.set_yticklabels(ten, fontsize=7.4); ax.invert_yaxis()
    for i, r in enumerate(t):
        ax.text(r["hit5"] + .008, i + .2, f"{r['hit5']:.3f}", va="center", fontsize=7)
        ax.text(r["hit1"] + .008, i - .2, f"{r['hit1']:.3f}", va="center", fontsize=7)
    ax.set_xlabel("Giá trị chỉ số"); ax.set_title("So sánh với các mốc cơ sở")
    ax.legend(fontsize=7.5); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); luu(fig, "bd6_moc_co_so.png")

    # --- bd7: quét K ---------------------------------------------------
    t = d["tn4_quet_k"]
    k = [r["k"] for r in t]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.plot(k, [r["hit_at_k"] for r in t], "o-", color=XANH, label="Hit@K")
    ax.plot(k, [r["precision_at_k"] for r in t], "s-", color=CAM, label="Precision@K")
    ax.plot(k, [r["recall_at_k"] for r in t], "^-", color=LUC, label="Recall@K")
    ax.plot(k, [r["tran_precision"] for r in t], ":", color="#888",
            label="Trần Precision@K")
    ax.axvline(5, color="#c33", ls="--", lw=1.1)
    ax.text(5.3, .78, "K = 5\n(đề bài yêu cầu)", fontsize=7.5, color="#c33")
    ax.set_xlabel("K"); ax.set_ylabel("Giá trị chỉ số")
    ax.set_title("Các chỉ số theo số kết quả trả về")
    ax.legend(fontsize=7.5); ax.grid(alpha=.3)
    fig.tight_layout(); luu(fig, "bd7_quet_k.png")

    # --- bd8: mở rộng --------------------------------------------------
    t = d["tn5_mo_rong"]
    n = [r["n_anh"] for r in t]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    a1.plot(n, [r["us_moi_truy_van"] for r in t], "o-", color=XANH)
    z = np.polyfit(n, [r["us_moi_truy_van"] for r in t], 1)
    a1.plot(n, np.polyval(z, n), "--", color="#999", lw=1,
            label=f"tuyến tính: {z[0]*1000:.1f} ns mỗi ảnh")
    a1.set_xlabel("Số ảnh trong CSDL"); a1.set_ylabel("Thời gian so khớp (µs)")
    a1.set_title("Thời gian so khớp tăng tuyến tính")
    a1.legend(fontsize=7.5); a1.grid(alpha=.3)
    a2.plot(n, [r.get("hit5", 0) for r in t], "s-", color=CAM)
    for r in t:
        a2.annotate(f"n={r['n_truy_van_cham']}", (r["n_anh"], r.get("hit5", 0)),
                    textcoords="offset points", xytext=(0, 7), fontsize=6.5, ha="center")
    a2.set_xlabel("Số ảnh trong CSDL"); a2.set_ylabel("Hit@5")
    a2.set_title("Càng nhiều ảnh gây nhiễu, bài toán càng khó")
    a2.grid(alpha=.3)
    fig.tight_layout(); luu(fig, "bd8_mo_rong.png")

    # --- bd9: chuẩn hoá -------------------------------------------------
    c = json.load(open(RA / "tn6_chuan_hoa.json", encoding="utf-8"))
    t = c["bang"]
    ten = [r["ten"].replace(" (", "\n(").replace(", ", ",\n") for r in t]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.9),
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(t))
    a1.barh(y - .2, [r["hit1"] for r in t], .38, color=XANH, label="Hit@1")
    a1.barh(y + .2, [r["hit5"] for r in t], .38, color=CAM, label="Hit@5")
    a1.set_yticks(y); a1.set_yticklabels(ten, fontsize=7); a1.invert_yaxis()
    a1.set_xlabel("Giá trị chỉ số"); a1.set_title("Ảnh hưởng của phép chuẩn hoá")
    a1.legend(fontsize=7.5); a1.grid(axis="x", alpha=.3)

    pv = c["phuong_sai"]
    nhan = ["Màu sắc", "Kết cấu", "Hình dáng", "Không gian"]
    duoi = np.zeros(len(pv))
    mau = [XANH, CAM, LUC, "#8b5cb8"]
    for i, nh in enumerate(nhan):
        v = np.array([r["ty_le"][i] for r in pv])
        a2.bar(range(len(pv)), v, .6, bottom=duoi, color=mau[i], label=nh)
        for j, (b, h) in enumerate(zip(duoi, v)):
            if h > .05:
                a2.text(j, b + h / 2, f"{h:.0%}", ha="center", va="center",
                        fontsize=6.8, color="white", fontweight="bold")
        duoi += v
    a2.set_xticks(range(len(pv)))
    a2.set_xticklabels(["Không\nchuẩn hoá", "L2\n4 nhóm", "L2\nhai cấp"], fontsize=7.4)
    a2.set_ylabel("Tỉ lệ phương sai")
    a2.set_title("Phương sai mỗi nhóm chiếm")
    a2.legend(fontsize=6.8, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.14))
    fig.tight_layout(); luu(fig, "bd9_chuan_hoa.png")


# ===================================================================== #
def bieu_do_loi():
    d = json.load(open(RA / "phan_tich_loi.json", encoding="utf-8"))
    rows = d["chi_tiet"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.4))

    ks = sorted({r["n_anh_csdl"] for r in rows})
    h1 = [np.mean([r["hit1"] for r in rows if r["n_anh_csdl"] == k]) for k in ks]
    h5 = [np.mean([r["hit5"] for r in rows if r["n_anh_csdl"] == k]) for k in ks]
    nn = [sum(1 for r in rows if r["n_anh_csdl"] == k) for k in ks]
    x = np.arange(len(ks))
    a1.bar(x - .2, h1, .38, color=XANH, label="Hit@1")
    a1.bar(x + .2, h5, .38, color=CAM, label="Hit@5")
    a1.set_xticks(x)
    a1.set_xticklabels([f"{k} ảnh\n(n={m})" for k, m in zip(ks, nn)], fontsize=7.5)
    a1.set_xlabel("Số ảnh của người đó trong CSDL")
    a1.set_ylabel("Giá trị chỉ số")
    a1.set_title("Càng nhiều ảnh, càng dễ tìm ra")
    a1.legend(fontsize=7.5); a1.grid(axis="y", alpha=.3)

    tl = np.array([r["ty_le_mat_na"] for r in rows])
    q = np.quantile(tl, [0, .25, .5, .75, 1.0])
    lab, v1, v5 = [], [], []
    for i in range(4):
        lo, hi = q[i], q[i + 1]
        s = [r for r in rows if (lo <= r["ty_le_mat_na"] <= hi) if i == 3
             or r["ty_le_mat_na"] < hi]
        s = [r for r in rows if lo <= r["ty_le_mat_na"] <= hi] if i == 3 else \
            [r for r in rows if lo <= r["ty_le_mat_na"] < hi]
        lab.append(f"{lo:.0%}–{hi:.0%}\n(n={len(s)})")
        v1.append(np.mean([r["hit1"] for r in s]))
        v5.append(np.mean([r["hit5"] for r in s]))
    x = np.arange(4)
    a2.bar(x - .2, v1, .38, color=XANH, label="Hit@1")
    a2.bar(x + .2, v5, .38, color=CAM, label="Hit@5")
    a2.set_xticks(x); a2.set_xticklabels(lab, fontsize=7.5)
    a2.set_xlabel("Tỉ lệ diện tích vùng người trong ảnh")
    a2.set_title("Mặt nạ càng rộng, kết quả càng kém")
    a2.legend(fontsize=7.5); a2.grid(axis="y", alpha=.3)
    fig.tight_layout(); luu(fig, "bd10_phan_tich_loi.png")


# ===================================================================== #
def luoi_vi_du(so_dung=3, so_sai=2):
    """Lưới nhiều ví dụ truy vấn: vài trường hợp đúng và vài trường hợp sai."""
    from search_engine import HeTimKiem
    he = HeTimKiem()
    tv = he.db.danh_sach_anh("query_same")
    dung, sai = [], []
    for a in tv:
        if len(dung) >= so_dung and len(sai) >= so_sai:
            break
        ph = he.truy_van(C.ROOT / a["rel_path"], top_k=5)
        co = [r.person_id == a["person_id"] for r in ph.ket_qua]
        if co[0] and len(dung) < so_dung:
            dung.append((a, ph))
        elif not any(co) and len(sai) < so_sai:
            sai.append((a, ph))
    chon = dung + sai
    he.close()

    n = len(chon)
    fig, axes = plt.subplots(n, 6, figsize=(8.8, 1.52 * n))
    for r, (a, ph) in enumerate(chon):
        ax = axes[r, 0]
        ax.imshow(cv2.cvtColor(ph.anh_can_chinh, cv2.COLOR_BGR2RGB))
        ax.set_ylabel(f"Người {a['person_id']}", fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(CAM); s.set_linewidth(2.2)
        if r == 0:
            ax.set_title("Ảnh truy vấn", fontsize=8)
        for c, kq in enumerate(ph.ket_qua, 1):
            ax = axes[r, c]
            im = cv2.imread(str(kq.duong_dan))
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            dung_nguoi = kq.person_id == a["person_id"]
            for s in ax.spines.values():
                s.set_color(LUC if dung_nguoi else "#cfcfcf")
                s.set_linewidth(2.4 if dung_nguoi else 1)
            ax.set_xlabel(f"{kq.do_tuong_dong:.3f}", fontsize=7,
                          color=LUC if dung_nguoi else "#666")
            if r == 0:
                ax.set_title(f"Hạng {c}", fontsize=8)
    fig.suptitle(f"{so_dung} truy vấn thành công (trên) và {so_sai} truy vấn thất bại (dưới)"
                 f"\nViền xanh lá = đúng người, số dưới ảnh = độ tương đồng",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    return luu(fig, "h_luoi_vi_du.png")


# ===================================================================== #
if __name__ == "__main__":
    erd()
    bien_do()
    minh_hoa_dac_trung()
    bieu_do_thi_nghiem()
    bieu_do_loi()
    luoi_vi_du()
    for p in DA_VE:
        print(f"  đã vẽ: {p}")
