"""
3_evaluate.py
=============
PHẦN 4c của đề bài: đánh giá định lượng kết quả của hệ thống tìm kiếm.

Bộ dữ liệu đánh giá gồm 150 ảnh truy vấn KHÔNG nằm trong CSDL:
    100 ảnh "cùng người"  - người đã có mặt trong CSDL, hệ thống phải tìm ra
     50 ảnh "người lạ"    - người chưa từng có trong CSDL, không có đáp án đúng

Script tính 4 nhóm chỉ số:

  A. Chỉ số xếp hạng trên 100 truy vấn "cùng người"
       Precision@5   tỉ lệ ảnh đúng trong 5 kết quả trả về
       Trần P@5      giá trị lớn nhất Precision@5 có thể đạt, vì nhiều người
                     chỉ có 2-4 ảnh trong CSDL chứ không đủ 5
       P@5 chuẩn hoá Precision@5 chia cho trần, cho biết hệ thống đạt bao nhiêu
                     phần trăm so với mức hoàn hảo
       Recall@5      tỉ lệ ảnh đúng tìm được trên tổng số ảnh đúng có trong CSDL
       Hit@1, Hit@5  có ít nhất một ảnh đúng ở vị trí 1 / trong top-5
       MRR           nghịch đảo thứ hạng của ảnh đúng ĐẦU TIÊN
       mAP@5         độ chính xác trung bình, có tính đến thứ tự trong top-5

  B. Khả năng nhận ra "người lạ" (bài toán tập mở)
       So sánh phân bố điểm cao nhất của 100 truy vấn cùng người với 50 truy vấn
       người lạ, rồi tính AUC và ngưỡng tốt nhất để phân biệt hai nhóm.

  C. Đóng góp của từng nhóm đặc trưng (thí nghiệm loại bỏ)
       Chạy lại toàn bộ đánh giá khi CHỈ dùng một nhóm, và khi BỎ một nhóm.
       Đây là bằng chứng định lượng cho "giá trị thông tin" của từng nhóm
       mà phần 2 của đề bài yêu cầu trình bày.

  D. Hiệu năng
       Thời gian trung bình của từng khối và thời gian đáp ứng một truy vấn.

Kết quả được in ra màn hình, ghi ra results/danh_gia.csv (chi tiết từng truy vấn),
results/tom_tat.json và ba biểu đồ trong results/.

Chạy:
    python 3_evaluate.py
    python 3_evaluate.py --bo-qua-loai-bo     # chạy nhanh, bỏ phần C
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import config as C
from feature_extractors import BLOCK_SLICES, SUB_BLOCKS, TEN_NHOM_VN
from search_engine import HeTimKiem

TOP_K = C.TOP_K


# ===================================================================== #
#  CHỈ SỐ                                                               #
# ===================================================================== #
def chi_so_mot_truy_van(pid_that, pid_xep_hang, n_dung_trong_csdl, k=TOP_K):
    """Tính mọi chỉ số xếp hạng cho MỘT truy vấn.

    pid_xep_hang : mảng person_id của toàn bộ gallery, đã sắp theo điểm giảm dần
    n_dung_trong_csdl : số ảnh của người đó thực sự có trong CSDL
    """
    dung = (pid_xep_hang == pid_that)
    top = dung[:k]
    tran = min(n_dung_trong_csdl, k) / k

    p5 = top.sum() / k
    r5 = top.sum() / max(n_dung_trong_csdl, 1)
    vi_tri = np.flatnonzero(dung)
    hang_dau = int(vi_tri[0]) + 1 if len(vi_tri) else None

    # Average Precision trong top-k
    ap, so_dung = 0.0, 0
    for i in range(k):
        if top[i]:
            so_dung += 1
            ap += so_dung / (i + 1)
    ap /= max(min(n_dung_trong_csdl, k), 1)

    return {
        "precision_at_5": float(p5),
        "tran_precision": float(tran),
        "precision_chuan_hoa": float(p5 / tran) if tran > 0 else 0.0,
        "recall_at_5": float(r5),
        "hit_at_1": int(bool(dung[0])),
        "hit_at_5": int(top.any()),
        "hang_dung_dau_tien": hang_dau,
        "mrr": 1.0 / hang_dau if hang_dau else 0.0,
        "ap_at_5": float(ap),
        "so_anh_dung_trong_csdl": int(n_dung_trong_csdl),
    }


def auc_roc(diem_duong, diem_am):
    """AUC bằng thống kê Mann-Whitney U, không cần sklearn."""
    d, a = np.asarray(diem_duong), np.asarray(diem_am)
    if len(d) == 0 or len(a) == 0:
        return float("nan")
    gop = np.concatenate([d, a])
    hang = np.argsort(np.argsort(gop)) + 1.0
    # xử lý giá trị trùng bằng hạng trung bình
    for v in np.unique(gop):
        m = gop == v
        if m.sum() > 1:
            hang[m] = hang[m].mean()
    r1 = hang[:len(d)].sum()
    u = r1 - len(d) * (len(d) + 1) / 2
    return float(u / (len(d) * len(a)))


def nguong_tot_nhat(diem_duong, diem_am):
    """Ngưỡng cho độ chính xác cân bằng cao nhất khi phân biệt 2 nhóm."""
    moc = np.unique(np.concatenate([diem_duong, diem_am]))
    tot, nguong = -1.0, None
    for t in moc:
        tpr = (np.asarray(diem_duong) >= t).mean()
        tnr = (np.asarray(diem_am) < t).mean()
        bal = (tpr + tnr) / 2
        if bal > tot:
            tot, nguong = bal, float(t)
    return nguong, float(tot)


# ===================================================================== #
#  ĐÁNH GIÁ CHÍNH                                                       #
# ===================================================================== #
def chay_danh_gia(he: HeTimKiem):
    """Chạy toàn bộ 150 truy vấn, trả về (danh sách chi tiết, thời gian từng khối)."""
    pid_gallery = np.array([he.meta[i]["person_id"] for i in he.ids])
    dem_theo_nguoi = defaultdict(int)
    for p in pid_gallery:
        dem_theo_nguoi[p] += 1

    truy_van = (he.db.danh_sach_anh("query_same") +
                he.db.danh_sach_anh("query_unseen"))
    chi_tiet, tg_cong = [], defaultdict(float)

    for i, a in enumerate(truy_van, 1):
        duong_dan = C.ROOT / a["rel_path"]
        phien = he.truy_van(duong_dan, top_k=TOP_K)
        for k, v in phien.thoi_gian.items():
            tg_cong[k] += v

        diem = he.M_pca @ phien.vector_pca
        thu_tu = np.argsort(-diem)
        pid_xep = pid_gallery[thu_tu]
        diem_xep = diem[thu_tu]

        ban_ghi = {
            "file_name": a["file_name"],
            "split": a["split"],
            "person_id": a["person_id"],
            "diem_cao_nhat": float(diem_xep[0]),
            "diem_thu_5": float(diem_xep[TOP_K - 1]),
            "top5_person": ",".join(str(p) for p in pid_xep[:TOP_K]),
        }
        if a["split"] == "query_same":
            ban_ghi.update(chi_so_mot_truy_van(
                a["person_id"], pid_xep, dem_theo_nguoi[a["person_id"]]))
        chi_tiet.append(ban_ghi)

        if i % 25 == 0 or i == len(truy_van):
            print(f"  đã xử lý {i}/{len(truy_van)} truy vấn", flush=True)

    for k in tg_cong:
        tg_cong[k] /= len(truy_van)
    return chi_tiet, dict(tg_cong)


# ===================================================================== #
#  THÍ NGHIỆM LOẠI BỎ NHÓM ĐẶC TRƯNG                                    #
# ===================================================================== #
def thi_nghiem_loai_bo(he: HeTimKiem):
    """Đo Hit@1 / Hit@5 / mAP@5 khi chỉ dùng một nhóm và khi bỏ một nhóm.

    Làm việc trực tiếp trên vector thô đã lưu sẵn trong CSDL nên rất nhanh:
    không phải xử lý lại ảnh, chỉ cắt cột và nhân ma trận.
    """
    ids_q, Q = he.db.lay_ma_tran_tho("query_same")
    if len(ids_q) == 0:
        return []
    meta_q = he.db.thong_tin_anh(ids_q)
    pid_q = np.array([meta_q[i]["person_id"] for i in ids_q])
    pid_g = np.array([he.meta[i]["person_id"] for i in he.ids])
    dem = defaultdict(int)
    for p in pid_g:
        dem[p] += 1

    def do(cot):
        """cot: mảng chỉ số cột được giữ lại.

        Dùng ĐÚNG cách chuẩn hoá của hệ thống thật (z-score theo từng chiều, tham
        số lấy từ tập gallery, rồi chuẩn hoá L2) để các con số so sánh được với
        bảng A. Bỏ qua bước PCA vì PCA chỉ là phép xoay trục giữ phương sai, gần
        như không đổi thứ hạng, trong khi bỏ nó đi giúp thí nghiệm chạy tức thì.
        """
        g0, q0 = he.M_tho[:, cot], Q[:, cot]
        mu = g0.mean(axis=0)
        sd = g0.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1e-8)
        g = (g0 - mu) / sd
        q = (q0 - mu) / sd
        g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        S = q @ g.T
        kq = defaultdict(list)
        for r in range(len(pid_q)):
            xep = pid_g[np.argsort(-S[r])]
            m = chi_so_mot_truy_van(pid_q[r], xep, dem[pid_q[r]])
            for k in ("hit_at_1", "hit_at_5", "ap_at_5", "precision_chuan_hoa", "mrr"):
                kq[k].append(m[k])
        return {k: float(np.mean(v)) for k, v in kq.items()}

    tat_ca = np.arange(he.M_tho.shape[1])
    bang = [{"cau_hinh": "Đầy đủ 4 nhóm (1 286 chiều)", "so_chieu": len(tat_ca), **do(tat_ca)}]
    for ten, sl in BLOCK_SLICES.items():
        cot = np.arange(sl.start, sl.stop)
        bang.append({"cau_hinh": f"CHỈ nhóm {TEN_NHOM_VN[ten]}",
                     "so_chieu": len(cot), **do(cot)})
    for ten, sl in BLOCK_SLICES.items():
        cot = np.setdiff1d(tat_ca, np.arange(sl.start, sl.stop))
        bang.append({"cau_hinh": f"BỎ nhóm {TEN_NHOM_VN[ten]}",
                     "so_chieu": len(cot), **do(cot)})
    # Chi tiết hơn: từng khối con trong 12 khối, để thấy bộ mô tả nào mang
    # nhiều thông tin định danh nhất.
    for ten, d, n, _ in SUB_BLOCKS:
        cot = np.arange(d, d + n)
        bang.append({"cau_hinh": f"  khối con: {ten}", "so_chieu": n, **do(cot)})
    return bang


# ===================================================================== #
#  BIỂU ĐỒ                                                              #
# ===================================================================== #
def ve_bieu_do(chi_tiet, bang_loai_bo, thu_muc: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    thu_muc.mkdir(parents=True, exist_ok=True)
    da_ve = []

    same = [r for r in chi_tiet if r["split"] == "query_same"]
    unseen = [r for r in chi_tiet if r["split"] == "query_unseen"]

    # --- 1. Phân bố điểm cao nhất: cùng người và người lạ ---------------- #
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    d1 = [r["diem_cao_nhat"] for r in same]
    d2 = [r["diem_cao_nhat"] for r in unseen]
    bins = np.linspace(min(d1 + d2), max(d1 + d2), 30)
    ax.hist(d1, bins=bins, alpha=.72, label=f"Cùng người (n={len(d1)})", color="#2a7ab0")
    ax.hist(d2, bins=bins, alpha=.72, label=f"Người lạ (n={len(d2)})", color="#d9742b")
    ng, bal = nguong_tot_nhat(d1, d2)
    ax.axvline(ng, color="#444", ls="--", lw=1.2,
               label=f"Ngưỡng {ng:.3f} (chính xác cân bằng {bal:.1%})")
    ax.set_xlabel("Độ tương đồng cosine cao nhất")
    ax.set_ylabel("Số truy vấn")
    ax.set_title("Phân bố điểm cao nhất theo loại truy vấn")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = thu_muc / "bd1_phan_bo_diem.png"
    fig.savefig(p); plt.close(fig); da_ve.append(p)

    # --- 2. Thứ hạng của ảnh đúng đầu tiên ------------------------------ #
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    hang = [r["hang_dung_dau_tien"] or 0 for r in same]
    moc = [1, 2, 3, 4, 5, 10, 20, 50, 100, 10 ** 9]
    nhan = ["1", "2", "3", "4", "5", "6-10", "11-20", "21-50", "51-100", ">100"]
    dem = []
    truoc = 0
    for m in moc:
        dem.append(sum(1 for h in hang if h and truoc < h <= m))
        truoc = m
    mau = ["#2a7ab0"] * 5 + ["#9bb7cc"] * 5
    ax.bar(nhan, dem, color=mau)
    for i, v in enumerate(dem):
        if v:
            ax.text(i, v + .6, str(v), ha="center", fontsize=8)
    ax.set_xlabel("Thứ hạng của ảnh đúng đầu tiên")
    ax.set_ylabel("Số truy vấn")
    ax.set_title(f"Vị trí ảnh đúng đầu tiên trong {len(same)} truy vấn cùng người\n"
                 f"(màu đậm = lọt vào top-5)")
    fig.tight_layout()
    p = thu_muc / "bd2_thu_hang.png"
    fig.savefig(p); plt.close(fig); da_ve.append(p)

    # --- 3. Đóng góp của từng nhóm đặc trưng ---------------------------- #
    if bang_loai_bo:
        chi = [r for r in bang_loai_bo if r["cau_hinh"].startswith("CHỈ nhóm")]
        bo = [r for r in bang_loai_bo if r["cau_hinh"].startswith("BỎ nhóm")]
        day_du = bang_loai_bo[0]["hit_at_5"]
        ten = [r["cau_hinh"].replace("CHỈ nhóm ", "") for r in chi]
        x = np.arange(len(ten))
        fig, ax = plt.subplots(figsize=(6.6, 3.6))
        ax.bar(x - .2, [r["hit_at_5"] for r in chi], .38,
               label="Chỉ dùng nhóm này", color="#2a7ab0")
        ax.bar(x + .2, [r["hit_at_5"] for r in bo], .38,
               label="Bỏ nhóm này đi", color="#d9742b")
        ax.axhline(day_du, color="#444", ls="--", lw=1.2,
                   label=f"Đầy đủ 4 nhóm = {day_du:.3f}")
        ax.set_xticks(x); ax.set_xticklabels(ten)
        ax.set_ylabel("Hit@5")
        ax.set_title("Đóng góp của từng nhóm đặc trưng")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = thu_muc / "bd3_dong_gop_nhom.png"
        fig.savefig(p); plt.close(fig); da_ve.append(p)

    # --- 4. Đường cong phương sai tích luỹ của PCA ---------------------- #
    f = C.DB_DIR / "pca_variance.npy"
    if f.exists():
        ev = np.load(f)
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        tich = np.cumsum(ev)
        ax.plot(np.arange(1, len(tich) + 1), tich, color="#2a7ab0", lw=1.6)
        for m in (32, 64, 128, 256):
            if m <= len(tich):
                ax.plot(m, tich[m - 1], "o", ms=4, color="#d9742b")
                ax.annotate(f"{m} chiều: {tich[m-1]:.2%}", (m, tich[m - 1]),
                            textcoords="offset points", xytext=(6, -10), fontsize=7.5)
        ax.set_xlabel("Số thành phần chính giữ lại")
        ax.set_ylabel("Phương sai tích luỹ")
        ax.set_title("Phương sai giữ lại theo số chiều PCA")
        ax.grid(alpha=.3)
        fig.tight_layout()
        p = thu_muc / "bd4_pca_phuong_sai.png"
        fig.savefig(p); plt.close(fig); da_ve.append(p)

    return da_ve


# ===================================================================== #
def main():
    ap = argparse.ArgumentParser(description="Đánh giá hệ thống (Phần 4c)")
    ap.add_argument("--bo-qua-loai-bo", action="store_true",
                    help="bỏ thí nghiệm loại bỏ nhóm đặc trưng cho nhanh")
    ap.add_argument("--thu-muc-ra", default=None)
    args = ap.parse_args()

    ra = Path(args.thu_muc_ra) if args.thu_muc_ra else C.RESULT_DIR
    ra.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with HeTimKiem() as he:
        print(f"CSDL: {he.so_anh:,} ảnh. Bắt đầu chạy các truy vấn đánh giá.")
        chi_tiet, tg = chay_danh_gia(he)
        bang_loai_bo = [] if args.bo_qua_loai_bo else thi_nghiem_loai_bo(he)

    same = [r for r in chi_tiet if r["split"] == "query_same"]
    unseen = [r for r in chi_tiet if r["split"] == "query_unseen"]

    def tb(k):
        return float(np.mean([r[k] for r in same]))

    g = "=" * 78
    print("\n" + g)
    print("A. CHỈ SỐ XẾP HẠNG TRÊN {} TRUY VẤN CÙNG NGƯỜI".format(len(same)))
    print(g)
    bang_a = [
        ("Precision@5", tb("precision_at_5"),
         "tỉ lệ ảnh đúng trong 5 kết quả trả về"),
        ("Trần Precision@5", tb("tran_precision"),
         "mức tối đa có thể đạt, do nhiều người có dưới 5 ảnh"),
        ("Precision@5 chuẩn hoá", tb("precision_chuan_hoa"),
         "Precision@5 chia cho trần"),
        ("Recall@5", tb("recall_at_5"),
         "tỉ lệ ảnh đúng tìm được trên tổng số ảnh đúng"),
        ("Hit@1", tb("hit_at_1"), "kết quả số 1 đúng người"),
        ("Hit@5", tb("hit_at_5"), "có ít nhất 1 ảnh đúng trong top-5"),
        ("MRR", tb("mrr"), "nghịch đảo thứ hạng ảnh đúng đầu tiên"),
        ("mAP@5", tb("ap_at_5"), "độ chính xác trung bình, có tính thứ tự"),
    ]
    for ten, v, mo_ta in bang_a:
        print(f"  {ten:<24}{v:>8.4f}   {mo_ta}")

    print("\n  Phân bố thứ hạng ảnh đúng đầu tiên:")
    for lo, nhan in ((1, "hạng 1"), (5, "top-5"), (10, "top-10"), (50, "top-50")):
        n = sum(1 for r in same if r["hang_dung_dau_tien"] and r["hang_dung_dau_tien"] <= lo)
        print(f"    trong {nhan:<8}: {n:>3}/{len(same)} ({n / len(same):.1%})")
    khong = sum(1 for r in same if r["hang_dung_dau_tien"] is None)
    print(f"    không tìm thấy  : {khong:>3}/{len(same)}")

    # --- B ------------------------------------------------------------- #
    print("\n" + g)
    print("B. KHẢ NĂNG NHẬN RA NGƯỜI LẠ (bài toán tập mở)")
    print(g)
    d1 = np.array([r["diem_cao_nhat"] for r in same])
    d2 = np.array([r["diem_cao_nhat"] for r in unseen])
    auc = auc_roc(d1, d2)
    ng, bal = nguong_tot_nhat(d1, d2)
    print(f"  Điểm cao nhất, nhóm cùng người : trung bình {d1.mean():.4f}  "
          f"độ lệch chuẩn {d1.std():.4f}")
    print(f"  Điểm cao nhất, nhóm người lạ   : trung bình {d2.mean():.4f}  "
          f"độ lệch chuẩn {d2.std():.4f}")
    print(f"  AUC phân biệt hai nhóm         : {auc:.4f}")
    print(f"  Ngưỡng tốt nhất                : {ng:.4f} "
          f"(độ chính xác cân bằng {bal:.1%})")
    print(f"    - truy vấn cùng người vượt ngưỡng : {(d1 >= ng).mean():.1%}")
    print(f"    - truy vấn người lạ dưới ngưỡng   : {(d2 < ng).mean():.1%}")

    # --- C ------------------------------------------------------------- #
    if bang_loai_bo:
        print("\n" + g)
        print("C. ĐÓNG GÓP CỦA TỪNG NHÓM ĐẶC TRƯNG")
        print(g)
        print(f"  {'Cấu hình':<32}{'Số chiều':>9}{'Hit@1':>9}{'Hit@5':>9}"
              f"{'mAP@5':>9}{'P@5 ch.hoá':>12}")
        print("  " + "-" * 80)
        for r in bang_loai_bo:
            print(f"  {r['cau_hinh']:<32}{r['so_chieu']:>9}{r['hit_at_1']:>9.3f}"
                  f"{r['hit_at_5']:>9.3f}{r['ap_at_5']:>9.3f}"
                  f"{r['precision_chuan_hoa']:>12.3f}")

    # --- D ------------------------------------------------------------- #
    print("\n" + g)
    print("D. HIỆU NĂNG (trung bình trên {} truy vấn)".format(len(chi_tiet)))
    print(g)
    tong = sum(tg.values())
    for k in sorted(tg):
        print(f"  {k.split('_', 1)[1].replace('_', ' '):<22}"
              f"{tg[k] * 1000:>8.1f} ms  ({tg[k] / tong:>5.1%})")
    print(f"  {'TỔNG MỘT TRUY VẤN':<22}{tong * 1000:>8.1f} ms")

    # --- Ghi tệp -------------------------------------------------------- #
    import csv
    khoa = sorted({k for r in chi_tiet for k in r})
    with open(ra / "danh_gia.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=khoa)
        w.writeheader()
        w.writerows(chi_tiet)

    tom_tat = {
        "so_anh_csdl": None,
        "so_truy_van_cung_nguoi": len(same),
        "so_truy_van_nguoi_la": len(unseen),
        "chi_so": {ten: v for ten, v, _ in bang_a},
        "tap_mo": {"auc": auc, "nguong": ng, "chinh_xac_can_bang": bal,
                   "diem_tb_cung_nguoi": float(d1.mean()),
                   "diem_tb_nguoi_la": float(d2.mean())},
        "loai_bo_nhom": bang_loai_bo,
        "thoi_gian_ms": {k: v * 1000 for k, v in tg.items()},
    }
    with open(ra / "tom_tat.json", "w", encoding="utf-8") as f:
        json.dump(tom_tat, f, ensure_ascii=False, indent=2)

    hinh = ve_bieu_do(chi_tiet, bang_loai_bo, ra)

    print("\n" + g)
    print(f"Đã ghi chi tiết   : {ra / 'danh_gia.csv'}")
    print(f"Đã ghi tóm tắt    : {ra / 'tom_tat.json'}")
    for h in hinh:
        print(f"Đã vẽ biểu đồ     : {h}")
    print(f"Tổng thời gian chạy: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
