"""
2_search.py
===========
PHẦN 4 của đề bài: tìm 5 ảnh giống nhất với một ảnh chân dung đầu vào.

Script in ra đầy đủ các KẾT QUẢ TRUNG GIAN theo yêu cầu 4b:
    - thông số tiền xử lý và tách nền;
    - thống kê từng nhóm đặc trưng của ảnh truy vấn;
    - vài giá trị đầu của vector thô và vector sau PCA;
    - bảng top-5 kèm độ tương đồng tổng hợp và độ tương đồng riêng từng nhóm;
    - thời gian chạy của từng khối.

Đồng thời xuất một ảnh ghép (ảnh truy vấn + 5 kết quả) ra thư mục results/.

Chạy:
    python 2_search.py --query data/queries/q_same_001_p0184.jpg
    python 2_search.py --query anh_cua_toi.jpg --chua-can-chinh
    python 2_search.py --query ... --topk 10 --khong-ve
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from search_engine import HeTimKiem, PhienTruyVan


# ===================================================================== #
#  IN KẾT QUẢ TRUNG GIAN                                                #
# ===================================================================== #
def in_ket_qua(phien: PhienTruyVan, he: HeTimKiem, pid_that=None):
    g = "=" * 78
    print(g)
    print(f"ẢNH TRUY VẤN: {phien.duong_dan_truy_van.name}")
    print(g)

    # --- Khối 1 + 2 --------------------------------------------------- #
    h, w = phien.anh_goc.shape[:2]
    tp = int((phien.mat_na > 0).sum())
    tong = phien.mat_na.size
    print("\n[Khối 1-2] TIỀN XỬ LÝ VÀ TÁCH NỀN")
    print(f"  Kích thước ảnh gốc        : {w} x {h}")
    print(f"  Sau căn chỉnh             : {phien.anh_can_chinh.shape[1]} x "
          f"{phien.anh_can_chinh.shape[0]}")
    if phien.ghi_chu:
        print(f"  Thông số căn chỉnh        : {phien.ghi_chu}")
    print(f"  Điểm ảnh thuộc vùng người : {tp:,} / {tong:,} ({tp / tong:.1%})")

    # --- Khối 3 ------------------------------------------------------- #
    print("\n[Khối 3] TRÍCH ĐẶC TRƯNG - thống kê từng nhóm (sau khi chuẩn hoá L2 riêng)")
    print(f"  {'Nhóm':<12}{'Số chiều':>9}{'Nhỏ nhất':>11}{'Lớn nhất':>11}"
          f"{'Trung bình':>12}{'Độ lệch chuẩn':>15}{'Chiều khác 0':>14}")
    print("  " + "-" * 84)
    for r in phien.thong_ke_nhom():
        print(f"  {r['nhom']:<12}{r['so_chieu']:>9}{r['min']:>11.4f}{r['max']:>11.4f}"
              f"{r['trung_binh']:>12.5f}{r['do_lech_chuan']:>15.5f}"
              f"{r['so_chieu_khac_0']:>14}")
    v = phien.vector_tho
    print(f"  Vector thô: {len(v)} chiều, độ dài L2 = {np.linalg.norm(v):.6f}")
    print(f"    8 giá trị đầu: {np.array2string(v[:8], precision=5, separator=', ')}")

    # --- Khối 4 ------------------------------------------------------- #
    z = phien.vector_pca
    print(f"\n[Khối 4] GIẢM CHIỀU PCA: {len(v)} -> {len(z)} chiều "
          f"(nén {len(v) / len(z):.1f} lần), độ dài L2 = {np.linalg.norm(z):.6f}")
    print(f"    8 giá trị đầu: {np.array2string(z[:8], precision=5, separator=', ')}")

    # --- Khối 5 ------------------------------------------------------- #
    print(f"\n[Khối 5] SO KHỚP với {he.so_anh:,} ảnh trong CSDL - TOP {len(phien.ket_qua)}")
    print(f"  {'Hạng':>5}  {'Tên tệp':<24}{'Người':>7}{'Tổng hợp':>11}"
          f"{'Màu sắc':>10}{'Kết cấu':>10}{'Hình dáng':>11}{'Không gian':>12}")
    print("  " + "-" * 92)
    for r in phien.ket_qua:
        dau = ""
        if pid_that is not None:
            dau = "  <- đúng người" if r.person_id == pid_that else ""
        print(f"  {r.hang:>5}  {r.file_name:<24}{r.person_id:>7}"
              f"{r.do_tuong_dong:>11.4f}"
              f"{r.theo_nhom['Màu sắc']:>10.4f}{r.theo_nhom['Kết cấu']:>10.4f}"
              f"{r.theo_nhom['Hình dáng']:>11.4f}{r.theo_nhom['Không gian']:>12.4f}{dau}")

    if pid_that is not None:
        dung = sum(1 for r in phien.ket_qua if r.person_id == pid_that)
        print(f"\n  Người thật của ảnh truy vấn: {pid_that} | "
              f"số ảnh đúng trong top-{len(phien.ket_qua)}: {dung}")

    # --- Thời gian ----------------------------------------------------- #
    print("\n[Thời gian chạy từng khối]")
    tong_tg = sum(phien.thoi_gian.values())
    for k, t in phien.thoi_gian.items():
        ten = k.split("_", 1)[1].replace("_", " ")
        print(f"  {ten:<22}{t * 1000:>8.1f} ms  ({t / tong_tg:>5.1%})")
    print(f"  {'TỔNG':<22}{tong_tg * 1000:>8.1f} ms")
    print()


# ===================================================================== #
#  VẼ ẢNH GHÉP KẾT QUẢ                                                  #
# ===================================================================== #
def ve_ket_qua(phien: PhienTruyVan, duong_dan_ra: Path, pid_that=None):
    """Ghép ảnh truy vấn và top-K thành một bức ảnh duy nhất để đưa vào báo cáo."""
    S, LE, CHU = 256, 12, 56                      # cỡ ô, lề, chiều cao dải chữ
    n = len(phien.ket_qua)
    W = LE + (S + LE) * (n + 1)
    H = CHU + S + CHU + LE
    canvas = np.full((H, W, 3), 255, np.uint8)

    def dat(img, x, nhan_tren, nhan_duoi, mau_vien):
        o = cv2.resize(img, (S, S), interpolation=cv2.INTER_AREA)
        canvas[CHU:CHU + S, x:x + S] = o
        cv2.rectangle(canvas, (x - 2, CHU - 2), (x + S + 1, CHU + S + 1), mau_vien, 3)
        for i, (txt, dy, co) in enumerate([(nhan_tren, -14, 0.52), (nhan_duoi, S + 22, 0.48)]):
            cv2.putText(canvas, txt, (x, CHU + dy), cv2.FONT_HERSHEY_SIMPLEX, co,
                        (20, 20, 20), 1, cv2.LINE_AA)

    dat(phien.anh_can_chinh, LE, "ANH TRUY VAN",
        phien.duong_dan_truy_van.name[:26], (30, 30, 200))

    for r in phien.ket_qua:
        x = LE + (S + LE) * r.hang
        img = cv2.imread(str(r.duong_dan))
        if img is None:
            continue
        if pid_that is None:
            mau = (120, 120, 120)
        else:
            mau = (60, 170, 60) if r.person_id == pid_that else (160, 160, 160)
        dat(img, x, f"#{r.hang}  sim = {r.do_tuong_dong:.4f}",
            f"{r.file_name}  (nguoi {r.person_id})", mau)

    duong_dan_ra.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(duong_dan_ra), canvas)
    return duong_dan_ra


def ve_trung_gian(phien: PhienTruyVan, duong_dan_ra: Path):
    """Ảnh ghép 3 phần: ảnh căn chỉnh | mặt nạ tách nền | ảnh đã tách nền."""
    a = phien.anh_can_chinh
    m = (phien.mat_na > 0).astype(np.uint8) * 255
    m3 = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    tach = cv2.bitwise_and(a, a, mask=m)
    tach[m == 0] = 255
    ghep = np.hstack([a, m3, tach])
    nhan = ["1. Da can chinh 256x256", "2. Mat na tach nen", "3. Da tach nen"]
    dai = np.full((34, ghep.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(nhan):
        cv2.putText(dai, t, (i * a.shape[1] + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (20, 20, 20), 1, cv2.LINE_AA)
    duong_dan_ra.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(duong_dan_ra), np.vstack([dai, ghep]))
    return duong_dan_ra


# ===================================================================== #
def main():
    ap = argparse.ArgumentParser(
        description="Tìm 5 ảnh chân dung giống nhất (Phần 4)")
    ap.add_argument("--query", required=True, help="đường dẫn ảnh truy vấn")
    ap.add_argument("--topk", type=int, default=C.TOP_K)
    ap.add_argument("--chua-can-chinh", action="store_true",
                    help="ảnh chưa qua căn chỉnh (ảnh chụp thường, ảnh tải về)")
    ap.add_argument("--khong-ve", action="store_true", help="không xuất ảnh kết quả")
    ap.add_argument("--thu-muc-ra", default=None, help="thư mục lưu ảnh kết quả")
    args = ap.parse_args()

    duong_dan = Path(args.query).expanduser()
    if not duong_dan.exists():
        raise SystemExit(f"Không thấy tệp: {duong_dan}")

    with HeTimKiem() as he:
        # Nếu ảnh truy vấn có trong CSDL thì lấy luôn person_id thật để chấm điểm.
        pid_that = None
        r = he.db.con.execute(
            "SELECT person_id FROM images WHERE file_name=?", (duong_dan.name,)).fetchone()
        if r:
            pid_that = r[0]

        phien = he.truy_van(duong_dan, top_k=args.topk,
                            da_can_chinh=False if args.chua_can_chinh else None)
        in_ket_qua(phien, he, pid_that)

        if not args.khong_ve:
            ra = Path(args.thu_muc_ra) if args.thu_muc_ra else C.RESULT_DIR
            ten = duong_dan.stem
            p1 = ve_ket_qua(phien, ra / f"ketqua_{ten}.jpg", pid_that)
            p2 = ve_trung_gian(phien, ra / f"trunggian_{ten}.jpg")
            print(f"Đã lưu ảnh kết quả : {p1}")
            print(f"Đã lưu ảnh trung gian: {p2}")


if __name__ == "__main__":
    main()
