"""
make_figures.py
===============
Sinh các hình minh hoạ đưa vào báo cáo:

    h_sodo_khoi.png      sơ đồ khối toàn hệ thống (yêu cầu 4a)
    h_trunggian_*.jpg    ảnh gốc / mặt nạ / ảnh đã tách nền của một truy vấn (4b)
    h_ketqua_*.jpg       ảnh truy vấn kèm top-5 (4b)
    h_bang_diem.png      bảng điểm chi tiết của một truy vấn (4b)

Chạy:
    python make_figures.py
    python make_figures.py --query data/queries/q_same_007_p0012.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import config as C

plt.rcParams.update({"font.size": 9, "figure.dpi": 170,
                     "font.family": "DejaVu Sans"})

XANH, CAM, XAM, VIEN = "#2a7ab0", "#d9742b", "#eef2f6", "#5b6b7a"


# ===================================================================== #
def so_do_khoi(duong_dan_ra: Path):
    """Sơ đồ khối 5 module: chức năng, dữ liệu vào, dữ liệu ra."""
    khoi = [
        ("1. TIỀN XỬ LÝ",
         "Phát hiện mặt bằng YuNet\nCăn chỉnh theo 2 mắt",
         "Vào: ảnh bất kỳ (JPEG/PNG)",
         "Ra: ảnh 256x256 đã căn chỉnh\n+ 5 điểm mốc"),
        ("2. TÁCH NỀN",
         "GrabCut có ràng buộc\nellipse hình học",
         "Vào: ảnh 256x256",
         "Ra: mặt nạ nhị phân\n256x256"),
        ("3. TRÍCH ĐẶC TRƯNG",
         "4 nhóm: Màu sắc 282, Kết cấu 115\nHình dáng 345, Không gian 544\nChuẩn hoá L2 hai cấp",
         "Vào: ảnh + mặt nạ + điểm mốc",
         "Ra: vector thô\n1 286 chiều"),
        ("4. GIẢM CHIỀU",
         "z-score theo từng chiều\nrồi chiếu qua PCA",
         "Vào: vector 1 286 chiều",
         "Ra: vector 256 chiều\n(đã chuẩn hoá L2)"),
        ("5. SO KHỚP & XẾP HẠNG",
         "Cosine với toàn bộ CSDL\nSắp giảm dần, lấy 5 ảnh đầu",
         "Vào: vector 256 chiều\n+ ma trận CSDL 1000x256",
         "Ra: TOP-5 ảnh giống nhất\n+ điểm tương đồng"),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 9.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, len(khoi) * 1.72 + 1.5); ax.axis("off")

    y = len(khoi) * 1.72 + 0.55
    ax.text(5, y + 0.35, "SƠ ĐỒ KHỐI HỆ THỐNG TÌM KIẾM ẢNH CHÂN DUNG",
            ha="center", fontsize=11.5, fontweight="bold")

    for i, (ten, chuc_nang, vao, ra) in enumerate(khoi):
        y -= 1.72
        hop = mpatches.FancyBboxPatch(
            (1.55, y), 6.9, 1.16, boxstyle="round,pad=0.06,rounding_size=0.1",
            linewidth=1.4, edgecolor=VIEN, facecolor=XAM)
        ax.add_patch(hop)
        ax.text(5.0, y + 0.93, ten, ha="center", fontsize=9.6,
                fontweight="bold", color=XANH)
        ax.text(5.0, y + 0.43, chuc_nang, ha="center", va="center", fontsize=8.1)
        ax.text(1.42, y + 0.86, vao, ha="right", va="top", fontsize=7.3, color="#333")
        ax.text(8.58, y + 0.86, ra, ha="left", va="top", fontsize=7.3, color="#333")

        if i < len(khoi) - 1:
            ax.annotate("", xy=(5, y - 0.52), xytext=(5, y - 0.04),
                        arrowprops=dict(arrowstyle="-|>", lw=1.6, color=CAM))

    ax.annotate("", xy=(5, y - 0.52), xytext=(5, y - 0.04),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=CAM))
    ax.text(5, y - 0.78, "5 ảnh giống nhất, xếp theo độ tương đồng giảm dần",
            ha="center", fontsize=8.6, fontweight="bold", color=CAM)

    # Chú thích hai pha, đặt dưới sơ đồ để không đè lên nhãn vào/ra
    ax.text(2.6, y - 1.25,
            "Pha OFFLINE (chạy một lần)\nKhối 1-2-3 chạy cho 1 000 ảnh,\n"
            "khối 4 huấn luyện PCA,\nkết quả ghi vào database.db",
            fontsize=7.2, va="top", ha="center", color="#444",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff8ef", ec=CAM, lw=0.9))
    ax.text(7.4, y - 1.25,
            "Pha ONLINE (mỗi lần truy vấn)\nCả 5 khối chạy cho 1 ảnh đầu vào,\n"
            "thời gian đáp ứng khoảng 120 ms",
            fontsize=7.2, va="top", ha="center", color="#444",
            bbox=dict(boxstyle="round,pad=0.4", fc="#eef5fa", ec=XANH, lw=0.9))
    ax.set_ylim(y - 2.5, len(khoi) * 1.72 + 1.5)

    duong_dan_ra.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(duong_dan_ra, bbox_inches="tight")
    plt.close(fig)
    return duong_dan_ra


# ===================================================================== #
def bang_diem(phien, pid_that, duong_dan_ra: Path):
    """Bảng điểm top-5: tổng hợp và theo từng nhóm, vẽ dưới dạng hình."""
    cot = ["Hạng", "Tên tệp", "Người", "Tổng hợp",
           "Màu sắc", "Kết cấu", "Hình dáng", "Không gian"]
    dong, mau_dong = [], []
    for r in phien.ket_qua:
        dung = pid_that is not None and r.person_id == pid_that
        dong.append([str(r.hang), r.file_name, str(r.person_id),
                     f"{r.do_tuong_dong:.4f}",
                     f"{r.theo_nhom['Màu sắc']:.3f}",
                     f"{r.theo_nhom['Kết cấu']:.3f}",
                     f"{r.theo_nhom['Hình dáng']:.3f}",
                     f"{r.theo_nhom['Không gian']:.3f}"])
        mau_dong.append("#e4f1e4" if dung else "#ffffff")

    fig, ax = plt.subplots(figsize=(8.4, 0.46 * (len(dong) + 2)))
    ax.axis("off")
    t = ax.table(cellText=dong, colLabels=cot, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(8.2); t.scale(1, 1.45)
    for (i, j), o in t.get_celld().items():
        o.set_edgecolor("#c8d2db")
        if i == 0:
            o.set_facecolor(XANH); o.set_text_props(color="w", fontweight="bold")
        else:
            o.set_facecolor(mau_dong[i - 1])
    tieu_de = f"Top-5 cho truy vấn {phien.duong_dan_truy_van.name}"
    if pid_that is not None:
        tieu_de += f"   (người thật: {pid_that}, dòng tô xanh = đúng người)"
    ax.set_title(tieu_de, fontsize=9.4, pad=12)
    fig.savefig(duong_dan_ra, bbox_inches="tight")
    plt.close(fig)
    return duong_dan_ra


# ===================================================================== #
def main():
    ap = argparse.ArgumentParser(description="Sinh hình minh hoạ cho báo cáo")
    ap.add_argument("--query", default=None,
                    help="ảnh truy vấn dùng làm ví dụ; mặc định tự chọn một ảnh đúng")
    ap.add_argument("--thu-muc-ra", default=None)
    args = ap.parse_args()

    ra = Path(args.thu_muc_ra) if args.thu_muc_ra else C.RESULT_DIR
    ra.mkdir(parents=True, exist_ok=True)
    da_ve = [so_do_khoi(ra / "h_sodo_khoi.png")]

    # Cần CSDL cho các hình còn lại
    try:
        from search_engine import HeTimKiem
        from importlib import import_module
        ve = import_module("2_search") if Path("2_search.py").exists() else None
    except Exception as e:
        print(f"Chưa dựng được CSDL nên chỉ vẽ sơ đồ khối ({e}).")
        for p in da_ve:
            print(f"  đã vẽ: {p}")
        return

    import importlib.util
    spec = importlib.util.spec_from_file_location("tim_kiem", C.ROOT / "2_search.py")
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)

    with HeTimKiem() as he:
        if args.query:
            duong_dan = Path(args.query)
        else:
            # Chọn một truy vấn mà hệ thống trả đúng ở hạng 1, để minh hoạ
            # trường hợp thành công; và một truy vấn sai, để minh hoạ hạn chế.
            duong_dan = None
            for a in he.db.danh_sach_anh("query_same"):
                p = C.ROOT / a["rel_path"]
                kq = he.truy_van(p, top_k=1)
                if kq.ket_qua[0].person_id == a["person_id"]:
                    duong_dan = p
                    break
            if duong_dan is None:
                duong_dan = C.ROOT / he.db.danh_sach_anh("query_same")[0]["rel_path"]

        r = he.db.con.execute(
            "SELECT person_id FROM images WHERE file_name=?", (duong_dan.name,)).fetchone()
        pid_that = r[0] if r else None

        phien = he.truy_van(duong_dan, top_k=C.TOP_K)
        ten = duong_dan.stem
        da_ve.append(tk.ve_trung_gian(phien, ra / f"h_trunggian_{ten}.jpg"))
        da_ve.append(tk.ve_ket_qua(phien, ra / f"h_ketqua_{ten}.jpg", pid_that))
        da_ve.append(bang_diem(phien, pid_that, ra / f"h_bangdiem_{ten}.png"))

        # Thêm một ví dụ TRẢ SAI, để phần đánh giá có dẫn chứng hai chiều
        for a in he.db.danh_sach_anh("query_same"):
            p = C.ROOT / a["rel_path"]
            k = he.truy_van(p, top_k=C.TOP_K)
            if all(x.person_id != a["person_id"] for x in k.ket_qua):
                da_ve.append(tk.ve_ket_qua(k, ra / f"h_ketqua_sai_{p.stem}.jpg",
                                           a["person_id"]))
                break

    for p in da_ve:
        print(f"  đã vẽ: {p}")


if __name__ == "__main__":
    main()
