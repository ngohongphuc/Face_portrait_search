"""
xem_csdl.py
===========
In nội dung cơ sở dữ liệu database/database.db để trình bày (CHỈ ĐỌC, không sửa gì).

    python xem_csdl.py                      # tổng quan toàn bộ CSDL
    python xem_csdl.py --anh p0001_01.jpg   # xem chi tiết một ảnh và vector của nó
"""
import argparse
import sqlite3

import numpy as np

import config as C


def ket_noi():
    # mode=ro: mở ở chế độ chỉ đọc, bảo đảm không ghi nhầm vào CSDL
    con = sqlite3.connect(f"file:{C.DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def tieu_de(s):
    print("\n" + "=" * 72 + f"\n {s}\n" + "=" * 72)


def tong_quan(con):
    tieu_de(f"1. CÁC BẢNG TRONG {C.DB_PATH.name} ({C.DB_PATH.stat().st_size / 1e6:.1f} MB)")
    bang = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for b in bang:
        n = con.execute(f"SELECT COUNT(*) FROM {b}").fetchone()[0]
        cot = [r[1] for r in con.execute(f"PRAGMA table_info({b})")]
        print(f"  {b:15s} {n:5d} dòng   cột: {', '.join(cot)}")

    tieu_de("2. SỐ ẢNH THEO TẬP")
    for r in con.execute("""SELECT split, COUNT(*) AS n, COUNT(DISTINCT person_id) AS nguoi
                            FROM images GROUP BY split ORDER BY split"""):
        print(f"  {r['split']:13s} {r['n']:5d} ảnh   {r['nguoi']:4d} person_id khác nhau")

    tieu_de("3. PHÂN BỐ SỐ ẢNH MỖI NGƯỜI TRONG KHO (gallery)")
    for r in con.execute("""SELECT n, COUNT(*) FROM
                              (SELECT person_id, COUNT(*) AS n FROM images
                               WHERE split='gallery' GROUP BY person_id)
                            GROUP BY n ORDER BY n DESC"""):
        print(f"  {r[1]:4d} người có {r[0]} ảnh")

    tieu_de("4. VÀI DÒNG MẪU CỦA BẢNG images")
    for r in con.execute("""SELECT * FROM images WHERE image_id IN (1, 2, 1001, 1101)"""):
        print(f"  id={r['image_id']:<5d} {r['file_name']:24s} person={r['person_id']:<4d} "
              f"{r['split']:13s} {r['rel_path']:36s} gốc={r['source_file']} "
              f"{r['width']}x{r['height']}")

    tieu_de("5. BẢNG feature_groups (cấu trúc vector thô 1 286 chiều)")
    for r in con.execute("SELECT * FROM feature_groups ORDER BY start_index"):
        print(f"  {r['group_name']:8s} chiều [{r['start_index']:4d} .. "
              f"{r['start_index'] + r['n_dim'] - 1:4d}]  ({r['n_dim']:3d})  {r['mo_ta']}")

    tieu_de("6. BẢNG pca_model")
    r = con.execute("SELECT * FROM pca_model").fetchone()
    for k in r.keys():
        print(f"  {k:20s} {r[k]}")

    tieu_de("7. VECTOR ĐẶC TRƯNG (BLOB float32)")
    for bang in ("features_raw", "features_pca"):
        r = con.execute(f"SELECT image_id, n_dim, length(vector) AS bytes FROM {bang} LIMIT 1").fetchone()
        print(f"  {bang:13s} n_dim = {r['n_dim']:4d}  ->  BLOB {r['bytes']} byte "
              f"= {r['n_dim']} số x 4 byte")
    print("  Xem một vector cụ thể: python xem_csdl.py --anh p0001_01.jpg")

    tieu_de("8. KIỂM TRA TOÀN VẸN")
    thieu = con.execute("""SELECT COUNT(*) FROM images i
                           LEFT JOIN features_pca f ON f.image_id = i.image_id
                           WHERE f.image_id IS NULL""").fetchone()[0]
    print(f"  Ảnh chưa có vector PCA: {thieu}")
    print(f"  Khoá ngoại bị vi phạm : {len(con.execute('PRAGMA foreign_key_check').fetchall())}")


def chi_tiet_anh(con, ten):
    r = con.execute("SELECT * FROM images WHERE file_name = ?", (ten,)).fetchone()
    if r is None:
        raise SystemExit(f"Không có ảnh {ten} trong CSDL")
    tieu_de(f"ẢNH {ten}")
    for k in r.keys():
        print(f"  {k:12s} {r[k]}")

    raw = np.frombuffer(con.execute("SELECT vector FROM features_raw WHERE image_id=?",
                                    (r["image_id"],)).fetchone()[0], np.float32)
    pca = np.frombuffer(con.execute("SELECT vector FROM features_pca WHERE image_id=?",
                                    (r["image_id"],)).fetchone()[0], np.float32)
    np.set_printoptions(precision=4, suppress=True, linewidth=100)

    tieu_de(f"VECTOR THÔ ({raw.size} chiều, ||v|| = {np.linalg.norm(raw):.4f})")
    for g in con.execute("SELECT * FROM feature_groups ORDER BY start_index"):
        doan = raw[g["start_index"]:g["start_index"] + g["n_dim"]]
        print(f"  {g['group_name']:8s} {g['n_dim']:4d} chiều  ||.|| = {np.linalg.norm(doan):.4f}"
              f"  số chiều = 0: {int((doan == 0).sum()):3d}  8 số đầu: {doan[:8]}")

    tieu_de(f"VECTOR PCA ({pca.size} chiều, ||z|| = {np.linalg.norm(pca):.4f})")
    print(f"  10 số đầu: {pca[:10]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anh", help="tên tệp ảnh, ví dụ p0001_01.jpg")
    args = ap.parse_args()
    con = ket_noi()
    if args.anh:
        chi_tiet_anh(con, args.anh)
    else:
        tong_quan(con)
    con.close()


if __name__ == "__main__":
    main()
