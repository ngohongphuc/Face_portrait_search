"""
xuat_tach_nen.py
================
Xuất kết quả tách nền ra tệp, dùng ĐÚNG hàm create_foreground_mask mà hệ thống dùng
khi trích đặc trưng. Không đụng tới database.db hay ảnh gốc.

    python xuat_tach_nen.py                    # toàn bộ 1 000 ảnh trong dataset/
    python xuat_tach_nen.py --tap all          # dataset/ + data/queries/ (1 150 ảnh)
    python xuat_tach_nen.py --n 20             # chỉ 20 ảnh đầu, để thử
    python xuat_tach_nen.py --nen trang        # nền trắng (JPG) thay vì nền trong suốt (PNG)

Kết quả (mặc định data/tach_nen/):
    mask/<ten>.png      mặt nạ nhị phân: 255 = người, 0 = nền
    anh/<ten>.png       ảnh đã tách nền, nền trong suốt (kênh alpha = mặt nạ)
    thong_ke.csv        tỉ lệ diện tích vùng người của từng ảnh
"""
import argparse
import csv
import time

import cv2
import numpy as np

import config as C
from segmentation import create_foreground_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap", choices=["gallery", "queries", "all"], default="gallery")
    ap.add_argument("--nen", choices=["trong", "trang", "den"], default="trong",
                    help="trong = PNG nền trong suốt; trang/den = JPG nền trắng/đen")
    ap.add_argument("--n", type=int, default=0, help="chỉ xuất n ảnh đầu (0 = tất cả)")
    ap.add_argument("--out", default=str(C.ROOT / "data" / "tach_nen"))
    args = ap.parse_args()

    files = []
    if args.tap in ("gallery", "all"):
        files += sorted(C.DATASET_DIR.glob("*.jpg"))
    if args.tap in ("queries", "all"):
        files += sorted(C.QUERY_DIR.glob("*.jpg"))
    if args.n:
        files = files[:args.n]
    if not files:
        raise SystemExit("Không tìm thấy ảnh nào.")

    from pathlib import Path
    out = Path(args.out)
    (out / "mask").mkdir(parents=True, exist_ok=True)
    (out / "anh").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rows = []
    for i, p in enumerate(files, 1):
        img = cv2.imread(str(p))
        mask = create_foreground_mask(img)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)   # bảo đảm nhị phân

        cv2.imwrite(str(out / "mask" / f"{p.stem}.png"), mask)
        if args.nen == "trong":
            bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            bgra[:, :, 3] = mask
            cv2.imwrite(str(out / "anh" / f"{p.stem}.png"), bgra)
        else:
            mau = 255 if args.nen == "trang" else 0
            cut = img.copy()
            cut[mask == 0] = mau
            cv2.imwrite(str(out / "anh" / f"{p.stem}.jpg"), cut, [cv2.IMWRITE_JPEG_QUALITY, 95])

        rows.append([p.name, f"{(mask > 0).mean():.4f}"])
        if i % 100 == 0 or i == len(files):
            print(f"  {i}/{len(files)} ảnh  ({time.perf_counter() - t0:.0f} s)")

    with open(out / "thong_ke.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "ti_le_vung_nguoi"])
        w.writerows(rows)

    tl = np.array([float(r[1]) for r in rows])
    print(f"\nĐã xuất {len(files)} ảnh vào {out}")
    print(f"Tỉ lệ vùng người: trung bình {tl.mean():.1%}, nhỏ nhất {tl.min():.1%}, lớn nhất {tl.max():.1%}")


if __name__ == "__main__":
    main()
