"""
debug_mask_preview.py
=====================
Xem trực quan quá trình tách nền: ảnh gốc | mặt nạ nhị phân | ảnh đã tách nền.

    python debug_mask_preview.py              # lấy 12 ảnh ngẫu nhiên trong dataset/
    python debug_mask_preview.py --n 24
Kết quả ghi vào data/result_grabcut/.
"""
import argparse
import random

import cv2

import config as C
from segmentation import create_foreground_mask, preview


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    C.MASK_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(C.DATASET_DIR.glob("*.jpg"))
    if not files:
        raise SystemExit(f"Chưa có ảnh nào trong {C.DATASET_DIR}")
    random.Random(args.seed).shuffle(files)

    for p in files[:args.n]:
        img = cv2.imread(str(p))
        mask = create_foreground_mask(img)
        cv2.imwrite(str(C.MASK_DEBUG_DIR / p.name), preview(img, mask))
        print(f"  {p.name}  -> tỉ lệ foreground {float((mask > 0).mean()):.2f}")
    print(f"\nĐã ghi {min(args.n, len(files))} ảnh vào {C.MASK_DEBUG_DIR}")


if __name__ == "__main__":
    main()
