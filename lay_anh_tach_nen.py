"""
lay_anh_tach_nen.py
===================
Lấy ảnh đã tách nền của MỘT ảnh chân dung bất kỳ, dùng đúng quy trình của hệ thống:

    ảnh vào -> (nếu chưa phải 256x256) phát hiện mặt + căn chỉnh -> tách nền -> ghi tệp

Chạy:
    python lay_anh_tach_nen.py dataset/p0001_01.jpg
    python lay_anh_tach_nen.py ~/Desktop/anh_cua_toi.jpg --nen trang
    python lay_anh_tach_nen.py dataset/p0001_01.jpg --out results/tach_nen_demo

Kết quả (mặc định ghi vào results/tach_nen_demo/):
    <ten>_can_chinh.jpg   ảnh 256x256 đã căn chỉnh (chưa tách nền)
    <ten>_mask.png        mặt nạ: trắng = người, đen = nền
    <ten>_tach_nen.png    ảnh đã tách nền (nền trong suốt, hoặc trắng/đen nếu chọn --nen)
    <ten>_ghep.jpg        ghép 3 hình cạnh nhau để xem nhanh

Dùng trong code Python khác:
    from lay_anh_tach_nen import tach_nen
    anh_can_chinh, mask, anh_tach_nen = tach_nen("dataset/p0001_01.jpg")
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import config as C
from preprocess import FaceProcessor
from segmentation import create_foreground_mask

_PROC = None


def _processor():
    global _PROC
    if _PROC is None:
        _PROC = FaceProcessor()
    return _PROC


def tach_nen(duong_dan, nen="trong"):
    """Trả về (ảnh căn chỉnh BGR, mặt nạ 0/255, ảnh tách nền).

    nen = "trong" -> ảnh tách nền dạng BGRA, kênh alpha = mặt nạ (nền trong suốt)
    nen = "trang" / "den" -> ảnh BGR, pixel nền tô trắng / đen
    """
    img = cv2.imread(str(duong_dan))
    if img is None:
        raise ValueError(f"Không đọc được ảnh: {duong_dan}")

    # Bước 1 - tiền xử lý: ảnh trong dataset/ đã là 256x256 căn chỉnh sẵn, ảnh khác thì căn chỉnh
    if img.shape[:2] == (C.IMG_SIZE, C.IMG_SIZE):
        can_chinh = img
    else:
        kq = _processor().process(img, check_frontal=False)
        if not kq["ok"]:
            raise ValueError(f"Không xử lý được ảnh: {kq['reason']}")
        can_chinh = kq["aligned"]

    # Bước 2 - tách nền: GrabCut có tiên nghiệm hình học (segmentation.py)
    mask = create_foreground_mask(can_chinh)
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)

    # Bước 3 - áp mặt nạ lên ảnh
    if nen == "trong":
        ket_qua = cv2.cvtColor(can_chinh, cv2.COLOR_BGR2BGRA)
        ket_qua[:, :, 3] = mask
    else:
        ket_qua = can_chinh.copy()
        ket_qua[mask == 0] = 255 if nen == "trang" else 0

    return can_chinh, mask, ket_qua


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("anh", help="đường dẫn ảnh đầu vào")
    ap.add_argument("--nen", choices=["trong", "trang", "den"], default="trong")
    ap.add_argument("--out", default=str(C.RESULT_DIR / "tach_nen_demo"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ten = Path(args.anh).stem

    can_chinh, mask, ket_qua = tach_nen(args.anh, args.nen)

    cv2.imwrite(str(out / f"{ten}_can_chinh.jpg"), can_chinh, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / f"{ten}_mask.png"), mask)
    cv2.imwrite(str(out / f"{ten}_tach_nen.png"), ket_qua)

    # Ảnh ghép để xem nhanh: căn chỉnh | mặt nạ | tách nền (nền trắng cho dễ nhìn)
    xem = can_chinh.copy()
    xem[mask == 0] = 255
    ghep = np.hstack([can_chinh, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), xem])
    cv2.imwrite(str(out / f"{ten}_ghep.jpg"), ghep, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"Vùng người chiếm {(mask > 0).mean():.1%} ảnh")
    print(f"Đã ghi 4 tệp vào {out}/ :")
    for duoi in ("_can_chinh.jpg", "_mask.png", "_tach_nen.png", "_ghep.jpg"):
        print(f"   {ten}{duoi}")


if __name__ == "__main__":
    main()
