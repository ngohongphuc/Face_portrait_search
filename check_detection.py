"""
check_detection.py
==================
Chẩn đoán khâu phát hiện khuôn mặt trước khi chạy toàn bộ quy trình.

    python check_detection.py --img_dir ~/datasets/CelebAMask-HQ/CelebA-HQ-img

Script lấy ngẫu nhiên một ít ảnh rồi chạy YuNet với nhiều mức thu nhỏ khác nhau,
in ra tỉ lệ phát hiện được và phân bố độ tin cậy. Mục đích là chọn đúng hai tham số
DETECT_MAX_SIDE và MIN_DET_SCORE trong config.py, thay vì đoán.

Lý do cần script này: YuNet được huấn luyện với ảnh đầu vào cỡ vài trăm pixel.
Nếu đưa thẳng ảnh 1024x1024 vào, khuôn mặt chiếm tỉ lệ lớn hơn nhiều so với lúc
huấn luyện nên độ tin cậy tụt mạnh và phần lớn ảnh bị loại oan.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import config as C
from preprocess import FaceProcessor

MUC_THU_NHO = [0, 1024, 800, 640, 480, 320]      # 0 nghĩa là giữ nguyên kích thước


def chay_mot_muc(proc, anh, max_side):
    """Chạy YuNet trên danh sách ảnh với một mức thu nhỏ, trả về các độ tin cậy."""
    cu = C.DETECT_MAX_SIDE
    C.DETECT_MAX_SIDE = max_side if max_side > 0 else 10 ** 9
    diem, ty_le_nghieng = [], []
    try:
        for img in anh:
            faces = proc.detect(img)
            if len(faces) == 0:
                diem.append(0.0)
                continue
            lm = proc.parse(proc.best_face(faces))
            diem.append(lm["score"])
            yaw, _ = proc.pose_ratios(lm)
            ty_le_nghieng.append(abs(yaw))
    finally:
        C.DETECT_MAX_SIDE = cu
    return np.array(diem), np.array(ty_le_nghieng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True, help="thư mục chứa ảnh gốc")
    ap.add_argument("--n", type=int, default=40, help="số ảnh lấy mẫu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(Path(args.img_dir).expanduser().glob("*.jpg"))
    if not files:
        raise SystemExit(f"Không thấy ảnh .jpg nào trong {args.img_dir}")
    random.Random(args.seed).shuffle(files)
    files = files[:args.n]

    anh = [cv2.imread(str(f)) for f in files]
    anh = [a for a in anh if a is not None]
    print(f"Đã đọc {len(anh)} ảnh, kích thước ảnh đầu: {anh[0].shape[1]}x{anh[0].shape[0]}")
    print(f"Ngưỡng hiện tại trong config.py: MIN_DET_SCORE = {C.MIN_DET_SCORE}, "
          f"DETECT_MAX_SIDE = {C.DETECT_MAX_SIDE}\n")

    proc = FaceProcessor()
    print(f"  {'thu nhỏ về':>11s} {'phát hiện được':>15s} {'điểm TB':>9s} "
          f"{'điểm nhỏ nhất':>14s} {'đạt ngưỡng hiện tại':>21s}")
    print("  " + "-" * 76)

    tot_nhat, diem_tot_nhat = None, -1.0
    for m in MUC_THU_NHO:
        diem, _ = chay_mot_muc(proc, anh, m)
        co_mat = diem > 0
        dat = diem >= C.MIN_DET_SCORE
        ten = "giữ nguyên" if m == 0 else f"{m} px"
        print(f"  {ten:>11s} {co_mat.mean():>14.1%} {diem[co_mat].mean() if co_mat.any() else 0:>9.3f} "
              f"{diem[co_mat].min() if co_mat.any() else 0:>14.3f} {dat.mean():>20.1%}")
        if dat.mean() > diem_tot_nhat:
            tot_nhat, diem_tot_nhat = m, dat.mean()

    print()
    if diem_tot_nhat >= 0.9:
        print(f"  Kết luận: đặt DETECT_MAX_SIDE = {tot_nhat if tot_nhat else 0} "
              f"(tỉ lệ đạt {diem_tot_nhat:.1%}). Giữ nguyên MIN_DET_SCORE.")
    else:
        diem, _ = chay_mot_muc(proc, anh, tot_nhat)
        co_mat = diem[diem > 0]
        if len(co_mat):
            de_xuat = float(np.quantile(co_mat, 0.05))
            print(f"  Kết luận: mức thu nhỏ tốt nhất là {tot_nhat or 'giữ nguyên'}, "
                  f"nhưng chỉ {diem_tot_nhat:.1%} ảnh vượt ngưỡng {C.MIN_DET_SCORE}.")
            print(f"  Nên hạ MIN_DET_SCORE xuống khoảng {de_xuat:.2f} "
                  f"(giữ lại 95% ảnh phát hiện được).")
        else:
            print("  Không phát hiện được khuôn mặt ở bất kỳ mức nào — kiểm tra lại "
                  "tệp mô hình YuNet trong models/.")


if __name__ == "__main__":
    main()
