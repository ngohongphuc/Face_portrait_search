"""
1_extract_offline.py
====================
PHẦN 3 của đề bài: trích rút đặc trưng và xây dựng CSDL quản trị đặc trưng.

Đây là pha CHẠY MỘT LẦN (offline). Sau khi chạy xong, mọi truy vấn ở phần 4
chỉ còn phải so khớp vector, không phải xử lý lại ảnh trong kho.

Quy trình:
    1. Nạp danh mục ảnh từ data/dataset.csv và data/queries.csv vào bảng images,
       kèm 23 nhãn ngữ nghĩa vào bảng attributes.
    2. Với từng ảnh: tách nền -> trích 4 nhóm đặc trưng -> chuẩn hoá L2 riêng
       từng nhóm -> nối thành vector thô 1 286 chiều -> chuẩn hoá L2 toàn vector
       -> ghi vào bảng features_raw.
    3. Huấn luyện PCA trên 1 000 vector thô của tập gallery (chỉ gallery, để
       tập truy vấn thực sự là dữ liệu chưa từng nhìn thấy), chiếu toàn bộ
       1 150 vector xuống 256 chiều, chuẩn hoá L2 lần cuối, ghi vào features_pca.
    4. Lưu mô hình PCA ra database/pca_model.pkl và ghi thông tin vào bảng pca_model.

Chạy:
    python 1_extract_offline.py              # chạy tiếp nếu đã có kết quả dở dang
    python 1_extract_offline.py --lam-lai     # xoá sạch CSDL và làm lại từ đầu
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from db import THUOC_TINH, FeatureDB
from feature_extractors import RAW_DIM, extract_from_image
from preprocess import FaceProcessor
from segmentation import create_foreground_mask


# ===================================================================== #
#  BƯỚC 1: NẠP DANH MỤC ẢNH                                             #
# ===================================================================== #
def nap_danh_muc(db: FeatureDB) -> int:
    """Đọc dataset.csv + queries.csv, ghi vào bảng images và attributes."""
    n = 0
    for csv_path, thu_muc in ((C.ROOT / "data" / "dataset.csv", C.DATASET_DIR),
                              (C.ROOT / "data" / "queries.csv", C.QUERY_DIR)):
        if not csv_path.exists():
            print(f"  [bỏ qua] không thấy {csv_path.name}")
            continue
        df = pd.read_csv(csv_path)
        for _, r in df.iterrows():
            ten = str(r["file_name"])
            # Quy ước đặt tên khi tạo dữ liệu ở bước 0:
            #   p0001_01.jpg           -> ảnh trong CSDL
            #   q_same_001_p0184.jpg   -> truy vấn, người ĐÃ có trong CSDL
            #   q_unseen_001.jpg       -> truy vấn, người CHƯA có trong CSDL
            if ten.startswith("q_same"):
                split = "query_same"
            elif ten.startswith("q_unseen"):
                split = "query_unseen"
            else:
                split = "gallery"

            duong_dan = thu_muc / ten
            if not duong_dan.exists():
                continue
            img = cv2.imread(str(duong_dan))
            if img is None:
                continue
            h, w = img.shape[:2]
            iid = db.them_anh(ten, r["person_id"], split,
                              duong_dan.relative_to(C.ROOT),
                              w, h, r.get("source_file"))
            db.them_thuoc_tinh(iid, {t: r.get(t, 0) for t in THUOC_TINH})
            n += 1
        db.commit()
    return n


# ===================================================================== #
#  BƯỚC 2: TRÍCH ĐẶC TRƯNG                                              #
# ===================================================================== #
def trich_dac_trung(db: FeatureDB, lam_lai: bool = False):
    """Trích vector thô 1 286 chiều cho mọi ảnh chưa có trong features_raw."""
    anh = db.danh_sach_anh()
    da_co = set() if lam_lai else db.da_co_vector_tho()
    con_lai = [a for a in anh if a["image_id"] not in da_co]

    if not con_lai:
        print(f"  Tất cả {len(anh)} ảnh đã có vector, không phải trích lại.")
        return
    if da_co:
        print(f"  Đã có sẵn {len(da_co)} ảnh, chạy tiếp {len(con_lai)} ảnh còn lại.")

    proc = FaceProcessor()
    t0 = time.time()
    hong = []
    for i, a in enumerate(con_lai, 1):
        duong_dan = C.ROOT / a["rel_path"]
        img = cv2.imread(str(duong_dan))
        if img is None:
            hong.append(a["file_name"])
            continue
        mask = create_foreground_mask(img)
        _, lm = proc.landmarks_on_aligned(img)
        vec = extract_from_image(img, lm=lm, mask=mask)
        if vec.shape[0] != RAW_DIM:
            raise RuntimeError(
                f"{a['file_name']}: vector {vec.shape[0]} chiều, chờ đợi {RAW_DIM}")
        db.luu_vector_tho(a["image_id"], vec)

        if i % 50 == 0 or i == len(con_lai):
            db.commit()
            dt = time.time() - t0
            con = (len(con_lai) - i) * dt / i
            print(f"  [{i:>5}/{len(con_lai)}] {dt:6.1f}s đã trôi qua, "
                  f"còn khoảng {con / 60:4.1f} phút", flush=True)
    db.commit()
    if hong:
        print(f"  CẢNH BÁO: {len(hong)} ảnh không đọc được: {hong[:5]}")


# ===================================================================== #
#  BƯỚC 3: HUẤN LUYỆN PCA                                               #
# ===================================================================== #
def huan_luyen_pca(db: FeatureDB):
    """Fit bộ chuẩn hoá z-score + PCA trên tập gallery, chiếu toàn bộ ảnh xuống PCA_DIM chiều.

    Vì sao phải có bước z-score (StandardScaler) trước PCA:

    Chuẩn hoá L2 chỉ cân bằng được ĐỘ DÀI của từng khối, chưa cân bằng được
    PHƯƠNG SAI của từng chiều. Nhiều chiều có phương sai rất nhỏ trên toàn bộ
    CSDL - ví dụ các bin histogram hiếm khi có điểm ảnh rơi vào, hay các moment
    Hu bậc cao gần như là hằng số vì mặt nạ bị ràng buộc bởi ellipse hình học.
    PCA chọn hướng theo phương sai tuyệt đối, nên những chiều ít biến thiên bị
    bỏ qua hoàn toàn, dù chúng vẫn phân biệt được người này với người kia.

    Phép z-score đưa mọi chiều về trung bình 0 và độ lệch chuẩn 1, nhờ đó PCA
    xét mọi chiều trên cùng một mặt bằng. Trên bộ dữ liệu của nhóm, chỉ riêng
    thay đổi này đã nâng Hit@1 từ 0,06 lên 0,23 và Hit@5 từ 0,09 lên 0,36.

    Bộ chuẩn hoá được gói chung với PCA thành một sklearn Pipeline, để pha truy
    vấn chắc chắn dùng đúng tham số trung bình và độ lệch chuẩn của pha offline.
    """
    ids_g, X = db.lay_ma_tran_tho("gallery")
    if len(ids_g) == 0:
        raise RuntimeError("Chưa có vector thô nào của tập gallery.")

    n_comp = min(C.PCA_DIM, X.shape[0], X.shape[1])
    if n_comp < C.PCA_DIM:
        print(f"  Chỉ có {X.shape[0]} mẫu nên hạ số chiều PCA xuống {n_comp}.")

    mo_hinh = Pipeline([
        ("chuan_hoa", StandardScaler()),
        ("pca", PCA(n_components=n_comp, random_state=0)),
    ])
    mo_hinh.fit(X)
    pca = mo_hinh.named_steps["pca"]
    giu = float(pca.explained_variance_ratio_.sum())
    print(f"  z-score {X.shape[1]} chiều -> PCA {n_comp} chiều, "
          f"giữ lại {giu:.2%} phương sai (fit trên {X.shape[0]} ảnh gallery).")

    # Chiếu TOÀN BỘ ảnh, kể cả tập truy vấn, qua đúng mô hình vừa huấn luyện.
    ids_all, X_all = db.lay_ma_tran_tho()
    Z = mo_hinh.transform(X_all).astype(np.float32)
    # Chuẩn hoá L2 lần cuối: PCA không bảo toàn độ dài đơn vị, nên nếu không
    # chuẩn hoá lại thì cosine ở bước truy vấn sẽ lệch khỏi đoạn [-1; 1].
    chuan = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = Z / np.where(chuan > 0, chuan, 1.0)
    for iid, v in zip(ids_all, Z):
        db.luu_vector_pca(iid, v)
    db.commit()

    C.PCA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(C.PCA_PATH, "wb") as f:
        pickle.dump(mo_hinh, f)        # lưu cả StandardScaler lẫn PCA
    db.luu_thong_tin_pca(n_comp, X.shape[0], giu, C.PCA_PATH)
    db.commit()

    # Lưu thêm bản .npy để các script khác nạp nhanh mà không phải mở SQLite.
    np.save(C.FEATURES_NPY, Z)
    np.save(C.DB_DIR / "image_ids.npy", np.array(ids_all, dtype=np.int64))
    # Đường cong phương sai tích luỹ, dùng để vẽ biểu đồ trong báo cáo.
    np.save(C.DB_DIR / "pca_variance.npy", pca.explained_variance_ratio_)
    return mo_hinh


# ===================================================================== #
def main():
    ap = argparse.ArgumentParser(description="Trích đặc trưng và xây CSDL (Phần 3)")
    ap.add_argument("--lam-lai", action="store_true",
                    help="xoá sạch CSDL cũ và trích lại toàn bộ từ đầu")
    args = ap.parse_args()

    C.DB_DIR.mkdir(parents=True, exist_ok=True)
    t_bat_dau = time.time()

    with FeatureDB() as db:
        print("=" * 70)
        print("BƯỚC 1/3  Dựng lược đồ CSDL và nạp danh mục ảnh")
        print("=" * 70)
        db.tao_bang(xoa_cu=args.lam_lai)
        n = nap_danh_muc(db)
        tk = db.thong_ke()
        print(f"  Đã nạp {n} bản ghi ảnh.")
        print(f"  gallery {tk['gallery']} ảnh / {tk['so_nguoi_gallery']} người | "
              f"query_same {tk['query_same']} | query_unseen {tk['query_unseen']}")

        print()
        print("=" * 70)
        print(f"BƯỚC 2/3  Trích đặc trưng {RAW_DIM} chiều cho từng ảnh")
        print("=" * 70)
        trich_dac_trung(db, lam_lai=args.lam_lai)

        print()
        print("=" * 70)
        print(f"BƯỚC 3/3  Huấn luyện PCA và nén xuống {C.PCA_DIM} chiều")
        print("=" * 70)
        huan_luyen_pca(db)

        tk = db.thong_ke()
        print()
        print("=" * 70)
        print("HOÀN TẤT")
        print("=" * 70)
        print(f"  Tệp CSDL        : {C.DB_PATH}  ({tk['dung_luong_MB']:.1f} MB)")
        print(f"  Vector thô      : {tk['co_vector_tho']} ảnh x {RAW_DIM} chiều")
        print(f"  Vector sau PCA  : {tk['co_vector_pca']} ảnh x {C.PCA_DIM} chiều")
        print(f"  Mô hình PCA     : {C.PCA_PATH}")
        print(f"  Thời gian chạy  : {(time.time() - t_bat_dau) / 60:.1f} phút")
        print()
        print("  Bước tiếp theo: python 2_search.py --query <đường dẫn ảnh>")


if __name__ == "__main__":
    main()
