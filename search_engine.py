"""
search_engine.py
================
Lõi của hệ thống tìm kiếm (Phần 4). Tách riêng khỏi giao diện dòng lệnh để
cả 2_search.py, 3_evaluate.py và ứng dụng demo 4_demo.py đều dùng chung.

Một lần truy vấn đi qua 5 khối:

    [1] Tiền xử lý     ảnh bất kỳ          -> ảnh 256x256 đã căn chỉnh
    [2] Tách nền       ảnh căn chỉnh       -> mặt nạ nhị phân
    [3] Trích đặc trưng ảnh + mặt nạ       -> vector thô 1 286 chiều
    [4] Giảm chiều     vector thô          -> vector 256 chiều (PCA đã huấn luyện)
    [5] So khớp        vector 256 chiều    -> top-5 ảnh giống nhất

Khối [5] tính độ tương đồng cosine với toàn bộ 1 000 vector trong CSDL. Vì mọi
vector đã được chuẩn hoá L2 nên cosine rút gọn thành một phép nhân ma trận:

        sim = M @ q        với ||q|| = 1 và mỗi hàng của M cũng có độ dài 1

Ngoài điểm tổng hợp, hệ thống còn tính độ tương đồng RIÊNG cho từng nhóm đặc
trưng trên vector thô. Nhờ đó trả lời được câu hỏi "hai ảnh này giống nhau chủ
yếu ở màu sắc hay ở hình dáng", điều mà một con số cosine duy nhất không nói được.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config as C
from db import FeatureDB
from feature_extractors import (BLOCK_SLICES, TEN_NHOM_VN, extract_blocks,
                                extract_from_image)
from preprocess import FaceProcessor
from segmentation import create_foreground_mask


@dataclass
class KetQua:
    """Một dòng trong danh sách top-K."""
    hang: int                      # thứ hạng, bắt đầu từ 1
    image_id: int
    file_name: str
    person_id: int
    duong_dan: Path
    do_tuong_dong: float           # cosine trên vector 256 chiều sau PCA
    theo_nhom: dict = field(default_factory=dict)   # cosine riêng từng nhóm


@dataclass
class PhienTruyVan:
    """Toàn bộ kết quả của một lần truy vấn, kể cả các giá trị trung gian.

    Các trường trung gian (anh_can_chinh, mat_na, vector_tho, vector_pca,
    thong_ke_nhom) phục vụ yêu cầu 4b của đề bài: minh hoạ kết quả trung gian
    của quá trình truy vấn.
    """
    duong_dan_truy_van: Path
    anh_goc: np.ndarray
    anh_can_chinh: np.ndarray
    mat_na: np.ndarray
    khoi_dac_trung: dict           # 4 nhóm, mỗi nhóm đã chuẩn hoá L2
    vector_tho: np.ndarray         # 1 286 chiều
    vector_pca: np.ndarray         # 256 chiều
    ket_qua: list                  # danh sách KetQua
    thoi_gian: dict                # thời gian từng khối, đơn vị giây
    ghi_chu: str = ""

    def thong_ke_nhom(self) -> list:
        """Bảng thống kê từng nhóm đặc trưng của ảnh truy vấn (dùng để in ra)."""
        bang = []
        for ten, v in self.khoi_dac_trung.items():
            bang.append({
                "nhom": TEN_NHOM_VN[ten],
                "so_chieu": len(v),
                "min": float(v.min()),
                "max": float(v.max()),
                "trung_binh": float(v.mean()),
                "do_lech_chuan": float(v.std()),
                "so_chieu_khac_0": int((np.abs(v) > 1e-9).sum()),
            })
        return bang


class HeTimKiem:
    """Nạp CSDL một lần rồi phục vụ nhiều truy vấn."""

    def __init__(self, db_path: Optional[Path] = None, pca_path: Optional[Path] = None):
        self.db = FeatureDB(db_path)
        tt = self.db.thong_tin_pca()
        if tt is None:
            raise RuntimeError(
                "CSDL chưa có mô hình PCA. Hãy chạy: python 1_extract_offline.py")

        # Tệp này chứa một sklearn Pipeline gồm StandardScaler + PCA.
        # Bắt buộc phải dùng lại đúng mô hình của pha offline, vì trung bình và
        # độ lệch chuẩn của phép z-score là tham số học được từ tập gallery.
        duong_dan_pca = Path(pca_path) if pca_path else C.PCA_PATH
        with open(duong_dan_pca, "rb") as f:
            self.pca = pickle.load(f)

        # Ma trận gallery: N x 256 (sau PCA) và N x 1286 (thô, để giải thích theo nhóm)
        self.ids, self.M_pca = self.db.lay_ma_tran_pca("gallery")
        _, self.M_tho = self.db.lay_ma_tran_tho("gallery")
        self.meta = self.db.thong_tin_anh(self.ids)
        self.proc = FaceProcessor()

        # Vector trung bình của toàn bộ CSDL, dùng để trừ nền chung khi tính
        # độ tương đồng theo từng nhóm.
        #
        # Lý do: histogram là đại lượng KHÔNG ÂM, nên cosine thô giữa hai
        # histogram bất kỳ gần như luôn trên 0,98 — kể cả hai người hoàn toàn
        # khác nhau. Con số đó không phân biệt được gì. Sau khi trừ đi vector
        # trung bình, phép cosine trở thành hệ số tương quan quanh giá trị
        # trung bình của CSDL: giống hơn mức trung bình thì dương, khác hơn
        # mức trung bình thì âm. Đây chính là việc mà PCA tự làm ở bước giảm
        # chiều (PCA luôn trừ trung bình trước khi chiếu).
        self.mu_tho = self.M_tho.mean(axis=0) if len(self.ids) else None
        self.M_tho_tt = self.M_tho - self.mu_tho if self.mu_tho is not None else self.M_tho

        if len(self.ids) == 0:
            raise RuntimeError("CSDL trống. Hãy chạy: python 1_extract_offline.py")

    # ---------------------------------------------------------------- #
    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @property
    def so_anh(self) -> int:
        return len(self.ids)

    # ---------------------------------------------------------------- #
    def _dong_ho(self):
        import time
        return time.perf_counter

    def truy_van(self, duong_dan_anh, top_k: int = None,
                 da_can_chinh: Optional[bool] = None) -> PhienTruyVan:
        """Chạy đủ 5 khối cho một ảnh đầu vào bất kỳ.

        da_can_chinh = None  -> tự đoán: ảnh đúng 256x256 thì coi như đã căn chỉnh.
        da_can_chinh = False -> luôn chạy phát hiện mặt + căn chỉnh (ảnh người dùng tải lên).
        """
        import time
        dh = time.perf_counter
        top_k = top_k or C.TOP_K
        duong_dan_anh = Path(duong_dan_anh)
        tg = {}

        img = cv2.imread(str(duong_dan_anh))
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {duong_dan_anh}")
        ghi_chu = ""

        # --- Khối 1: tiền xử lý ------------------------------------- #
        t = dh()
        if da_can_chinh is None:
            da_can_chinh = img.shape[:2] == (C.IMG_SIZE, C.IMG_SIZE)
        if da_can_chinh:
            can_chinh = img
        else:
            kq = self.proc.process(img, check_frontal=False)
            if not kq["ok"]:
                raise ValueError(f"Không xử lý được ảnh: {kq['reason']}")
            can_chinh = kq["aligned"]
            ghi_chu = (f"góc nghiêng đầu {kq['roll_deg']:+.1f}°, "
                       f"yaw {kq['yaw_ratio']:+.2f}, độ tin cậy {kq['det_score']:.2f}")
        tg["1_tien_xu_ly"] = dh() - t

        # --- Khối 2: tách nền --------------------------------------- #
        t = dh()
        mat_na = create_foreground_mask(can_chinh)
        tg["2_tach_nen"] = dh() - t

        # --- Khối 3: trích đặc trưng -------------------------------- #
        t = dh()
        _, lm = self.proc.landmarks_on_aligned(can_chinh)
        khoi = extract_blocks(can_chinh, lm=lm, mask=mat_na)
        v_tho = extract_from_image(can_chinh, lm=lm, mask=mat_na)
        tg["3_trich_dac_trung"] = dh() - t

        # --- Khối 4: giảm chiều ------------------------------------- #
        t = dh()
        z = self.pca.transform(v_tho.reshape(1, -1)).astype(np.float32)[0]
        n = np.linalg.norm(z)
        if n > 0:
            z = z / n
        tg["4_giam_chieu"] = dh() - t

        # --- Khối 5: so khớp ---------------------------------------- #
        t = dh()
        diem = self.M_pca @ z                      # cosine, vì mọi vector đã chuẩn L2
        thu_tu = np.argsort(-diem)[:top_k]
        tg["5_so_khop"] = dh() - t

        v_tt = v_tho - self.mu_tho          # trừ vector trung bình của CSDL
        ket_qua = []
        for hang, j in enumerate(thu_tu, 1):
            iid = self.ids[j]
            m = self.meta[iid]
            theo_nhom = {
                TEN_NHOM_VN[ten]: float(
                    np.dot(v_tt[sl], self.M_tho_tt[j][sl]) /
                    (np.linalg.norm(v_tt[sl]) * np.linalg.norm(self.M_tho_tt[j][sl]) + 1e-12))
                for ten, sl in BLOCK_SLICES.items()
            }
            ket_qua.append(KetQua(
                hang=hang, image_id=iid, file_name=m["file_name"],
                person_id=m["person_id"], duong_dan=C.ROOT / m["rel_path"],
                do_tuong_dong=float(diem[j]), theo_nhom=theo_nhom))

        return PhienTruyVan(
            duong_dan_truy_van=duong_dan_anh, anh_goc=img, anh_can_chinh=can_chinh,
            mat_na=mat_na, khoi_dac_trung=khoi, vector_tho=v_tho, vector_pca=z,
            ket_qua=ket_qua, thoi_gian=tg, ghi_chu=ghi_chu)

    # ---------------------------------------------------------------- #
    def diem_day_du(self, duong_dan_anh, da_can_chinh=None):
        """Trả về (vector điểm với TOÀN BỘ gallery, mảng person_id tương ứng).

        Dùng cho 3_evaluate.py: cần cả bảng điểm chứ không chỉ top-5.
        """
        phien = self.truy_van(duong_dan_anh, top_k=1, da_can_chinh=da_can_chinh)
        diem = self.M_pca @ phien.vector_pca
        pid = np.array([self.meta[i]["person_id"] for i in self.ids])
        return diem, pid

    def truy_van_theo_vector(self, z: np.ndarray, top_k: int = None):
        """So khớp nhanh khi đã có sẵn vector 256 chiều (ảnh nằm trong CSDL)."""
        top_k = top_k or C.TOP_K
        diem = self.M_pca @ z
        thu_tu = np.argsort(-diem)[:top_k]
        return [(self.ids[j], self.meta[self.ids[j]]["person_id"], float(diem[j]))
                for j in thu_tu]
