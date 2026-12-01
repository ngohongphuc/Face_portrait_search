"""
db.py
=====
Lớp quản trị CƠ SỞ DỮ LIỆU ĐẶC TRƯNG (Phần 3 của đề bài).

Toàn bộ thông tin của hệ thống được lưu trong MỘT tệp SQLite duy nhất
(database/features.db), gồm 6 bảng:

    images          mỗi dòng là một bức ảnh trong CSDL hoặc trong tập truy vấn
    attributes      24 thuộc tính ngữ nghĩa lấy từ nhãn gốc của CelebA-HQ
    feature_groups  mô tả 4 nhóm đặc trưng: tên, vị trí trong vector, số chiều
    features_raw    vector thô 1 286 chiều của từng ảnh, lưu dạng BLOB float32
    features_pca    vector 256 chiều sau PCA, lưu dạng BLOB float32
    pca_model       thông tin mô hình PCA: số chiều, phương sai giữ lại, thời điểm

Vì sao chọn SQLite thay vì chỉ ghi ra tệp .npy:
  - Mỗi vector gắn chặt với ảnh và với người qua khoá ngoại, không thể lệch
    thứ tự như khi quản lý hai tệp .npy và .csv song song.
  - Truy vấn được bằng SQL: "lấy mọi ảnh của người số 42", "đếm số người có
    đúng 5 ảnh", "lấy vector của những ảnh có nhãn Eyeglasses = 1".
  - Một tệp duy nhất, dễ sao chép và nộp bài.
  - Có sẵn trong thư viện chuẩn Python, không phải cài thêm máy chủ CSDL.

Vector được lưu dưới dạng BLOB float32 thay vì 1 286 cột số thực, vì:
  - SQLite giới hạn 2 000 cột mỗi bảng, 1 286 cột là quá gần ngưỡng đó;
  - đọc/ghi một BLOB nhanh hơn nhiều so với 1 286 cột rời rạc;
  - numpy chuyển qua lại giữa mảng và BLOB chỉ bằng .tobytes() / np.frombuffer().

Cách dùng:
    from db import FeatureDB
    with FeatureDB() as db:
        db.tao_bang()
        db.them_anh("p0001_01.jpg", person_id=1, split="gallery")
        db.luu_vector_tho(image_id, vec)
        ids, M = db.lay_ma_tran_pca("gallery")
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

import config as C

# Thứ tự 4 nhóm trong vector thô. Phải khớp với DIMS trong feature_extractors.py
NHOM_DAC_TRUNG = [
    ("color",   0,    282,  "Màu sắc: HSV 96 + Lab 96 + Color Moments 18 + 3 vùng 72"),
    ("texture", 282,  115,  "Kết cấu: LBP 10 + EOH 9 + GLCM 16 + Gabor 80"),
    ("shape",   397,  345,  "Hình dáng: Hu+scalar 11 + 10 tỉ lệ nhân trắc + HOG 324"),
    ("spatial", 742,  544,  "Không gian: lưới 4x4, mỗi ô HSV 24 + LBP 10"),
]

THUOC_TINH = [
    "Young", "Smiling", "Heavy_Makeup", "Wearing_Lipstick", "Eyeglasses", "Bangs",
    "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Wavy_Hair", "Straight_Hair",
    "Wearing_Earrings", "Wearing_Hat", "Pale_Skin", "Oval_Face", "High_Cheekbones",
    "Big_Lips", "Big_Nose", "Pointy_Nose", "Narrow_Eyes", "Arched_Eyebrows", "Rosy_Cheeks",
]


def _blob(v: np.ndarray) -> bytes:
    """Mảng numpy -> chuỗi byte để lưu vào cột BLOB."""
    return np.asarray(v, dtype=np.float32).tobytes()


def _mang(b: bytes) -> np.ndarray:
    """Chuỗi byte đọc từ BLOB -> mảng numpy float32."""
    return np.frombuffer(b, dtype=np.float32)


class FeatureDB:
    """Bọc toàn bộ thao tác với tệp SQLite. Dùng được với câu lệnh with."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else C.DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path))
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")

    # ---------------------------------------------------------------- #
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def close(self):
        self.con.commit()
        self.con.close()

    # ================================================================ #
    #  TẠO LƯỢC ĐỒ                                                      #
    # ================================================================ #
    def tao_bang(self, xoa_cu: bool = False):
        """Dựng 6 bảng. Đặt xoa_cu=True để xoá sạch dữ liệu cũ và làm lại từ đầu."""
        c = self.con
        if xoa_cu:
            for t in ("features_pca", "features_raw", "attributes",
                      "images", "feature_groups", "pca_model"):
                c.execute(f"DROP TABLE IF EXISTS {t}")

        c.execute("""
        CREATE TABLE IF NOT EXISTS images (
            image_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name   TEXT    NOT NULL UNIQUE,   -- p0001_01.jpg
            person_id   INTEGER NOT NULL,          -- danh tính, lấy từ CelebA-HQ
            split       TEXT    NOT NULL,          -- 'gallery' | 'query_same' | 'query_unseen'
            rel_path    TEXT    NOT NULL,          -- đường dẫn tương đối tới tệp ảnh
            source_file TEXT,                      -- tên tệp gốc trong CelebA-HQ
            width       INTEGER NOT NULL,
            height      INTEGER NOT NULL,
            added_at    TEXT    NOT NULL
        )""")
        c.execute("CREATE INDEX IF NOT EXISTS ix_images_person ON images(person_id)")
        c.execute("CREATE INDEX IF NOT EXISTS ix_images_split  ON images(split)")

        cols = ",\n            ".join(f"{t} INTEGER" for t in THUOC_TINH)
        c.execute(f"""
        CREATE TABLE IF NOT EXISTS attributes (
            image_id INTEGER PRIMARY KEY REFERENCES images(image_id) ON DELETE CASCADE,
            {cols}
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS feature_groups (
            group_name  TEXT    PRIMARY KEY,
            start_index INTEGER NOT NULL,   -- vị trí bắt đầu trong vector thô
            n_dim       INTEGER NOT NULL,   -- số chiều của nhóm
            mo_ta       TEXT    NOT NULL
        )""")
        c.executemany(
            "INSERT OR REPLACE INTO feature_groups VALUES (?,?,?,?)", NHOM_DAC_TRUNG)

        c.execute("""
        CREATE TABLE IF NOT EXISTS features_raw (
            image_id INTEGER PRIMARY KEY REFERENCES images(image_id) ON DELETE CASCADE,
            n_dim    INTEGER NOT NULL,
            vector   BLOB    NOT NULL       -- float32, đã chuẩn hoá L2 từng nhóm rồi toàn cục
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS features_pca (
            image_id INTEGER PRIMARY KEY REFERENCES images(image_id) ON DELETE CASCADE,
            n_dim    INTEGER NOT NULL,
            vector   BLOB    NOT NULL       -- float32, đã chuẩn hoá L2 sau khi chiếu PCA
        )""")

        c.execute("""
        CREATE TABLE IF NOT EXISTS pca_model (
            id                 INTEGER PRIMARY KEY CHECK (id = 1),
            n_components       INTEGER NOT NULL,
            n_samples          INTEGER NOT NULL,
            explained_variance REAL    NOT NULL,
            model_path         TEXT    NOT NULL,
            trained_at         TEXT    NOT NULL
        )""")
        c.commit()

    # ================================================================ #
    #  GHI                                                             #
    # ================================================================ #
    def them_anh(self, file_name, person_id, split, rel_path,
                 width=C.IMG_SIZE, height=C.IMG_SIZE, source_file=None) -> int:
        """Thêm (hoặc cập nhật) một bản ghi ảnh. Trả về image_id."""
        cur = self.con.execute(
            """INSERT INTO images
                 (file_name, person_id, split, rel_path, source_file, width, height, added_at)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(file_name) DO UPDATE SET
                 person_id=excluded.person_id, split=excluded.split,
                 rel_path=excluded.rel_path, source_file=excluded.source_file""",
            (file_name, int(person_id), split, str(rel_path), source_file,
             int(width), int(height), datetime.now().isoformat(timespec="seconds")))
        if cur.lastrowid:
            return cur.lastrowid
        return self.con.execute(
            "SELECT image_id FROM images WHERE file_name=?", (file_name,)).fetchone()[0]

    def them_thuoc_tinh(self, image_id: int, gia_tri: dict):
        """Lưu 23 nhãn ngữ nghĩa của một ảnh (giá trị 0/1)."""
        cols = ",".join(THUOC_TINH)
        q = ",".join("?" * len(THUOC_TINH))
        self.con.execute(
            f"INSERT OR REPLACE INTO attributes (image_id,{cols}) VALUES (?,{q})",
            (image_id, *[int(gia_tri.get(t, 0)) for t in THUOC_TINH]))

    def luu_vector_tho(self, image_id: int, v: np.ndarray):
        self.con.execute(
            "INSERT OR REPLACE INTO features_raw VALUES (?,?,?)",
            (image_id, len(v), _blob(v)))

    def luu_vector_pca(self, image_id: int, v: np.ndarray):
        self.con.execute(
            "INSERT OR REPLACE INTO features_pca VALUES (?,?,?)",
            (image_id, len(v), _blob(v)))

    def luu_thong_tin_pca(self, n_components, n_samples, explained, model_path):
        self.con.execute(
            "INSERT OR REPLACE INTO pca_model VALUES (1,?,?,?,?,?)",
            (int(n_components), int(n_samples), float(explained), str(model_path),
             datetime.now().isoformat(timespec="seconds")))

    def commit(self):
        self.con.commit()

    # ================================================================ #
    #  ĐỌC                                                             #
    # ================================================================ #
    def danh_sach_anh(self, split: Optional[str] = None):
        if split:
            return self.con.execute(
                "SELECT * FROM images WHERE split=? ORDER BY image_id", (split,)).fetchall()
        return self.con.execute("SELECT * FROM images ORDER BY image_id").fetchall()

    def da_co_vector_tho(self) -> set:
        """Tập image_id đã trích đặc trưng, dùng để chạy tiếp khi bị ngắt giữa chừng."""
        return {r[0] for r in self.con.execute("SELECT image_id FROM features_raw")}

    def lay_vector_tho(self, image_id: int) -> Optional[np.ndarray]:
        r = self.con.execute(
            "SELECT vector FROM features_raw WHERE image_id=?", (image_id,)).fetchone()
        return _mang(r[0]) if r else None

    def lay_ma_tran_tho(self, split: Optional[str] = None):
        """Trả về (danh sách image_id, ma trận N x 1286)."""
        return self._ma_tran("features_raw", split)

    def lay_ma_tran_pca(self, split: Optional[str] = None):
        """Trả về (danh sách image_id, ma trận N x 256)."""
        return self._ma_tran("features_pca", split)

    def _ma_tran(self, bang: str, split: Optional[str]):
        sql = f"""SELECT f.image_id, f.vector FROM {bang} f
                  JOIN images i ON i.image_id = f.image_id"""
        args = ()
        if split:
            sql += " WHERE i.split = ?"
            args = (split,)
        sql += " ORDER BY f.image_id"
        rows = self.con.execute(sql, args).fetchall()
        if not rows:
            return [], np.zeros((0, 0), np.float32)
        ids = [r[0] for r in rows]
        M = np.stack([_mang(r[1]) for r in rows]).astype(np.float32)
        return ids, M

    def thong_tin_anh(self, image_ids: Iterable[int]) -> dict:
        """dict image_id -> sqlite3.Row, dùng để tra nhanh khi hiển thị kết quả."""
        ids = list(image_ids)
        if not ids:
            return {}
        q = ",".join("?" * len(ids))
        rows = self.con.execute(
            f"SELECT * FROM images WHERE image_id IN ({q})", ids).fetchall()
        return {r["image_id"]: r for r in rows}

    def thong_tin_pca(self):
        return self.con.execute("SELECT * FROM pca_model WHERE id=1").fetchone()

    def nhom_dac_trung(self):
        return self.con.execute(
            "SELECT * FROM feature_groups ORDER BY start_index").fetchall()

    # ================================================================ #
    #  THỐNG KÊ                                                        #
    # ================================================================ #
    def thong_ke(self) -> dict:
        c = self.con
        kq = {"tong_anh": c.execute("SELECT COUNT(*) FROM images").fetchone()[0]}
        for s in ("gallery", "query_same", "query_unseen"):
            kq[s] = c.execute(
                "SELECT COUNT(*) FROM images WHERE split=?", (s,)).fetchone()[0]
        kq["so_nguoi_gallery"] = c.execute(
            "SELECT COUNT(DISTINCT person_id) FROM images WHERE split='gallery'").fetchone()[0]
        kq["co_vector_tho"] = c.execute("SELECT COUNT(*) FROM features_raw").fetchone()[0]
        kq["co_vector_pca"] = c.execute("SELECT COUNT(*) FROM features_pca").fetchone()[0]
        kq["dung_luong_MB"] = self.path.stat().st_size / 1e6 if self.path.exists() else 0.0
        return kq

    def phan_bo_anh_moi_nguoi(self) -> dict:
        """dict {số ảnh: số người có đúng ngần ấy ảnh trong CSDL}."""
        rows = self.con.execute(
            """SELECT n, COUNT(*) FROM
                 (SELECT person_id, COUNT(*) AS n FROM images
                  WHERE split='gallery' GROUP BY person_id)
               GROUP BY n ORDER BY n""").fetchall()
        return {r[0]: r[1] for r in rows}
