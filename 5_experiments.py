"""
5_experiments.py
================
Bộ thí nghiệm bổ sung, phục vụ phần đánh giá sâu của báo cáo.

Toàn bộ thí nghiệm chạy trực tiếp trên vector đã lưu trong CSDL nên rất nhanh:
không phải xử lý lại ảnh, chỉ cắt cột và nhân ma trận.

    TN1  Quét số chiều PCA            32, 64, 128, 256, 384, 512
    TN2  So sánh với các mốc cơ sở    ngẫu nhiên, ảnh thô, ảnh xám, chỉ histogram
    TN3  So sánh độ đo khoảng cách    cosine, Euclid, Manhattan, tương quan
    TN4  Quét Top-K                   K = 1 .. 20
    TN5  Đo khả năng mở rộng          thời gian so khớp theo kích thước CSDL
    TN6  Ảnh hưởng của phép chuẩn hoá bảng đầy đủ các phương án

Kết quả ghi ra results/thi_nghiem.json và các biểu đồ bd5..bd9.

Chạy:
    python 5_experiments.py
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from db import FeatureDB
from feature_extractors import SUB_BLOCKS, BLOCK_SLICES, TEN_NHOM_VN

RNG = np.random.default_rng(0)


# ===================================================================== #
#  HẠ TẦNG DÙNG CHUNG                                                   #
# ===================================================================== #
def nap():
    db = FeatureDB()
    ids_g, G = db.lay_ma_tran_tho("gallery")
    ids_q, Q = db.lay_ma_tran_tho("query_same")
    ids_u, U = db.lay_ma_tran_tho("query_unseen")
    mg, mq = db.thong_tin_anh(ids_g), db.thong_tin_anh(ids_q)
    pg = np.array([mg[i]["person_id"] for i in ids_g])
    pq = np.array([mq[i]["person_id"] for i in ids_q])
    dem = defaultdict(int)
    for p in pg:
        dem[p] += 1
    return db, (ids_g, G, pg), (ids_q, Q, pq), (ids_u, U), dem


def chi_so(S, pg, pq, dem, k=5):
    """S: ma trận điểm (n_truy_van x n_gallery), điểm CÀNG LỚN CÀNG GIỐNG."""
    h1 = h5 = mrr = p5 = ap5 = 0.0
    for r in range(S.shape[0]):
        o = np.argsort(-S[r])
        xep = pg[o]
        dung = xep == pq[r]
        top = dung[:k]
        p5 += top.sum() / k
        v = np.flatnonzero(dung)
        if len(v):
            h1 += v[0] == 0
            h5 += v[0] < k
            mrr += 1 / (v[0] + 1)
        sd = 0
        a = 0.0
        for i in range(k):
            if top[i]:
                sd += 1
                a += sd / (i + 1)
        ap5 += a / max(min(dem[pq[r]], k), 1)
    n = S.shape[0]
    return {"hit1": h1 / n, "hit5": h5 / n, "mrr": mrr / n,
            "p5": p5 / n, "map5": ap5 / n}


def chuan_l2(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


def auc(d, a):
    d, a = np.asarray(d), np.asarray(a)
    return float(np.mean([(d > x).mean() + 0.5 * (d == x).mean() for x in a]))


# ===================================================================== #
def tn1_quet_pca(G, Q, U, pg, pq, dem):
    """Số chiều PCA ảnh hưởng thế nào tới chất lượng, dung lượng và tốc độ."""
    print("\nTN1  Quét số chiều PCA")
    kq = []
    for nd in (32, 64, 128, 256, 384, 512):
        mh = Pipeline([("sc", StandardScaler()),
                       ("pca", PCA(n_components=nd, random_state=0))]).fit(G)
        g, q, u = (chuan_l2(mh.transform(x)) for x in (G, Q, U))
        t0 = time.perf_counter()
        S = q @ g.T
        t_so_khop = (time.perf_counter() - t0) / len(q) * 1000
        m = chi_so(S, pg, pq, dem)
        m.update({
            "so_chieu": nd,
            "phuong_sai": float(mh.named_steps["pca"].explained_variance_ratio_.sum()),
            "dung_luong_KB": nd * 4 * len(g) / 1024,
            "ms_moi_truy_van": t_so_khop,
            "auc_nguoi_la": auc(S.max(1), (u @ g.T).max(1)),
        })
        kq.append(m)
        print(f"  {nd:>4} chiều | phương sai {m['phuong_sai']:.1%} | "
              f"Hit@1 {m['hit1']:.3f} | Hit@5 {m['hit5']:.3f} | "
              f"MRR {m['mrr']:.4f} | {m['ms_moi_truy_van']:.3f} ms")
    return kq


def tn2_moc_co_so(db, G, Q, pg, pq, dem):
    """So hệ thống với các cách làm ngây thơ, để biết bộ đặc trưng đáng giá bao nhiêu."""
    print("\nTN2  So sánh với các mốc cơ sở")
    ids_g = [r["image_id"] for r in db.danh_sach_anh("gallery")]
    ids_q = [r["image_id"] for r in db.danh_sach_anh("query_same")]
    meta = db.thong_tin_anh(ids_g + ids_q)

    def doc(ids, xam=False, co=32):
        out = []
        for i in ids:
            a = cv2.imread(str(C.ROOT / meta[i]["rel_path"]),
                           cv2.IMREAD_GRAYSCALE if xam else cv2.IMREAD_COLOR)
            out.append(cv2.resize(a, (co, co), interpolation=cv2.INTER_AREA)
                       .astype(np.float32).ravel() / 255.0)
        return np.stack(out)

    kq = []

    # (a) ngẫu nhiên — trung bình 20 lần gieo
    acc = defaultdict(list)
    for s in range(20):
        S = np.random.default_rng(s).random((len(pq), len(pg)))
        for k, v in chi_so(S, pg, pq, dem).items():
            acc[k].append(v)
    kq.append({"ten": "Xếp hạng ngẫu nhiên", "so_chieu": 0,
               **{k: float(np.mean(v)) for k, v in acc.items()}})

    # (b) ảnh thô 32x32 màu / xám
    for ten, xam, co in [("Điểm ảnh thô 32x32 màu", False, 32),
                         ("Điểm ảnh thô 32x32 xám", True, 32),
                         ("Điểm ảnh thô 64x64 xám", True, 64)]:
        A, B = doc(ids_g, xam, co), doc(ids_q, xam, co)
        mu = A.mean(0)
        S = chuan_l2(B - mu) @ chuan_l2(A - mu).T
        kq.append({"ten": ten, "so_chieu": A.shape[1], **chi_so(S, pg, pq, dem)})

    # (c) chỉ histogram màu toàn cục (96+96 chiều)
    sl = np.r_[0:192]
    mu = G[:, sl].mean(0)
    S = chuan_l2(Q[:, sl] - mu) @ chuan_l2(G[:, sl] - mu).T
    kq.append({"ten": "Chỉ histogram màu toàn cục", "so_chieu": 192,
               **chi_so(S, pg, pq, dem)})

    # (d) hệ thống đầy đủ
    mh = Pipeline([("sc", StandardScaler()),
                   ("pca", PCA(n_components=256, random_state=0))]).fit(G)
    S = chuan_l2(mh.transform(Q)) @ chuan_l2(mh.transform(G)).T
    kq.append({"ten": "Hệ thống đầy đủ (1 286 -> PCA 256)", "so_chieu": 256,
               **chi_so(S, pg, pq, dem)})

    for r in kq:
        print(f"  {r['ten']:<38}{r['so_chieu']:>6} chiều | "
              f"Hit@1 {r['hit1']:.3f} | Hit@5 {r['hit5']:.3f} | MRR {r['mrr']:.4f}")
    return kq


def tn3_do_do(G, Q, pg, pq, dem):
    """Bốn cách đo mức giống nhau giữa hai vector."""
    print("\nTN3  So sánh độ đo khoảng cách")
    mh = Pipeline([("sc", StandardScaler()),
                   ("pca", PCA(n_components=256, random_state=0))]).fit(G)
    g, q = mh.transform(G), mh.transform(Q)
    gl, ql = chuan_l2(g), chuan_l2(q)
    kq = []

    S = ql @ gl.T
    kq.append({"ten": "Cosine (đang dùng)", **chi_so(S, pg, pq, dem)})

    # Euclid: khoảng cách nhỏ = giống, nên đổi dấu
    d2 = (q ** 2).sum(1)[:, None] + (g ** 2).sum(1)[None] - 2 * q @ g.T
    kq.append({"ten": "Khoảng cách Euclid", **chi_so(-d2, pg, pq, dem)})

    # Euclid trên vector đã chuẩn hoá L2 (tương đương cosine về thứ hạng)
    d2n = 2 - 2 * (ql @ gl.T)
    kq.append({"ten": "Euclid sau khi chuẩn hoá L2", **chi_so(-d2n, pg, pq, dem)})

    # Manhattan — tính theo lô để không tràn bộ nhớ
    man = np.empty((len(q), len(g)), np.float32)
    for i in range(0, len(q), 10):
        man[i:i + 10] = np.abs(ql[i:i + 10, None, :] - gl[None]).sum(-1)
    kq.append({"ten": "Khoảng cách Manhattan", **chi_so(-man, pg, pq, dem)})

    for r in kq:
        print(f"  {r['ten']:<34} Hit@1 {r['hit1']:.3f} | "
              f"Hit@5 {r['hit5']:.3f} | MRR {r['mrr']:.4f}")
    return kq


def tn4_quet_k(G, Q, pg, pq, dem):
    """Hit@K và Precision@K thay đổi thế nào khi K tăng."""
    print("\nTN4  Quét Top-K")
    mh = Pipeline([("sc", StandardScaler()),
                   ("pca", PCA(n_components=256, random_state=0))]).fit(G)
    S = chuan_l2(mh.transform(Q)) @ chuan_l2(mh.transform(G)).T
    xep = pg[np.argsort(-S, axis=1)]
    dung = xep == pq[:, None]
    kq = []
    for k in list(range(1, 11)) + [12, 15, 20, 30, 50]:
        top = dung[:, :k]
        tran = np.array([min(dem[p], k) / k for p in pq])
        kq.append({
            "k": k,
            "hit_at_k": float(top.any(1).mean()),
            "precision_at_k": float((top.sum(1) / k).mean()),
            "tran_precision": float(tran.mean()),
            "recall_at_k": float(np.mean([top[i].sum() / dem[pq[i]]
                                          for i in range(len(pq))])),
        })
    for r in kq:
        if r["k"] in (1, 3, 5, 10, 20, 50):
            print(f"  K = {r['k']:>2} | Hit@K {r['hit_at_k']:.3f} | "
                  f"P@K {r['precision_at_k']:.3f} | R@K {r['recall_at_k']:.3f}")
    return kq


def tn5_mo_rong(G, Q, pg, pq, dem):
    """Thời gian so khớp và chất lượng khi kích thước CSDL thay đổi."""
    print("\nTN5  Khả năng mở rộng theo kích thước CSDL")
    mh = Pipeline([("sc", StandardScaler()),
                   ("pca", PCA(n_components=256, random_state=0))]).fit(G)
    g_full, q = chuan_l2(mh.transform(G)), chuan_l2(mh.transform(Q))
    kq = []
    for n in (100, 250, 500, 750, 1000):
        idx = np.arange(n)
        g = g_full[idx]
        pgn = pg[idx]
        demn = defaultdict(int)
        for p in pgn:
            demn[p] += 1
        # chỉ chấm trên các truy vấn mà người đó còn ảnh trong tập con
        mask = np.isin(pq, pgn)
        t = []
        for _ in range(20):
            t0 = time.perf_counter()
            S = q @ g.T
            t.append((time.perf_counter() - t0) / len(q) * 1e6)
        m = chi_so(S[mask], pgn, pq[mask], demn) if mask.sum() else {}
        kq.append({"n_anh": n, "n_truy_van_cham": int(mask.sum()),
                   "us_moi_truy_van": float(np.median(t)),
                   "bo_nho_MB": g.nbytes / 1e6, **m})
        print(f"  {n:>5} ảnh | {np.median(t):>7.1f} µs/truy vấn | "
              f"{g.nbytes/1e6:>5.2f} MB | Hit@5 {m.get('hit5', 0):.3f} "
              f"(trên {mask.sum()} truy vấn)")
    return kq


def tn6_chuan_hoa(G, Q, pg, pq, dem):
    """Bảng đầy đủ các phương án chuẩn hoá."""
    print("\nTN6  Ảnh hưởng của phép chuẩn hoá")
    NHOM = [(s.start, s.stop) for s in BLOCK_SLICES.values()]
    SUB = [(d, d + n) for _, d, n, _ in SUB_BLOCKS]

    def cn(M, kh):
        o = M.copy()
        for a, b in kh:
            n = np.linalg.norm(o[:, a:b], axis=1, keepdims=True)
            o[:, a:b] = o[:, a:b] / np.where(n > 0, n, 1)
        return chuan_l2(o)

    def cham(g, q, zs):
        if zs:
            mu, sd = g.mean(0), g.std(0)
            sd = np.where(sd > 1e-8, sd, 1e-8)
            g, q = (g - mu) / sd, (q - mu) / sd
        mh = PCA(n_components=256, random_state=0).fit(g)
        return chi_so(chuan_l2(mh.transform(q)) @ chuan_l2(mh.transform(g)).T,
                      pg, pq, dem)

    pa = [
        ("Không chuẩn hoá khối, 1 lần L2 toàn vector", chuan_l2(G), chuan_l2(Q), False),
        ("L2 riêng 4 nhóm", cn(G, NHOM), cn(Q, NHOM), False),
        ("L2 hai cấp: 12 khối con rồi 4 nhóm", cn(cn(G, SUB), NHOM), cn(cn(Q, SUB), NHOM), False),
        ("L2 một lần + z-score", chuan_l2(G), chuan_l2(Q), True),
        ("L2 hai cấp + z-score (đang dùng)",
         cn(cn(G, SUB), NHOM), cn(cn(Q, SUB), NHOM), True),
    ]
    kq = []
    for ten, g, q, zs in pa:
        m = cham(g, q, zs)
        kq.append({"ten": ten, **m})
        print(f"  {ten:<44} Hit@1 {m['hit1']:.3f} | Hit@5 {m['hit5']:.3f} | "
              f"MRR {m['mrr']:.4f}")
    return kq


# ===================================================================== #
def main():
    ra = C.RESULT_DIR
    ra.mkdir(parents=True, exist_ok=True)
    db, (ids_g, G, pg), (ids_q, Q, pq), (ids_u, U), dem = nap()
    print(f"CSDL {len(ids_g)} ảnh / {len(set(pg))} người | "
          f"{len(ids_q)} truy vấn cùng người | {len(ids_u)} truy vấn người lạ")

    kq = {
        "tn1_quet_pca": tn1_quet_pca(G, Q, U, pg, pq, dem),
        "tn2_moc_co_so": tn2_moc_co_so(db, G, Q, pg, pq, dem),
        "tn3_do_do": tn3_do_do(G, Q, pg, pq, dem),
        "tn4_quet_k": tn4_quet_k(G, Q, pg, pq, dem),
        "tn5_mo_rong": tn5_mo_rong(G, Q, pg, pq, dem),
        "tn6_chuan_hoa": tn6_chuan_hoa(G, Q, pg, pq, dem),
    }
    db.close()
    with open(ra / "thi_nghiem.json", "w", encoding="utf-8") as f:
        json.dump(kq, f, ensure_ascii=False, indent=2)
    print(f"\nĐã ghi {ra / 'thi_nghiem.json'}")


if __name__ == "__main__":
    main()
