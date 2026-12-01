"""
0_prepare_dataset.py
====================
GIAI ĐOẠN 1 — Xây dựng bộ dữ liệu ảnh chân dung phụ nữ chuẩn hoá.

    Ảnh gốc -> YuNet phát hiện mặt -> lọc tư thế -> căn chỉnh hai mắt
            -> cắt vuông 256x256 -> dataset/

Cách tổ chức (xem chú thích trong config.py):
    dataset/        N_GALLERY ảnh, mỗi người tối đa MAX_IMGS_PER_PERSON ảnh
    data/queries/   N_QUERY_SAME ảnh của người ĐÃ có trong CSDL
                  + N_QUERY_UNSEEN ảnh của người CHƯA có trong CSDL

Ba nguồn dữ liệu:

  (a) CelebA-HQ — ảnh 1024x1024, nét nhất, KHUYÊN DÙNG:
      python 0_prepare_dataset.py celeba_hq --hq_dir D:/CelebAMask-HQ --anno_dir D:/celeba/Anno

  (b) CelebA thường — ảnh 178x218, nhớ đặt IMG_SIZE = 128 trong config.py:
      python 0_prepare_dataset.py celeba --celeba_dir D:/celeba

  (c) Bộ CelebA-HQ ĐÃ GOM SẴN theo danh tính (LatentHSJA, 527 MB) — dùng khi
      không tải được identity_CelebA.txt:
      python 0_prepare_dataset.py hq_folder --input_dir ~/datasets/identity_dataset \
             --attr_file ~/datasets/CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt

  (d) Ảnh tự sưu tầm, mỗi người một thư mục con:
      python 0_prepare_dataset.py folder --input_dir D:/anh_chan_dung
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd

import config as C
from preprocess import FaceProcessor

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEEP_ATTRS = ["Young", "Smiling", "Heavy_Makeup", "Wearing_Lipstick", "Eyeglasses",
              "Bangs", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair",
              "Wavy_Hair", "Straight_Hair", "Wearing_Earrings", "Wearing_Hat",
              "Pale_Skin", "Oval_Face", "High_Cheekbones", "Big_Lips", "Big_Nose",
              "Pointy_Nose", "Narrow_Eyes", "Arched_Eyebrows", "Rosy_Cheeks"]


# ===================================================================== #
#  1. XỬ LÝ MỘT ẢNH                                                     #
# ===================================================================== #

def xu_ly_mot_anh(proc, src, dst, stats):
    """Đọc, kiểm tra kích thước, phát hiện mặt, căn chỉnh, ghi ảnh IMG_SIZE x IMG_SIZE."""
    img = cv2.imread(str(src))
    if img is None:
        stats["Không đọc được file"] += 1
        return False
    if min(img.shape[:2]) < C.MIN_SRC_SIZE:
        stats[f"Ảnh gốc nhỏ hơn {C.MIN_SRC_SIZE} px"] += 1
        return False
    r = proc.process(img)
    if not r["ok"]:
        stats[r["reason"].split(" (")[0]] += 1
        return False
    cv2.imwrite(str(dst), r["aligned"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    stats["Đạt yêu cầu"] += 1
    return True


# ===================================================================== #
#  2. CHỌN ẢNH — dùng chung cho cả ba nguồn                             #
# ===================================================================== #

def gom_bo_du_lieu(nhom, duong_dan, proc, seed=2026, thuoc_tinh=None):
    """Chọn và xử lý ảnh theo sơ đồ đã mô tả ở đầu file.

    Tham số:
        nhom       dict {danh_tinh: [khoá ảnh, ...]}
        duong_dan  hàm khoá ảnh -> đường dẫn file gốc
        thuoc_tinh DataFrame tuỳ chọn, index là khoá ảnh, chứa nhãn CelebA

    Trả về (db_rows, q_rows, stats).
    """
    rng = random.Random(seed)
    stats = Counter()
    db_rows, q_rows = [], []

    tmp = C.ROOT / "data" / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    # Ưu tiên người có nhiều ảnh lên trước, để dành được ảnh làm truy vấn
    danh_tinh = sorted(nhom, key=lambda k: -len(nhom[k]))
    nguong = min(C.MAX_IMGS_PER_PERSON + 1, max(len(v) for v in nhom.values()))
    nhieu_anh = [k for k in danh_tinh if len(nhom[k]) >= nguong]
    it_anh = [k for k in danh_tinh if len(nhom[k]) < nguong]
    rng.shuffle(nhieu_anh)
    rng.shuffle(it_anh)
    thu_tu = nhieu_anh + it_anh

    def ghi(khoa, ten, thu_muc):
        return xu_ly_mot_anh(proc, duong_dan(khoa), thu_muc / ten, stats)

    def lam_dong(ten, pid, khoa):
        row = {"file_name": ten, "person_id": pid, "source_file": str(khoa)}
        if thuoc_tinh is not None and khoa in thuoc_tinh.index:
            row.update({a: int(thuoc_tinh.at[khoa, a] == 1)
                        for a in KEEP_ATTRS if a in thuoc_tinh.columns})
        return row

    # ---- Pha 1: lấp đầy CSDL ----
    pid, da_in = 0, 0
    con_du = {}          # danh tính -> các ảnh chưa dùng, để dành làm truy vấn
    chua_dung = []       # danh tính hoàn toàn không được đưa vào CSDL
    for khoa_nguoi in thu_tu:
        if len(db_rows) >= C.N_GALLERY:
            chua_dung.append(khoa_nguoi)
            continue
        anh = list(nhom[khoa_nguoi])
        rng.shuffle(anh)
        pid_tam = pid + 1
        da_ghi = 0
        for k in anh:
            if da_ghi >= C.MAX_IMGS_PER_PERSON or len(db_rows) >= C.N_GALLERY:
                break
            ten = f"p{pid_tam:04d}_{da_ghi + 1:02d}.jpg"
            if ghi(k, ten, C.DATASET_DIR):
                db_rows.append(lam_dong(ten, pid_tam, k))
                anh.remove(k)
                da_ghi += 1
        if da_ghi:
            pid = pid_tam
            if anh:
                con_du[pid] = (khoa_nguoi, anh)
        if len(db_rows) - da_in >= 200:
            da_in = len(db_rows)
            print(f"  CSDL: {len(db_rows)}/{C.N_GALLERY} ảnh, {pid} người")

    # ---- Pha 2: ảnh truy vấn của người ĐÃ có trong CSDL ----
    co_the_lam_qv = list(con_du)
    rng.shuffle(co_the_lam_qv)
    n = 0
    for pid_q in co_the_lam_qv:
        if n >= C.N_QUERY_SAME:
            break
        _, anh = con_du[pid_q]
        for k in anh:
            ten = f"q_same_{n + 1:03d}_p{pid_q:04d}.jpg"
            if ghi(k, ten, C.QUERY_DIR):
                q_rows.append(lam_dong(ten, pid_q, k))
                n += 1
                break
    n_same = n

    # ---- Pha 3: ảnh truy vấn của người CHƯA có trong CSDL ----
    n = 0
    for khoa_nguoi in chua_dung:
        if n >= C.N_QUERY_UNSEEN:
            break
        for k in nhom[khoa_nguoi]:
            ten = f"q_unseen_{n + 1:03d}.jpg"
            if ghi(k, ten, C.QUERY_DIR):
                q_rows.append(lam_dong(ten, -1, k))
                n += 1
                break

    for p in tmp.glob("*"):
        p.unlink()
    tmp.rmdir()

    stats["_n_query_same"] = n_same
    stats["_n_query_unseen"] = n
    return db_rows, q_rows, stats


# ===================================================================== #
#  3. BA NGUỒN DỮ LIỆU                                                  #
# ===================================================================== #

def tu_celeba_hq(args, proc):
    """CelebA-HQ: ảnh 1024x1024, nhãn danh tính suy ra qua file ánh xạ."""
    from celeba_hq_meta import bang_tong_hop

    hq_dir = Path(args.hq_dir)
    img_dir = hq_dir / "CelebA-HQ-img"
    if not img_dir.is_dir():
        found = list(hq_dir.glob("*/CelebA-HQ-img"))
        if not found:
            raise FileNotFoundError(f"Không thấy thư mục CelebA-HQ-img trong {hq_dir}")
        img_dir = found[0]

    print("Đang đọc nhãn danh tính và giới tính…")
    df = bang_tong_hop(hq_dir, args.anno_dir)
    nu = df[df["female"]]
    nhom = {k: list(v) for k, v in nu.groupby("identity").groups.items()}
    print(f"  {len(df)} ảnh, trong đó {len(nu)} ảnh nữ thuộc {len(nhom)} danh tính")
    _canh_bao_quy_mo(nhom)
    return gom_bo_du_lieu(nhom, lambda k: img_dir / k, proc, args.seed, nu)


def tu_celeba(args, proc):
    """CelebA thường (img_align_celeba, 178x218)."""
    root = Path(args.celeba_dir)
    img_dir = root / "img_align_celeba"
    if (img_dir / "img_align_celeba").is_dir():
        img_dir = img_dir / "img_align_celeba"
    attr_path = next(p for p in [root / "list_attr_celeba.txt", root / "list_attr_celeba.csv",
                                 root / "Anno" / "list_attr_celeba.txt"] if p.exists())
    id_path = next(p for p in [root / "identity_CelebA.txt",
                               root / "Anno" / "identity_CelebA.txt"] if p.exists())

    attrs = (pd.read_csv(attr_path).set_index("image_id") if attr_path.suffix == ".csv"
             else pd.read_csv(attr_path, sep=r"\s+", skiprows=1))
    ids = pd.read_csv(id_path, sep=" ", header=None,
                      names=["image_id", "identity"]).set_index("image_id")
    df = attrs.join(ids, how="inner")
    df["female"] = df["Male"] == -1
    # Chỉ giữ danh tính có >= 90% ảnh gắn nhãn nữ, loại nhiễu nhãn
    ty_le = df.groupby("identity")["female"].mean()
    nu = df[df["identity"].isin(ty_le[ty_le >= 0.9].index) & df["female"]]
    nhom = {k: list(v) for k, v in nu.groupby("identity").groups.items()}
    print(f"  {len(nu)} ảnh nữ thuộc {len(nhom)} danh tính")
    if C.IMG_SIZE > 160:
        print(f"  CẢNH BÁO: img_align_celeba chỉ 178x218. IMG_SIZE = {C.IMG_SIZE} sẽ phóng to "
              f"ảnh và làm mờ. Nên đặt IMG_SIZE = 128 và MIN_SRC_SIZE = 150.")
    _canh_bao_quy_mo(nhom)
    return gom_bo_du_lieu(nhom, lambda k: img_dir / k, proc, args.seed, nu)


def tu_thu_muc_hq(args, proc):
    """Bộ CelebA-HQ đã gom sẵn theo danh tính (LatentHSJA Facial Identity Dataset).

    Cấu trúc: <input_dir>/train/<danh tinh>/*.jpg và <input_dir>/test/<danh tinh>/*.jpg
    Hai thư mục train và test được gộp lại, vì bài toán này không cần chia tập.
    Tên tệp giữ nguyên chỉ số CelebA-HQ (vd 123.jpg) nên tra được nhãn giới tính
    từ CelebAMask-HQ-attribute-anno.txt.
    """
    root = Path(args.input_dir)
    nhom = {}
    thu_muc_con = [root / "train", root / "test"]
    if not any(d.is_dir() for d in thu_muc_con):
        thu_muc_con = [root]                       # người dùng đã gộp sẵn
    for cap in thu_muc_con:
        if not cap.is_dir():
            continue
        for d in sorted(p for p in cap.iterdir() if p.is_dir()):
            files = [f for f in sorted(d.iterdir()) if f.suffix.lower() in EXTS]
            if files:
                nhom.setdefault(d.name, []).extend(files)
    if not nhom:
        raise FileNotFoundError(f"Không thấy thư mục con nào chứa ảnh trong {root}")
    print(f"  {sum(len(v) for v in nhom.values())} ảnh thuộc {len(nhom)} danh tính")

    # Lọc giới tính nếu có tệp thuộc tính
    if args.attr_file:
        attrs = pd.read_csv(args.attr_file, sep=r"\s+", skiprows=1)
        if "Male" not in attrs.columns:
            raise ValueError("Tệp thuộc tính không có cột Male")
        la_nu = (attrs["Male"] == -1).to_dict()
        loc = {}
        for k, files in nhom.items():
            nu = [f for f in files if la_nu.get(f.name, False)]
            # Chỉ giữ danh tính mà đa số ảnh là nữ, tránh nhiễu nhãn
            if nu and len(nu) >= 0.6 * len(files):
                loc[k] = nu
        print(f"  Sau khi lọc nữ: {sum(len(v) for v in loc.values())} ảnh "
              f"thuộc {len(loc)} danh tính")
        nhom = loc
    else:
        print("  Không có --attr_file nên KHÔNG lọc giới tính, bộ dữ liệu sẽ gồm cả nam.")

    _canh_bao_quy_mo(nhom)
    return gom_bo_du_lieu(nhom, lambda k: k, proc, args.seed)


def tu_thu_muc(args, proc):
    """Ảnh tự sưu tầm: mỗi người một thư mục con."""
    root = Path(args.input_dir)
    nhom = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in EXTS)
        if files:
            nhom[d.name] = files
    print(f"  {sum(len(v) for v in nhom.values())} ảnh thuộc {len(nhom)} người")
    _canh_bao_quy_mo(nhom)
    return gom_bo_du_lieu(nhom, lambda k: k, proc, args.seed)


def _canh_bao_quy_mo(nhom):
    """Báo trước nếu dữ liệu không đủ cho cấu hình hiện tại."""
    tong = sum(min(len(v), C.MAX_IMGS_PER_PERSON) for v in nhom.values())
    du_de_truy_van = sum(1 for v in nhom.values() if len(v) > C.MAX_IMGS_PER_PERSON)
    print(f"  Với MAX_IMGS_PER_PERSON = {C.MAX_IMGS_PER_PERSON}: "
          f"gom được tối đa {tong} ảnh cho CSDL")
    print(f"  Số người còn dư ảnh để làm truy vấn 'cùng người': {du_de_truy_van}")
    if tong < C.N_GALLERY:
        print(f"  CẢNH BÁO: thiếu ảnh cho CSDL (cần {C.N_GALLERY}). "
              f"Tăng MAX_IMGS_PER_PERSON trong config.py.")
    if du_de_truy_van < C.N_QUERY_SAME:
        print(f"  CẢNH BÁO: chỉ {du_de_truy_van} người có thể làm truy vấn 'cùng người' "
              f"(cần {C.N_QUERY_SAME}). Giảm N_QUERY_SAME.")


# ===================================================================== #
#  4. MAIN                                                              #
# ===================================================================== #

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="source", required=True)

    a = sub.add_parser("celeba_hq")
    a.add_argument("--hq_dir", required=True, help="thư mục CelebAMask-HQ")
    a.add_argument("--anno_dir", required=True, help="thư mục Anno của CelebA gốc")
    a.add_argument("--seed", type=int, default=2026)

    b = sub.add_parser("celeba")
    b.add_argument("--celeba_dir", required=True)
    b.add_argument("--seed", type=int, default=2026)

    c = sub.add_parser("hq_folder")
    c.add_argument("--input_dir", required=True,
                   help="thư mục bộ CelebA-HQ đã gom theo danh tính")
    c.add_argument("--attr_file", default=None,
                   help="CelebAMask-HQ-attribute-anno.txt, để lọc ảnh nữ")
    c.add_argument("--seed", type=int, default=2026)

    e = sub.add_parser("folder")
    e.add_argument("--input_dir", required=True)
    e.add_argument("--seed", type=int, default=2026)

    args = ap.parse_args()

    for d in (C.DATASET_DIR, C.QUERY_DIR):
        d.mkdir(parents=True, exist_ok=True)
    proc = FaceProcessor()

    ham = {"celeba_hq": tu_celeba_hq, "celeba": tu_celeba,
           "hq_folder": tu_thu_muc_hq, "folder": tu_thu_muc}[args.source]
    db_rows, q_rows, stats = ham(args, proc)

    (C.ROOT / "data").mkdir(exist_ok=True)
    pd.DataFrame(db_rows).to_csv(C.ROOT / "data" / "dataset.csv", index=False)
    pd.DataFrame(q_rows).to_csv(C.ROOT / "data" / "queries.csv", index=False)

    n_same = stats.pop("_n_query_same", 0)
    n_unseen = stats.pop("_n_query_unseen", 0)
    tong = sum(stats.values())
    print("\n=== Thống kê tiền xử lý ===")
    for k, v in stats.most_common():
        print(f"  {k:<32s} {v:>6d}   ({v / max(tong, 1):.1%})")

    n_nguoi = len({r["person_id"] for r in db_rows})
    print(f"\nẢnh trong CSDL          : {len(db_rows)}  ({n_nguoi} người khác nhau)")
    print(f"Truy vấn 'cùng người'   : {n_same}")
    print(f"Truy vấn 'người chưa có': {n_unseen}")
    if len(db_rows) < C.N_GALLERY:
        print(f"\nCẢNH BÁO: chỉ gom được {len(db_rows)} ảnh, ít hơn N_GALLERY = {C.N_GALLERY}.")


if __name__ == "__main__":
    main()
