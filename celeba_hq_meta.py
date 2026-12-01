"""
celeba_hq_meta.py
=================
Ghép nhãn DANH TÍNH và GIỚI TÍNH cho ảnh CelebA-HQ.

CelebA-HQ (30 000 ảnh 1024x1024) được chọn ra từ CelebA gốc, nhưng bản tải về
KHÔNG kèm nhãn danh tính. Nhãn này phải suy ra qua hai bước:

    CelebA-HQ-img/123.jpg
        --(CelebA-HQ-to-CelebA-mapping.txt)-->  ảnh gốc CelebA  000456.jpg
        --(identity_CelebA.txt)-------------->  danh tính  2880

Nhãn giới tính thì có sẵn trong CelebAMask-HQ-attribute-anno.txt (cột Male).

Cần các file sau:
    <hq_dir>/CelebA-HQ-img/*.jpg
    <hq_dir>/CelebA-HQ-to-CelebA-mapping.txt
    <hq_dir>/CelebAMask-HQ-attribute-anno.txt
    <celeba_anno_dir>/identity_CelebA.txt        (lấy từ CelebA gốc, thư mục Anno)

Chạy riêng để kiểm tra trước khi dựng bộ dữ liệu:
    python celeba_hq_meta.py --hq_dir D:/CelebAMask-HQ --anno_dir D:/celeba/Anno
"""
from pathlib import Path

import pandas as pd

ATTR_NAMES = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes", "Bald",
    "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair", "Blurry", "Brown_Hair",
    "Bushy_Eyebrows", "Chubby", "Double_Chin", "Eyeglasses", "Goatee", "Gray_Hair",
    "Heavy_Makeup", "High_Cheekbones", "Male", "Mouth_Slightly_Open", "Mustache",
    "Narrow_Eyes", "No_Beard", "Oval_Face", "Pale_Skin", "Pointy_Nose",
    "Receding_Hairline", "Rosy_Cheeks", "Sideburns", "Smiling", "Straight_Hair",
    "Wavy_Hair", "Wearing_Earrings", "Wearing_Hat", "Wearing_Lipstick",
    "Wearing_Necklace", "Wearing_Necktie", "Young",
]


def _tim_file(thu_muc: Path, ten_goi_y):
    """Tìm file theo danh sách tên gợi ý, tìm cả trong thư mục con một cấp."""
    for ten in ten_goi_y:
        p = thu_muc / ten
        if p.exists():
            return p
    for ten in ten_goi_y:
        found = list(thu_muc.glob(f"*/{ten}"))
        if found:
            return found[0]
    return None


def doc_thuoc_tinh(hq_dir: Path) -> pd.DataFrame:
    """Đọc CelebAMask-HQ-attribute-anno.txt -> DataFrame, index là tên file (0.jpg)."""
    p = _tim_file(hq_dir, ["CelebAMask-HQ-attribute-anno.txt", "CelebA-HQ-attribute.txt"])
    if p is None:
        raise FileNotFoundError(
            f"Không thấy CelebAMask-HQ-attribute-anno.txt trong {hq_dir}")
    # Dòng 1: tổng số ảnh. Dòng 2: tên 40 thuộc tính. Từ dòng 3: dữ liệu.
    df = pd.read_csv(p, sep=r"\s+", skiprows=1)
    df.index.name = "file_name"
    thieu = [a for a in ATTR_NAMES if a not in df.columns]
    if thieu:
        raise ValueError(f"File thuộc tính thiếu các cột: {thieu[:5]}")
    return df


def doc_danh_tinh(hq_dir: Path, anno_dir: Path) -> pd.Series:
    """Trả về Series: tên file HQ (0.jpg) -> danh tính (int)."""
    san_co = _tim_file(hq_dir, ["CelebA-HQ-identity.txt"])
    if san_co is not None:
        s = pd.read_csv(san_co, sep=r"\s+", header=None,
                        names=["file_name", "identity"]).set_index("file_name")["identity"]
        return s.astype(int)

    anh_xa = _tim_file(hq_dir, ["CelebA-HQ-to-CelebA-mapping.txt"])
    if anh_xa is None:
        raise FileNotFoundError(
            f"Không thấy CelebA-HQ-to-CelebA-mapping.txt trong {hq_dir}.\n"
            "File này nằm trong bản tải CelebAMask-HQ.")
    m = pd.read_csv(anh_xa, sep=r"\s+")
    cot_idx = "idx" if "idx" in m.columns else m.columns[0]
    cot_goc = "orig_file" if "orig_file" in m.columns else m.columns[-1]

    p_id = _tim_file(Path(anno_dir), ["identity_CelebA.txt"])
    if p_id is None:
        raise FileNotFoundError(
            f"Không thấy identity_CelebA.txt trong {anno_dir}.\n"
            "Tải từ trang chính thức CelebA, thư mục Anno.")
    ids = pd.read_csv(p_id, sep=r"\s+", header=None,
                      names=["orig_file", "identity"]).set_index("orig_file")["identity"]

    m["file_name"] = m[cot_idx].astype(int).astype(str) + ".jpg"
    m["identity"] = m[cot_goc].map(ids)
    thieu = int(m["identity"].isna().sum())
    if thieu:
        print(f"  Cảnh báo: {thieu} ảnh HQ không tra được danh tính, sẽ bỏ qua")
    m = m.dropna(subset=["identity"])
    return m.set_index("file_name")["identity"].astype(int)


def bang_tong_hop(hq_dir, anno_dir) -> pd.DataFrame:
    """DataFrame index = tên file HQ, có cột identity, female và 40 thuộc tính."""
    hq_dir = Path(hq_dir)
    attrs = doc_thuoc_tinh(hq_dir)
    ids = doc_danh_tinh(hq_dir, anno_dir)
    df = attrs.join(ids, how="inner")
    df["female"] = df["Male"] == -1
    return df


def _thong_ke(df, n_gallery=1000, n_query_same=100):
    """In bảng giúp chọn MAX_IMGS_PER_PERSON phù hợp với dữ liệu thực tế."""
    nu = df[df["female"]]
    dem = nu.groupby("identity").size().sort_values(ascending=False)
    print(f"\nTổng: {len(df)} ảnh, {df['identity'].nunique()} danh tính")
    print(f"Ảnh nữ: {len(nu)} ({len(nu) / len(df):.1%}), "
          f"thuộc {nu['identity'].nunique()} danh tính nữ")

    print(f"\nChọn MAX_IMGS_PER_PERSON (mục tiêu {n_gallery} ảnh CSDL, "
          f"{n_query_same} truy vấn 'cùng người'):\n")
    print(f"  {'MAX':>4s} {'ảnh CSDL gom được':>18s} {'số người':>9s} "
          f"{'đủ ảnh làm truy vấn':>20s} {'Precision@5 tối đa':>19s}  kết luận")
    print("  " + "-" * 92)
    for m in (1, 2, 3, 5, 8, 10):
        # Lấy tối đa m ảnh mỗi người, cho tới khi đủ n_gallery
        lay = dem.clip(upper=m)
        cong_don = lay.cumsum()
        du = cong_don >= n_gallery
        if du.any():
            n_nguoi = int(du.idxmax() == dem.index[0]) or int(du.values.argmax()) + 1
            tong = n_gallery
        else:
            n_nguoi = len(dem)
            tong = int(lay.sum())
        # Người nằm trong CSDL mà vẫn còn dư ít nhất 1 ảnh
        trong_csdl = dem.iloc[:n_nguoi]
        du_qv = int((trong_csdl > m).sum())
        p5 = min(m, 5) / 5
        ok_gal = tong >= n_gallery
        ok_qv = du_qv >= n_query_same
        kl = "đạt" if (ok_gal and ok_qv) else (
             "thiếu ảnh CSDL" if not ok_gal else "thiếu truy vấn")
        print(f"  {m:>4d} {tong:>18d} {n_nguoi:>9d} {du_qv:>20d} {p5:>19.2f}  {kl}")

    print("\n  MAX = 5 thường là lựa chọn cân bằng nhất: mỗi truy vấn có đúng 5 ảnh")
    print("  liên quan nên Precision@5 đo được đầy đủ (tối đa 1,00), đồng thời top-5")
    print("  trong bản demo có thể chứa nhiều ảnh của cùng một người, trực quan hơn.")
    print("  MAX = 1 cho CSDL đa dạng nhất nhưng Precision@5 tối đa chỉ 0,20,")
    print("  khi đó phải báo cáo Hit@1 / Hit@5 thay thế.")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq_dir", required=True, help="thư mục CelebAMask-HQ")
    ap.add_argument("--anno_dir", required=True, help="thư mục Anno của CelebA gốc")
    ap.add_argument("--save", default=None, help="ghi CelebA-HQ-identity.txt ra đường dẫn này")
    ap.add_argument("--n_gallery", type=int, default=1000, help="số ảnh CSDL mong muốn")
    ap.add_argument("--n_query_same", type=int, default=100, help="số truy vấn 'cùng người'")
    args = ap.parse_args()

    df = bang_tong_hop(args.hq_dir, args.anno_dir)
    _thong_ke(df, args.n_gallery, args.n_query_same)
    if args.save:
        out = Path(args.save)
        df["identity"].to_csv(out, sep=" ", header=False)
        print(f"\nĐã ghi {out} ({len(df)} dòng) — lần sau script sẽ đọc thẳng file này.")


if __name__ == "__main__":
    main()
