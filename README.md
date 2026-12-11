# Hệ CSDL lưu trữ và tìm kiếm ảnh chân dung phụ nữ

Bài tập lớn môn **Hệ cơ sở dữ liệu đa phương tiện** — Học viện Công nghệ Bưu chính Viễn thông.

Hệ thống tìm kiếm ảnh theo nội dung (CBIR) trên cơ sở dữ liệu 1 000 ảnh chân dung
phụ nữ. Đưa vào một ảnh chân dung bất kỳ, hệ thống trả về 5 ảnh giống nhất trong
kho, xếp theo độ tương đồng giảm dần.

Toàn bộ đặc trưng dùng **thị giác máy tính cổ điển**, không dùng mạng học sâu để
trích đặc trưng. Mạng nơ-ron duy nhất trong dự án là YuNet, và nó chỉ làm một việc
là phát hiện khuôn mặt cùng 5 điểm mốc ở bước tiền xử lý.

---

## 1. Tóm tắt kết quả

| Hạng mục | Giá trị |
|---|---|
| Số ảnh trong CSDL | 1 000 ảnh JPEG 256 × 256, thuộc 240 người |
| Tập truy vấn | 150 ảnh nằm ngoài CSDL: 100 ảnh "cùng người", 50 ảnh "người lạ" |
| Số chiều vector thô | 1 286 (Màu sắc 282 + Kết cấu 115 + Hình dáng 345 + Không gian 544) |
| Số chiều sau PCA | 256, giữ lại 92,4% phương sai |
| Hit@1 | 0,230 |
| Hit@5 | 0,360 |
| MRR | 0,308 |
| Precision@5 | 0,092 (trần lý thuyết 0,864) |
| Thời gian một truy vấn | ≈ 120 ms |
| Dung lượng CSDL | 8,1 MB cho cả 1 150 vector |

Chi tiết cách tính và phân tích nằm ở `results/tom_tat.json` và trong báo cáo.

---

## 2. Cấu trúc dự án

```
face-portrait-search/
│
├── config.py                 Mọi tham số của hệ thống, chỉ sửa ở đây
├── requirements.txt          Danh sách thư viện cần cài
│
├── ── Mã nguồn theo thứ tự chạy ──────────────────────────────────────
├── 0_prepare_dataset.py      PHẦN 1  Gom và chuẩn hoá bộ dữ liệu từ CelebA-HQ
├── 1_extract_offline.py      PHẦN 3  Trích đặc trưng và dựng CSDL
├── 2_search.py               PHẦN 4  Tìm 5 ảnh giống nhất cho một ảnh đầu vào
├── 3_evaluate.py             PHẦN 4c Đánh giá định lượng trên 150 truy vấn
├── 4_demo.py                 PHẦN 5  Giao diện web demo
│
├── ── Thư viện dùng chung ────────────────────────────────────────────
├── preprocess.py             Phát hiện mặt, lọc tư thế, căn chỉnh hai mắt
├── segmentation.py           Tách nền bằng GrabCut có ràng buộc hình học
├── feature_extractors.py     Trích 4 nhóm đặc trưng, chuẩn hoá L2 hai cấp
├── db.py                     Lớp quản trị CSDL SQLite (5 bảng)
├── search_engine.py          Lõi tìm kiếm, dùng chung cho script 2, 3, 4
│
├── ── Công cụ phụ ────────────────────────────────────────────────────
├── celeba_hq_meta.py         Khảo sát nhãn giới tính và danh tính của CelebA-HQ
├── check_detection.py        Chẩn đoán khâu phát hiện mặt, chọn DETECT_MAX_SIDE
├── debug_mask_preview.py     Xem nhanh mặt nạ tách nền trên vài ảnh ngẫu nhiên
├── lay_anh_tach_nen.py       Tách nền MỘT ảnh bất kỳ, ghi mặt nạ + ảnh đã tách nền
├── xuat_tach_nen.py          Tách nền TOÀN BỘ dữ liệu, ghi vào data/tach_nen/
├── xem_csdl.py               Xem nội dung database.db (chỉ đọc)
├── download_models.py        Tải mô hình YuNet về thư mục models/
├── make_figures.py           Sinh sơ đồ khối và hình minh hoạ cho báo cáo
├── 5_experiments.py          Sáu thí nghiệm bổ sung cho phần đánh giá
├── 6_make_figures2.py        Sinh hình cho báo cáo mở rộng
│
├── ── Dữ liệu ────────────────────────────────────────────────────────
├── models/                   face_detection_yunet_2023mar.onnx
├── dataset/                  1 000 ảnh CSDL: p0001_01.jpg … p0240_xx.jpg
├── data/
│   ├── dataset.csv           Danh mục 1 000 ảnh + 23 nhãn ngữ nghĩa
│   ├── queries.csv           Danh mục 150 ảnh truy vấn
│   ├── queries/              150 ảnh truy vấn
│   ├── raw/                  Ảnh gốc chưa xử lý (nếu có)
│   ├── result_grabcut/       Ảnh debug mặt nạ tách nền (debug_mask_preview.py)
│   └── tach_nen/             Mặt nạ + ảnh đã tách nền của toàn bộ dữ liệu (xuat_tach_nen.py)
├── database/                 Sinh ra ở bước 1_extract_offline.py
│   ├── database.db           CSDL SQLite, 5 bảng
│   ├── pca_model.pkl         Pipeline StandardScaler + PCA
│   ├── features.npy          Ma trận 1 150 × 256 (bản sao để nạp nhanh)
│   └── pca_variance.npy      Phương sai từng thành phần chính
└── results/                  Sinh ra ở bước 3_evaluate.py và make_figures.py
```

### Quy ước đặt tên ảnh

| Mẫu tên | Ý nghĩa |
|---|---|
| `p0184_02.jpg` | Ảnh thứ 2 của người số 184, nằm **trong** CSDL |
| `q_same_001_p0184.jpg` | Ảnh truy vấn số 1, của người 184 — người này **đã có** trong CSDL |
| `q_unseen_001.jpg` | Ảnh truy vấn số 1, của một người **chưa có** trong CSDL |

Nhờ quy ước này, script đánh giá biết được đáp án đúng chỉ từ tên tệp, không cần
tệp nhãn riêng.

---

## 3. Cài đặt

### 3.1. Yêu cầu

Python 3.10 trở lên. Dự án đã chạy thử trên macOS (Apple Silicon) với Python 3.14
và trên Linux với Python 3.13.

### 3.2. Tạo môi trường ảo

Luôn dùng môi trường ảo riêng cho dự án. **Không** cài thư viện thẳng vào Python
hệ thống bằng `pip install --break-system-packages`, vì việc đó có thể làm hỏng
Python do Homebrew quản lý.

```bash
cd face-portrait-search
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Mỗi lần mở cửa sổ dòng lệnh mới đều phải chạy lại `source .venv/bin/activate`.
Dấu hiệu nhận biết đã vào đúng môi trường: đầu dòng lệnh có chữ `(.venv)`.

### 3.3. Tải mô hình phát hiện khuôn mặt

```bash
python download_models.py
```

Lệnh này tải `face_detection_yunet_2023mar.onnx` (khoảng 230 KB) từ kho OpenCV Zoo
về thư mục `models/`. Nếu máy chặn mạng, có thể tải thủ công từ
<https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
rồi chép vào `models/`.

---

## 4. Chạy hệ thống

Dự án gồm 5 bước, tương ứng 5 phần của đề bài. Nếu thư mục `dataset/` đã có sẵn
1 000 ảnh thì **bỏ qua bước 0** và bắt đầu từ bước 1.

### Bước 0 — Chuẩn bị bộ dữ liệu (Phần 1)

Chỉ cần chạy nếu muốn dựng lại bộ dữ liệu từ đầu. Cần tải sẵn CelebA-HQ và hai
tệp nhãn của CelebA.

```bash
# Khảo sát trước: bộ dữ liệu có bao nhiêu ảnh nữ, bao nhiêu danh tính
python celeba_hq_meta.py --hq_dir ~/datasets/CelebAMask-HQ

# Chẩn đoán khâu phát hiện mặt để chọn đúng tham số DETECT_MAX_SIDE
python check_detection.py --img_dir ~/datasets/CelebAMask-HQ/CelebA-HQ-img

# Gom và chuẩn hoá dữ liệu
python 0_prepare_dataset.py --mode celeba_hq --hq_dir ~/datasets/CelebAMask-HQ
```

**Việc script làm:** đọc nhãn giới tính để lọc ra ảnh phụ nữ, phát hiện khuôn mặt,
loại ảnh quay nghiêng hoặc cúi ngửa quá ngưỡng, căn chỉnh hai mắt về toạ độ cố
định, cắt về 256 × 256, rồi chia thành ba tập: 1 000 ảnh CSDL, 100 ảnh truy vấn
"cùng người", 50 ảnh truy vấn "người lạ".

**Kết quả:** `dataset/`, `data/queries/`, `data/dataset.csv`, `data/queries.csv`.

Tỉ lệ thực tế khi nhóm chạy: 78,2% ảnh đạt yêu cầu, 21,6% bị loại do quay nghiêng.

Muốn kiểm tra hoặc xuất kết quả tách nền trước khi trích đặc trưng, xem mục
[Tách nền: xem và xuất ảnh đã tách nền](#tách-nền-xem-và-xuất-ảnh-đã-tách-nền).

### Bước 1 — Trích đặc trưng và dựng CSDL (Phần 3)

```bash
python 1_extract_offline.py
```

**Việc script làm, theo ba giai đoạn:**

1. Dựng 5 bảng trong `database/database.db`, nạp danh mục 1 150 ảnh vào bảng
   `images`.
2. Với từng ảnh: tách nền → trích 4 nhóm đặc trưng → chuẩn hoá L2 hai cấp → nối
   thành vector thô 1 286 chiều → ghi vào bảng `features_raw`.
3. Huấn luyện `StandardScaler` + `PCA` **chỉ trên 1 000 ảnh CSDL**, chiếu cả
   1 150 vector xuống 256 chiều, chuẩn hoá L2 lần cuối, ghi vào `features_pca`.

**Thời gian:** khoảng 1,6 phút cho 1 150 ảnh (máy Apple Silicon). Script tự ghi
tiến độ mỗi 50 ảnh và **chạy tiếp được nếu bị ngắt giữa chừng** — chạy lại lệnh
trên là nó bỏ qua những ảnh đã có vector.

Muốn xoá sạch và làm lại từ đầu:

```bash
python 1_extract_offline.py --lam-lai
```

> Bắt buộc dùng `--lam-lai` mỗi khi sửa `feature_extractors.py`, vì vector cũ
> trong CSDL không còn khớp với cách trích mới.

### Bước 2 — Tìm kiếm (Phần 4a, 4b)

```bash
# Truy vấn bằng một ảnh có sẵn trong tập truy vấn
python 2_search.py --query data/queries/q_same_001_p0184.jpg

# Truy vấn bằng ảnh bất kỳ trên máy (ảnh chụp thường, chưa căn chỉnh)
python 2_search.py --query ~/Desktop/anh_cua_toi.jpg --chua-can-chinh

# Lấy 10 kết quả thay vì 5
python 2_search.py --query ... --topk 10
```

**Kết quả in ra màn hình** gồm toàn bộ giá trị trung gian: thông số căn chỉnh, tỉ
lệ điểm ảnh thuộc vùng người, thống kê từng nhóm đặc trưng, vài giá trị đầu của
vector thô và vector sau PCA, bảng top-5 kèm độ tương đồng tổng hợp và theo từng
nhóm, cuối cùng là thời gian chạy từng khối.

**Kết quả ghi ra tệp** trong `results/`:
- `ketqua_<tên>.jpg` — ảnh truy vấn ghép cạnh 5 kết quả, viền xanh lá là ảnh đúng người
- `trunggian_<tên>.jpg` — ảnh căn chỉnh | mặt nạ | ảnh đã tách nền

### Bước 3 — Đánh giá (Phần 4c)

```bash
python 3_evaluate.py
```

Chạy hết 150 truy vấn và in ra bốn nhóm kết quả:

- **A.** Chỉ số xếp hạng trên 100 truy vấn "cùng người": Precision@5, trần
  Precision@5, Recall@5, Hit@1, Hit@5, MRR, mAP@5.
- **B.** Khả năng nhận ra "người lạ": so sánh phân bố điểm cao nhất của hai nhóm
  truy vấn, tính AUC và ngưỡng phân tách tốt nhất.
- **C.** Đóng góp của từng nhóm đặc trưng: chạy lại đánh giá khi chỉ dùng một
  nhóm, khi bỏ một nhóm, và cho từng khối con trong 12 khối.
- **D.** Hiệu năng: thời gian trung bình của từng khối.

**Kết quả ghi ra** `results/`: `danh_gia.csv` (chi tiết từng truy vấn),
`tom_tat.json`, và bốn biểu đồ `bd1`…`bd4`.

Thí nghiệm ở mục C hơi lâu; muốn chạy nhanh thì thêm `--bo-qua-loai-bo`.

### Bước 4 — Demo (Phần 5)

```bash
python 4_demo.py
```

Mở trình duyệt tại <http://127.0.0.1:8000>. Nhấn `Ctrl + C` để dừng.

Giao diện cho phép chọn một ảnh truy vấn có sẵn hoặc tải lên ảnh bất kỳ từ máy,
rồi hiển thị ảnh đã căn chỉnh, mặt nạ tách nền, top-5 kết quả, bảng độ tương đồng
chi tiết theo từng nhóm và thời gian chạy từng khối.

Nếu cổng 8000 đã bị chiếm: `python 4_demo.py --port 8080`.

### Sinh hình cho báo cáo

```bash
python make_figures.py
```

Xuất ra `results/`: sơ đồ khối hệ thống, một ví dụ truy vấn thành công, một ví dụ
truy vấn thất bại, và bảng điểm dạng hình.

### Tách nền: xem và xuất ảnh đã tách nền

Hệ thống **không lưu** ảnh đã tách nền: tệp trong `dataset/` và `data/queries/` là
ảnh 256 × 256 đã căn chỉnh nhưng **còn nguyên nền**. Mặt nạ được tính lại mỗi lần
trích đặc trưng (trong `1_extract_offline.py` và `search_engine.py`), dùng xong thì
bỏ. Ba script dưới đây cho phép lấy kết quả tách nền ra tệp để xem hoặc trình bày.
Cả ba gọi **đúng hàm `create_foreground_mask`** trong `segmentation.py` mà hệ thống
dùng, và **không sửa** `dataset/`, `database.db` hay mô hình PCA.

Chỉ cần đã có ảnh trong `dataset/` (hoặc một ảnh bất kỳ) và đã tải mô hình YuNet
(mục 3.3). Không cần chạy bước 1 trước.

| Mục đích | Script | Kết quả ghi vào |
|---|---|---|
| Xem nhanh vài ảnh | `debug_mask_preview.py` | `data/result_grabcut/` |
| Tách nền một ảnh bất kỳ | `lay_anh_tach_nen.py` | `results/tach_nen_demo/` |
| Tách nền toàn bộ dữ liệu | `xuat_tach_nen.py` | `data/tach_nen/` |

#### a) Xem nhanh chất lượng mặt nạ

```bash
python debug_mask_preview.py            # 12 ảnh ngẫu nhiên trong dataset/
python debug_mask_preview.py --n 24     # 24 ảnh
```

Mỗi ảnh xuất ra là một hình ghép ba phần: ảnh gốc | mặt nạ | ảnh đã tách nền.

#### b) Tách nền một ảnh

```bash
python lay_anh_tach_nen.py dataset/p0001_01.jpg                   # ảnh trong CSDL
python lay_anh_tach_nen.py ~/Desktop/anh_cua_toi.jpg --nen trang  # ảnh bất kỳ, nền trắng
python lay_anh_tach_nen.py dataset/p0001_01.jpg --out ket_qua/    # đổi thư mục ghi
```

Ảnh đúng 256 × 256 được coi là đã căn chỉnh. Ảnh khác kích thước (ảnh chụp thường,
chưa căn chỉnh) sẽ được tự động phát hiện mặt, xoay thẳng và cắt về 256 × 256
trước khi tách nền, giống cách demo xử lý ảnh tải lên.

Với mỗi ảnh `<tên>`, script ghi 4 tệp:

| Tệp | Nội dung |
|---|---|
| `<tên>_can_chinh.jpg` | Ảnh 256 × 256 đã căn chỉnh, chưa tách nền |
| `<tên>_mask.png` | Mặt nạ nhị phân: trắng (255) = người, đen (0) = nền |
| `<tên>_tach_nen.png` | Ảnh đã tách nền: nền trong suốt, hoặc trắng/đen nếu dùng `--nen` |
| `<tên>_ghep.jpg` | Ba hình trên ghép cạnh nhau để xem nhanh |

Dùng trong code Python khác:

```python
from lay_anh_tach_nen import tach_nen

anh_can_chinh, mask, anh_tach_nen = tach_nen("dataset/p0001_01.jpg", nen="trang")
```

#### c) Tách nền toàn bộ dữ liệu

```bash
python xuat_tach_nen.py                    # 1 000 ảnh trong dataset/
python xuat_tach_nen.py --tap queries      # 150 ảnh truy vấn
python xuat_tach_nen.py --tap all          # cả 1 150 ảnh
python xuat_tach_nen.py --n 20             # chạy thử 20 ảnh đầu
python xuat_tach_nen.py --tap all --nen trang   # nền trắng, xuất JPG (nhẹ hơn)
```

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `--tap` | `gallery` (mặc định), `queries`, `all` | Tập ảnh cần tách nền |
| `--nen` | `trong` (mặc định), `trang`, `den` | Nền trong suốt (PNG) hoặc tô trắng/đen (JPG) |
| `--n` | số nguyên, `0` = tất cả | Chỉ xử lý n ảnh đầu |
| `--out` | đường dẫn | Thư mục ghi, mặc định `data/tach_nen/` |

Kết quả:

```
data/tach_nen/
├── mask/<tên>.png     mặt nạ nhị phân 256 × 256
├── anh/<tên>.png      ảnh đã tách nền (hoặc .jpg nếu dùng --nen trang/den)
└── thong_ke.csv       tỉ lệ diện tích vùng người của từng ảnh
```

Khi nhóm chạy với `--tap all` trên MacBook: khoảng 50 giây cho 1 150 ảnh (khoảng
40 ms/ảnh). Vùng người chiếm trung bình 55,8% ảnh, nhỏ nhất 47,4%, lớn nhất 63,2%.
Thư mục kết quả nặng khoảng 170 MB với nền trong suốt.

#### Lưu ý

- Chạy lại sẽ **ghi đè** tệp cùng tên. Nếu xuất cả nền trong suốt lẫn nền trắng vào
  cùng thư mục, `anh/` sẽ có cả `.png` và `.jpg`; nên dùng `--out` để tách riêng.
- `data/tach_nen/` và `results/tach_nen_demo/` đã được đưa vào `.gitignore`: đây là
  ảnh khuôn mặt từ CelebA (không được phát tán lại, xem mục 10), lại nặng và tạo lại
  được bất cứ lúc nào bằng các lệnh trên.
- Tách nền **giữ khuôn mặt và phần tóc sát đường chân tóc**, còn tóc xoã hai bên phần
  lớn bị loại vì nằm ngoài ellipse ngoài hoặc trùng màu với nền. Đo trên 1 000 ảnh,
  mặt nạ giữ trung bình khoảng 53% "ô tóc" (y 0–14%, x 20–80% chiều rộng ảnh),
  trong đó gần một nửa là da trán.
- Muốn đổi cách tách nền, sửa các hằng số đầu tệp `segmentation.py` (`CORE_SCALE`,
  `OUTER_SCALE`, `GRABCUT_ITERS`, `GRABCUT_SIZE`), kiểm tra lại bằng
  `debug_mask_preview.py`, rồi **chạy lại bước 1** để vector trong CSDL khớp với
  mặt nạ mới.

---

## 5. Cơ sở dữ liệu đặc trưng

Toàn bộ hệ thống lưu trong một tệp SQLite duy nhất `database/database.db`, gồm 5 bảng:

| Bảng | Nội dung |
|---|---|
| `images` | Mỗi dòng một ảnh: tên tệp, `person_id`, thuộc tập nào, đường dẫn, kích thước |
| `feature_groups` | Mô tả 4 nhóm đặc trưng: tên, vị trí bắt đầu, số chiều |
| `features_raw` | Vector thô 1 286 chiều, lưu dạng BLOB `float32` |
| `features_pca` | Vector 256 chiều sau PCA, lưu dạng BLOB `float32` |
| `pca_model` | Số chiều, số mẫu huấn luyện, phương sai giữ lại, thời điểm huấn luyện |

**Vì sao lưu vector dạng BLOB chứ không phải 1 286 cột?** SQLite giới hạn 2 000 cột
mỗi bảng, 1 286 cột là quá sát ngưỡng; đọc ghi một BLOB cũng nhanh hơn nhiều so với
1 286 cột rời. `numpy` chuyển qua lại chỉ bằng `.tobytes()` và `np.frombuffer()`.

**Vì sao dùng SQLite chứ không chỉ ghi `.npy`?** Vector gắn chặt với ảnh và với
người qua khoá ngoại nên không thể lệch thứ tự; truy vấn được bằng SQL; chỉ một
tệp duy nhất, dễ nộp bài; và SQLite có sẵn trong thư viện chuẩn Python.

Ví dụ truy vấn trực tiếp bằng SQL:

```bash
sqlite3 database/database.db \
  "SELECT person_id, COUNT(*) n FROM images WHERE split='gallery'
   GROUP BY person_id ORDER BY n DESC LIMIT 5;"
```

---

## 6. Các tham số quan trọng trong `config.py`

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `IMG_SIZE` | 256 | Kích thước ảnh trong CSDL. Phải phù hợp độ phân giải ảnh nguồn, nếu không ảnh bị phóng to và mờ |
| `LEFT_EYE_POS` / `RIGHT_EYE_POS` | (0,35; 0,40) / (0,65; 0,40) | Toạ độ chuẩn của hai mắt sau căn chỉnh |
| `MAX_YAW_RATIO` | 0,18 | Ngưỡng loại ảnh quay nghiêng |
| `MIN_DET_SCORE` | 0,85 | Ngưỡng độ tin cậy của YuNet |
| `DETECT_MAX_SIDE` | 640 | Thu nhỏ ảnh về cạnh này **trước khi** chạy YuNet |
| `N_GALLERY` | 1000 | Số ảnh trong CSDL |
| `MAX_IMGS_PER_PERSON` | 5 | Số ảnh tối đa của một người được đưa vào CSDL |
| `PCA_DIM` | 256 | Số chiều sau khi nén |
| `TOP_K` | 5 | Số kết quả trả về |

### Vì sao `DETECT_MAX_SIDE = 640`

YuNet được huấn luyện với ảnh đầu vào cỡ vài trăm pixel. Đưa thẳng ảnh CelebA-HQ
1024 × 1024 vào thì khuôn mặt chiếm tỉ lệ lớn hơn nhiều so với lúc huấn luyện,
khiến điểm tin cậy tụt mạnh. Nhóm đo trên 40 ảnh ngẫu nhiên:

| Thu nhỏ về | Điểm tin cậy trung bình | Tỉ lệ vượt ngưỡng 0,85 |
|---|---|---|
| Giữ nguyên 1024 px | 0,764 | 5,0% |
| 800 px | 0,875 | 82,5% |
| **640 px** | **0,918** | **100%** |

Khuôn mặt vẫn được phát hiện ở cả ba mức, chỉ có điểm tin cậy thay đổi. Việc phát
hiện làm trên bản thu nhỏ, còn **căn chỉnh vẫn làm trên ảnh gốc** nên không mất nét.

### Vì sao `MAX_IMGS_PER_PERSON = 5`

Tham số này quyết định hình dạng của CSDL và trần của chỉ số đánh giá:

| Giá trị | Cấu trúc CSDL | Trần Precision@5 |
|---|---|---|
| 1 | 1 000 người, mỗi người 1 ảnh | 0,20 |
| **5** | **240 người, 2–5 ảnh/người** | **0,864 (đo thực tế)** |
| 10 | 100 người, 10 ảnh/người | 1,00 nhưng khó gom đủ dữ liệu |

Trần 0,864 chứ không phải 1,00 vì trong 100 người được truy vấn, chỉ 57 người có
đủ 5 ảnh trong CSDL, còn lại chỉ có 2–4 ảnh.

---

## 7. Chi tiết kỹ thuật đáng lưu ý

### 7.1. Chuẩn hoá L2 hai cấp

Bốn nhóm đặc trưng có đơn vị đo hoàn toàn khác nhau. Histogram đã chuẩn hoá nên
tổng bằng 1, mỗi giá trị cỡ 0,03–0,13. Color Moments là thống kê trực tiếp trên
giá trị điểm ảnh 0–255 nên mỗi giá trị cỡ 50, lớn hơn khoảng 1 000 lần.

Nếu nối thẳng rồi mới chuẩn hoá một lần, 18 chiều Color Moments (1,4% số chiều)
chiếm hơn 90% phương sai, còn 544 chiều Không gian (42,3% số chiều) đóng góp dưới
1%. Ba nhóm còn lại gần như vô tác dụng.

Vấn đề tương tự còn xảy ra **bên trong** một nhóm. Rõ nhất là nhóm Hình dáng:
11 chiều Hu + scalar có giá trị cỡ 2–20 (do đã lấy `-log10`), còn 324 chiều HOG
chỉ cỡ 0–0,3. Chuẩn hoá cả nhóm một lần thì 11 chiều Hu nuốt gần hết độ dài vector
và HOG gần như bị xoá sổ — trong khi đo riêng, HOG là khối mang nhiều thông tin
định danh nhất (Hit@5 = 0,35) còn Hu + scalar gần như không mang gì (Hit@5 = 0,06).

Vì vậy hệ thống chuẩn hoá L2 theo **hai cấp**: trước hết từng khối trong 12 khối
con, sau đó từng nhóm trong 4 nhóm, cuối cùng chuẩn hoá toàn vector.

### 7.2. Chuẩn hoá z-score trước PCA

Chuẩn hoá L2 chỉ cân bằng *độ dài* của từng khối, chưa cân bằng *phương sai* của
từng chiều. Nhiều chiều có phương sai rất nhỏ — bin histogram hiếm khi có điểm ảnh
rơi vào, hay moment Hu bậc cao gần như là hằng số vì mặt nạ bị ràng buộc bởi
ellipse hình học. PCA chọn hướng theo phương sai tuyệt đối nên bỏ qua hoàn toàn
những chiều đó, dù chúng vẫn phân biệt được người này với người kia.

`StandardScaler` đưa mọi chiều về trung bình 0, độ lệch chuẩn 1. Riêng thay đổi
này nâng Hit@1 từ **0,06 lên 0,23** và Hit@5 từ **0,09 lên 0,36**.

`StandardScaler` và `PCA` được gói chung thành một `sklearn.pipeline.Pipeline` và
lưu vào `pca_model.pkl`, để pha truy vấn chắc chắn dùng đúng tham số của pha offline.

### 7.3. Độ tương đồng theo từng nhóm

Cosine thô giữa hai histogram bất kỳ gần như luôn trên 0,98, vì histogram là đại
lượng không âm. Con số đó không phân biệt được gì. Hệ thống do đó trừ đi vector
trung bình của CSDL trước khi tính cosine theo nhóm, biến nó thành hệ số tương quan
quanh mức trung bình: giống hơn mức trung bình thì dương, khác hơn thì âm. Đây cũng
chính là việc PCA tự làm ở bước giảm chiều.

Nhờ vậy hệ thống trả lời được câu hỏi "hai ảnh này giống nhau chủ yếu ở màu sắc hay
ở hình dáng", điều mà một con số cosine duy nhất không nói được.

---

## 8. Xử lý sự cố

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `error: externally-managed-environment` khi `pip install` | Chưa kích hoạt môi trường ảo. Chạy `source .venv/bin/activate`. **Không** dùng `--break-system-packages` |
| `FileNotFoundError: Thiếu models/face_detection_yunet_2023mar.onnx` | Chạy `python download_models.py` |
| `RuntimeError: CSDL chưa có mô hình PCA` | Chưa chạy bước 1. Chạy `python 1_extract_offline.py` |
| Phần lớn ảnh bị loại vì "Độ tin cậy phát hiện thấp" | Chạy `python check_detection.py --img_dir <thư mục ảnh>` rồi đặt `DETECT_MAX_SIDE` theo khuyến nghị |
| Ảnh trong `dataset/` bị mờ | `IMG_SIZE` lớn hơn độ phân giải thực của ảnh nguồn nên ảnh bị phóng to. Giảm `IMG_SIZE` hoặc đổi nguồn ảnh |
| Mặt nạ tách nền cắt mất một phần khuôn mặt | Tăng `CORE_SCALE` trong `segmentation.py`, rồi kiểm tra lại bằng `debug_mask_preview.py` |
| `ModuleNotFoundError: No module named 'cgi'` | Lỗi của bản cũ. Bản hiện tại không dùng `cgi` nữa (module này đã bị gỡ khỏi Python 3.13) |
| `OSError: [Errno 48] Address already in use` | Cổng 8000 đang bị chiếm. Chạy `python 4_demo.py --port 8080` |
| Kết quả tìm kiếm thay đổi sau khi sửa code trích đặc trưng | Phải chạy lại `python 1_extract_offline.py --lam-lai` |

---

## 9. Giới hạn đã biết và hướng cải tiến

1. **Độ chính xác định danh còn thấp.** Hit@1 = 0,23 tuy cao gấp 53 lần mức ngẫu
   nhiên (0,0043) nhưng vẫn kém xa hệ thống dùng học sâu. Nguyên nhân cơ bản: đặc
   trưng màu sắc và kết cấu cổ điển phản ánh điều kiện chụp, lớp trang điểm và màu
   tóc nhiều hơn là phản ánh danh tính. Hai ảnh của cùng một người chụp dưới hai
   nguồn sáng khác nhau có thể cho vector cách xa nhau.

2. **HOG ở độ phân giải cao hơn cho kết quả tốt hơn nhiều.** Nhóm đã đo thử và thấy
   riêng khối HOG, nếu tăng độ phân giải, đã vượt cả hệ thống đầy đủ hiện tại:

   | Cấu hình HOG | Số chiều | Hit@1 | Hit@5 |
   |---|---|---|---|
   | 64 px, ô 16 (đang dùng) | 324 | 0,170 | 0,300 |
   | 128 px, ô 16 | 1 764 | 0,310 | 0,430 |
   | 128 px, ô 8 | 8 100 | 0,370 | 0,470 |
   | 192 px, ô 16 | 4 356 | 0,360 | 0,480 |

   Nhóm giữ cấu hình 324 chiều để tổng số chiều đúng bằng 1 286 như thiết kế đã
   trình bày ở phần 2. Đây là hướng cải tiến rõ ràng nhất nếu phát triển tiếp.

3. **Hệ thống chưa nhận ra được "người lạ".** AUC phân biệt truy vấn cùng người và
   truy vấn người lạ chỉ đạt 0,516, gần như ngẫu nhiên. Điểm tương đồng cao nhất
   của hai nhóm gần như trùng phân bố (0,550 so với 0,536). Nghĩa là hệ thống luôn
   trả về 5 ảnh, kể cả khi người trong ảnh truy vấn hoàn toàn không có trong CSDL.
   Dùng `PCA(whiten=True)` nâng AUC lên 0,626 nhưng làm giảm Hit@5 từ 0,36 xuống
   0,33 — một sự đánh đổi phải cân nhắc theo mục tiêu sử dụng.

4. **Một số moment Hu gần như là hằng số.** Vì mặt nạ bị ràng buộc bởi ellipse hình
   học nên hình dáng vùng người ở mọi ảnh rất giống nhau, khiến Hu5, Hu6, Hu7 có độ
   lệch chuẩn xấp xỉ 0. Phần thực sự hữu ích của nhóm Hình dáng là HOG, không phải
   các moment.

5. **Dư thừa giữa nhóm Màu sắc toàn cục và nhóm Không gian.** Cộng dồn 16 ô lưới
   của nhóm Không gian về bản chất cho lại histogram HSV toàn cục; hệ số tương quan
   đo được xấp xỉ 0,99. Có thể bỏ 96 chiều histogram HSV toàn cục mà gần như không
   mất gì.

---

## 10. Nguồn dữ liệu và giấy phép

Bộ ảnh lấy từ **CelebA-HQ** (Karras et al., 2018), xây trên **CelebA**
(Liu et al., 2015) của Phòng thí nghiệm Multimedia Laboratory, Đại học Trung văn
Hồng Kông.

Cả hai bộ dữ liệu **chỉ được phép dùng cho mục đích nghiên cứu phi thương mại**.
Dự án này là bài tập lớn môn học nên nằm trong phạm vi cho phép. Ảnh trong
`dataset/` không được phát tán lại ra ngoài phạm vi nộp bài.

Mô hình **YuNet** lấy từ OpenCV Zoo, giấy phép Apache 2.0.

---

## 11. Thông tin nhóm

| | |
|---|---|
| Môn học | Hệ cơ sở dữ liệu đa phương tiện |
| Giảng viên hướng dẫn | TS. Nguyễn Đình Hóa |
| Lớp | D23 — Lớp 1 |
| Nhóm | 25 |

| Họ tên | Mã sinh viên |
|---|---|
| Ngô Hồng Phúc | B23DCCN655 |
| Nguyễn Xuân Quang | B23DCCN692 |
| Trịnh Ngọc Sơn | B23DCCN725 |
