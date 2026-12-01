# Trả lời câu hỏi ôn tập — Hệ CSDL đa phương tiện

Dự án: Hệ CSDL lưu trữ và tìm kiếm ảnh chân dung phụ nữ (Nhóm 25).
Mọi con số trong tài liệu này lấy từ mã nguồn, `database/database.db` và `results/tom_tat.json`.

**Danh sách câu hỏi**

1. Giải thích các đặc trưng, chuyển từ đặc trưng sang vector, lượng tử hoá pixel
2. Chọn những đặc trưng có ý nghĩa về mặt so sánh
3. Thuật toán trích rút đặc trưng từ ảnh
4. Chuẩn hoá đặc trưng
5. Các công thức dùng để so sánh giống, khác
6. Cách tổ chức và lưu trữ dữ liệu ảnh
7. Pipeline xử lý ảnh, giải thích chi tiết từng bước
8. Mô hình cơ sở dữ liệu là gì

---

## Câu 1. Các đặc trưng là gì, chuyển từ đặc trưng sang vector thế nào, lượng tử hoá pixel ra sao

### Ý tưởng chung

Không thể so sánh trực tiếp hai ảnh 256×256×3 (196 608 giá trị) theo từng pixel, vì chỉ cần lệch vài pixel hoặc ánh sáng thay đổi một chút là kết quả đã sai lệch. Vì vậy hệ thống **tóm tắt mỗi ảnh thành một dãy số cố định** (vector đặc trưng), sao cho hai ảnh giống nhau thì hai vector nằm gần nhau.

Dự án dùng **4 nhóm đặc trưng, gồm 12 khối con, tổng cộng 1 286 chiều**:

| Nhóm | Khối con | Số chiều | Mô tả điều gì |
|---|---|---|---|
| **Màu sắc** (282) | HSV toàn cục | 96 | Phân bố màu của cả khuôn mặt |
| | Lab toàn cục | 96 | Như trên nhưng trong không gian màu gần với cảm nhận của mắt người |
| | Color Moments | 18 | Trung bình, độ lệch chuẩn, độ lệch phân phối (skewness) của 6 kênh |
| | HSV theo 3 vùng | 72 | Màu riêng của tóc, da, môi |
| **Kết cấu** (115) | LBP | 10 | Vân bề mặt cục bộ (da mịn hay sần) |
| | EOH | 9 | Hướng của các đường biên |
| | GLCM | 16 | Quan hệ mức xám giữa các cặp pixel kề nhau |
| | Gabor | 80 | Đáp ứng với 5 tần số × 8 hướng |
| **Hình dáng** (345) | Hu + scalar | 11 | Hình dạng vùng mặt nạ |
| | Tỉ lệ nhân trắc | 10 | Tỉ lệ giữa mắt, mũi, miệng |
| | HOG | 324 | Cấu trúc gradient của khuôn mặt |
| **Không gian** (544) | Lưới 4×4 | 544 | Màu và kết cấu tại *từng vị trí* trên ảnh |

### Chuyển đặc trưng thành vector

Mỗi khối con cho ra một mảng số có độ dài cố định. Ta **nối** chúng lại theo một thứ tự cố định:

```
[HSV 96 | Lab 96 | Moments 18 | 3 vùng 72 | LBP 10 | EOH 9 | GLCM 16 | Gabor 80 | Hu 11 | Nhân trắc 10 | HOG 324 | Lưới 544]
 0 ............................................................................................ 1285
```

Vị trí bắt đầu của từng nhóm được lưu trong bảng `feature_groups` (color bắt đầu ở 0, texture ở 282, shape ở 397, spatial ở 742). Nhờ đó lúc truy vấn có thể cắt vector ra để so sánh riêng từng nhóm.

### Lượng tử hoá pixel

**Lượng tử hoá** là gom một dải giá trị liên tục thành một số ít "ngăn" (bin). Mục đích:

1. Giảm số chiều: 256 mức xám mà mỗi mức một chiều thì quá nhiều.
2. Chống nhiễu: hai pixel có giá trị 120 và 123 gần như cùng màu, nên cần rơi vào cùng một ngăn.

Trong dự án có bốn chỗ lượng tử hoá:

| Ở đâu | Cách làm |
|---|---|
| Histogram HSV/Lab toàn cục | **32 bin/kênh**. Kênh H của OpenCV có giá trị 0–179, nên mỗi bin rộng 180/32 ≈ 5,6 đơn vị. Kênh S, V, L, a, b có giá trị 0–255, nên mỗi bin rộng 8 đơn vị |
| Histogram 3 vùng và lưới 4×4 | Thô hơn, **8 bin/kênh** (mỗi bin rộng 32 đơn vị), vì mỗi vùng ít pixel; chia quá mịn thì nhiều bin bằng 0 và histogram bị nhiễu |
| GLCM | Từ 256 mức xám xuống **64 mức**: `q = floor(gray / 256 × 64)`. Nếu giữ 256 mức thì ma trận GLCM có kích thước 256×256, rất thưa và không ổn định |
| EOH / HOG | Lượng tử hoá **góc** của gradient: 0–180° chia thành 9 bin, mỗi bin 20° |
| LBP | Mỗi điểm ảnh được mã hoá thành một mã nhị phân 8 bit (256 khả năng), rồi gom về **10 mẫu "uniform"** |

Ví dụ một histogram: đếm xem có bao nhiêu pixel (chỉ tính pixel thuộc mặt nạ người) rơi vào từng bin, rồi chia cho tổng số pixel để tổng các bin bằng 1. Kết quả là một vector 32 số, mỗi số cho biết tỉ lệ pixel có màu thuộc ngăn đó.

---

## Câu 2. Chọn những đặc trưng có ý nghĩa cho việc so sánh

### Lý do chọn từng nhóm (lập luận theo bài toán chân dung)

- **Màu sắc**: màu da, màu tóc, màu son là những thứ con người nhận ra đầu tiên. Dùng thêm Lab vì khoảng cách trong Lab gần với cảm nhận của mắt hơn RGB. Dùng HSV vì nó tách màu (H) khỏi độ sáng (V), nên ít bị ảnh hưởng khi ánh sáng thay đổi. Histogram 3 vùng (tóc, da, môi) dùng được **vì ảnh đã được căn chỉnh**: hai mắt luôn ở vị trí (0,35; 0,40) và (0,65; 0,40), nên vùng môi luôn nằm ở khoảng 66–76% chiều cao ảnh.
- **Kết cấu**: phân biệt da mịn hay sần, tóc thẳng hay xoăn, có kính hay không.
- **Hình dáng**: HOG mô tả đường nét của mắt, mũi, miệng và gò má. Đây là phần gắn với danh tính nhiều nhất. Tỉ lệ nhân trắc (ví dụ chiều dài mũi chia cho khoảng cách hai mắt) không bị ảnh hưởng bởi kích thước ảnh.
- **Không gian**: histogram toàn cục không biết màu nằm ở *đâu*. Một ảnh tóc đen ở trên, áo đen ở dưới có thể cho histogram giống hệt ảnh tóc đen ở dưới. Lưới 4×4 giữ lại thông tin vị trí.

### Chứng minh bằng số liệu (thí nghiệm loại bỏ trong `tom_tat.json`)

Khi dùng **chỉ một khối**:

| Khối | Số chiều | Hit@1 | Hit@5 |
|---|---|---|---|
| **HOG** | 324 | **0,22** | **0,35** |
| Lưới 4×4 | 544 | 0,17 | 0,33 |
| Gabor | 80 | 0,13 | 0,24 |
| Color Moments | 18 | 0,10 | 0,19 |
| HSV 3 vùng | 72 | 0,09 | 0,15 |
| HSV toàn cục | 96 | 0,07 | 0,15 |
| Lab toàn cục | 96 | 0,05 | 0,12 |
| EOH | 9 | 0,04 | 0,12 |
| LBP | 10 | 0,04 | 0,07 |
| GLCM | 16 | 0,02 | 0,07 |
| Hu + scalar | 11 | 0,02 | 0,06 |
| Tỉ lệ nhân trắc | 10 | 0,02 | 0,06 |

Khi **bỏ một nhóm** khỏi hệ thống đầy đủ (Hit@5 = 0,37):

- Bỏ Hình dáng thì Hit@5 giảm còn **0,28**. Đây là nhóm quan trọng nhất.
- Bỏ Màu sắc hoặc Kết cấu thì gần như không đổi (0,37 và 0,36).
- Bỏ Không gian thì Hit@5 lại **tăng lên 0,39**.

**Kết luận:** đặc trưng *có ý nghĩa* là đặc trưng phản ánh **cấu trúc khuôn mặt** (HOG, Gabor), chứ không phải điều kiện chụp. Màu sắc thay đổi theo ánh sáng và lớp trang điểm, nên phân biệt người kém. Hu moments gần như hằng số (Hu5–Hu7 có độ lệch chuẩn ≈ 0), vì mặt nạ bị ép theo hình ellipse nên mọi ảnh có hình dạng giống nhau. HSV toàn cục trùng thông tin với lưới 4×4 (tương quan ≈ 0,99). Nếu có thêm thời gian thì nên tăng độ phân giải HOG (Hit@5 lên 0,48) và bỏ các khối dư thừa.

> Nếu bị hỏi "sao bỏ Không gian lại tốt hơn mà vẫn giữ?": thiết kế 1 286 chiều đã được trình bày từ phần 2 của đề bài, và mức tăng 0,37 lên 0,39 trên 100 truy vấn chỉ tương ứng 2 truy vấn, chưa đủ để kết luận chắc chắn.

---

## Câu 3. Thuật toán trích rút đặc trưng từ ảnh

Đầu vào là ảnh 256×256 đã căn chỉnh và mặt nạ người. **Mọi đặc trưng chỉ tính trên pixel thuộc mặt nạ**, nên nền không ảnh hưởng đến kết quả.

**a) Histogram màu**: đổi BGR sang HSV và Lab, rồi dùng `cv2.calcHist` cho từng kênh (có mặt nạ), sau đó chia cho tổng.

**b) Color Moments**: với mỗi kênh, tính trên tập pixel thuộc mặt nạ:

```
μ = (1/N) Σ xᵢ                        (trung bình: màu chủ đạo)
σ = sqrt( (1/N) Σ (xᵢ − μ)² )         (độ lệch chuẩn: độ đa dạng màu)
s = (1/N) Σ ((xᵢ − μ)/σ)³             (skewness: phân phối lệch về sáng hay tối)
```

6 kênh × 3 đại lượng = 18 chiều.

**c) LBP (Local Binary Pattern, P = 8, R = 1)**: với mỗi pixel, so sánh với 8 pixel xung quanh. Hàng xóm ≥ tâm thì ghi 1, ngược lại ghi 0, thu được mã 8 bit. Mẫu "uniform" là mẫu có tối đa 2 lần chuyển 0↔1 khi đi vòng quanh. Có 9 mẫu uniform (phân biệt theo số bit 1, từ 0 đến 8) và 1 ngăn chung cho mọi mẫu không uniform, tổng cộng **10 bin**. LBP không bị ảnh hưởng khi ảnh sáng hoặc tối đều lên.

**d) EOH (Edge Orientation Histogram)**: dùng Sobel để tính `gx`, `gy`, sau đó tính độ lớn `√(gx² + gy²)` và góc `arctan2(gy, gx) mod 180°`. Lập histogram 9 bin theo góc, **mỗi pixel đóng góp bằng độ lớn gradient của nó** (biên mạnh có trọng số lớn hơn).

**e) GLCM (ma trận đồng hiện mức xám)**: lượng tử hoá về 64 mức. Ô P(i, j) đếm số cặp pixel kề nhau (khoảng cách 1) có mức xám i và j, xét theo 4 hướng 0°, 45°, 90°, 135°. Từ ma trận này tính 4 đại lượng Haralick:

```
Energy      = Σ P(i,j)²                       (độ đồng đều)
Contrast    = Σ (i−j)² P(i,j)                 (độ tương phản)
Homogeneity = Σ P(i,j) / (1 + |i−j|)          (độ mịn)
Correlation = Σ (i−μi)(j−μj) P(i,j) / (σi σj) (tính tuyến tính)
```

4 đại lượng × 4 hướng = 16 chiều.

**f) Gabor**: một bộ 40 bộ lọc (5 tần số 0,05…0,25 × 8 hướng cách nhau 22,5°), kích thước nhân 15×15, chạy trên ảnh thu nhỏ 128×128 để nhanh hơn. Mỗi bộ lọc cho ra một ảnh đáp ứng; lấy trị tuyệt đối rồi tính trung bình và độ lệch chuẩn, thu được 40 × 2 = 80 chiều. Gabor mô phỏng tế bào thị giác: nó phản ứng mạnh với các nét có một hướng và độ dày nhất định.

**g) Hu moments + scalar**: tính 7 moment Hu của mặt nạ. Các moment này bất biến với tịnh tiến, co giãn và xoay, nhưng giá trị chênh nhau rất xa nên được nén bằng `−sign(h)·log10|h|`. Thêm 4 đại lượng: tỉ lệ diện tích, chu vi chuẩn hoá, độ đặc `P²/(4πA)` và độ tròn `4πA/P²`.

**h) Tỉ lệ nhân trắc**: từ 5 điểm mốc YuNet (2 mắt, mũi, 2 khoé miệng), tính 10 tỉ lệ. **Mọi khoảng cách đều chia cho khoảng cách hai mắt** để không phụ thuộc kích thước ảnh, ví dụ chiều dài mũi, độ rộng miệng, nhân trung, chiều cao trán, góc khoé miệng.

**i) HOG**: cắt vùng theo khung bao của mặt nạ và thu về 64×64. Chia thành các ô 16×16 (4×4 = 16 ô), mỗi ô có histogram gradient 9 hướng. Gom thành khối 2×2 ô và trượt từng ô một, được 3×3 = 9 khối, mỗi khối 2×2×9 = 36 số được chuẩn hoá L2-Hys. Tổng **9 × 36 = 324 chiều**.

**j) Lưới không gian 4×4**: chia ảnh thành 16 ô, mỗi ô 64×64 pixel. Mỗi ô tính HSV 8 bin × 3 kênh (24 chiều) và LBP 10 bin, được 34 chiều; 16 × 34 = 544 chiều. Ô có dưới 10 pixel thuộc người được gán toàn số 0.

---

## Câu 4. Chuẩn hoá đặc trưng

Dự án chuẩn hoá qua **4 lớp**, và mỗi lớp có lý do riêng.

### Lớp 0: Chuẩn hoá ảnh (trước khi trích)

Căn chỉnh để hai mắt luôn nằm ở cùng toạ độ, đưa mọi ảnh về 256×256. Nếu không làm bước này thì các đặc trưng phụ thuộc vị trí (lưới 4×4, 3 vùng, HOG) sẽ vô nghĩa.

### Lớp 1–2: Chuẩn hoá L2 hai cấp

```
v ← v / ||v||₂      với ||v||₂ = sqrt(v₁² + v₂² + … + vₙ²)
```

Vấn đề cần giải quyết: các khối có **đơn vị đo khác nhau**. Mỗi bin histogram cỡ 0,03–0,13, trong khi Color Moments cỡ 50, tức lớn hơn khoảng 1 000 lần. Nếu nối thẳng các khối lại thì 18 chiều Moments (1,4% số chiều) chiếm hơn 90% phương sai, còn 544 chiều Không gian đóng góp dưới 1%.

- **Cấp 1**: chuẩn hoá L2 **từng khối trong 12 khối con**. Bước này cần thiết vì vấn đề còn xảy ra *bên trong* một nhóm: trong nhóm Hình dáng, Hu (cỡ 2–20) lấn át hoàn toàn HOG (cỡ 0–0,3), dù HOG mới là khối tốt nhất.
- **Cấp 2**: chuẩn hoá L2 **từng nhóm trong 4 nhóm**, để mỗi nhóm có "tiếng nói" ngang nhau.
- Cuối cùng chuẩn hoá L2 toàn bộ vector 1 286 chiều.

### Lớp 3: Z-score (StandardScaler) trước PCA

```
x'ⱼ = (xⱼ − μⱼ) / σⱼ        μⱼ, σⱼ tính trên 1 000 ảnh gallery
```

L2 chỉ cân bằng *độ dài* của từng khối, chưa cân bằng *phương sai* của từng chiều. PCA chọn hướng theo phương sai tuyệt đối nên sẽ bỏ qua các chiều có phương sai nhỏ, dù những chiều đó vẫn phân biệt được người. **Riêng bước này nâng Hit@1 từ 0,06 lên 0,23.**

### Lớp 4: PCA rồi chuẩn hoá L2 lần cuối

PCA giảm 1 286 chiều xuống 256 chiều, giữ lại **92,4% phương sai**. Sau đó chuẩn hoá L2 để mọi vector có độ dài 1, giúp phép so khớp ở câu 5 chỉ còn là một phép nhân ma trận.

**Điểm quan trọng**: StandardScaler và PCA **chỉ được học trên 1 000 ảnh gallery**, không dùng ảnh truy vấn, để tránh rò rỉ dữ liệu. Hai bước này được gói chung thành một `Pipeline` và lưu ở `pca_model.pkl`, nên lúc truy vấn chắc chắn dùng đúng μ, σ và các trục chính đã học.

---

## Câu 5. Công thức so sánh giống và khác

### a) Độ tương đồng cosine (công thức chính để xếp hạng)

```
cos(q, x) = (q · x) / (||q|| · ||x||) = Σ qᵢxᵢ / ( sqrt(Σqᵢ²) · sqrt(Σxᵢ²) )
```

Giá trị nằm trong khoảng [−1, 1]: bằng 1 là cùng hướng (giống nhất), bằng 0 là không liên quan, bằng −1 là ngược nhau.

Vì mọi vector đã có độ dài bằng 1, công thức rút gọn thành **tích vô hướng**, và so với cả 1 000 ảnh chỉ cần **một phép nhân ma trận**:

```
sim = M · q        (M: 1000 × 256, q: 256 × 1)   →   mất khoảng 0,15 ms
```

Sau đó sắp xếp giảm dần và lấy 5 ảnh đầu (`argsort(-sim)[:5]`).

### b) Quan hệ với khoảng cách Euclid

Với hai vector có độ dài 1:

```
||q − x||² = ||q||² + ||x||² − 2 q·x = 2 − 2·cos(q, x)
```

Vì vậy **xếp hạng theo cosine giảm dần cho kết quả giống hệt xếp hạng theo khoảng cách Euclid tăng dần**. Chọn cosine vì tính nhanh hơn và giá trị dễ hiểu hơn.

Lý do chọn cosine: cosine so sánh **hướng** (tỉ lệ giữa các thành phần) chứ không so sánh độ lớn tuyệt đối, nên phù hợp với histogram và các vector đã chuẩn hoá.

### c) Độ tương đồng theo từng nhóm (để giải thích kết quả)

Hệ thống cắt vector thô thành 4 nhóm và tính cosine **sau khi trừ vector trung bình μ của CSDL**:

```
sim_nhóm(q, x) = cos(q_nhóm − μ_nhóm, x_nhóm − μ_nhóm)
```

Lý do: histogram luôn không âm, nên cosine thô giữa hai histogram bất kỳ gần như luôn > 0,98, kể cả khi là hai người khác nhau, và con số đó không phân biệt được gì. Sau khi trừ trung bình, công thức trở thành **hệ số tương quan Pearson**: giống hơn mức trung bình thì dương, khác hơn mức trung bình thì âm. Nhờ vậy giao diện demo cho biết "hai ảnh giống nhau chủ yếu ở màu sắc hay ở hình dáng".

### d) Công thức đánh giá (phần 4c)

- **Hit@k**: tỉ lệ truy vấn có ít nhất 1 ảnh đúng người trong top-k.
- **Precision@5** = số ảnh đúng trong top-5 / 5.
- **MRR** = trung bình của 1/(thứ hạng của ảnh đúng đầu tiên).
- **AUC**: khả năng phân biệt truy vấn "cùng người" với "người lạ" dựa trên điểm cao nhất. Kết quả 0,516, gần như ngẫu nhiên.

| Chỉ số | Giá trị |
|---|---|
| Hit@1 | 0,230 |
| Hit@5 | 0,360 |
| MRR | 0,308 |
| Precision@5 | 0,092 (trần lý thuyết 0,864) |
| AUC cùng người / người lạ | 0,516 |

---

## Câu 6. Cách tổ chức và lưu trữ dữ liệu ảnh

Dự án tách thành **3 tầng lưu trữ**:

### Tầng 1: Tệp ảnh trên đĩa (dữ liệu đa phương tiện gốc)

- `dataset/`: 1 000 ảnh gallery, JPEG 256×256, thuộc 240 người.
- `data/queries/`: 150 ảnh truy vấn (100 cùng người, 50 người lạ).
- Quy ước tên tệp mã hoá luôn đáp án:
  - `p0184_02.jpg`: ảnh thứ 2 của người 184, nằm trong CSDL;
  - `q_same_001_p0184.jpg`: truy vấn của người 184, người này đã có trong CSDL;
  - `q_unseen_001.jpg`: truy vấn của người lạ.
- Ảnh **không** được lưu trong CSDL, chỉ lưu đường dẫn tương đối (`rel_path`). Lý do: ảnh nặng, và đặt ảnh trong CSDL làm CSDL phình to trong khi không bao giờ cần truy vấn trên pixel.

### Tầng 2: CSDL SQLite `database/database.db` (siêu dữ liệu + đặc trưng)

- Siêu dữ liệu: tên tệp, mã người, thuộc tập nào, kích thước, ngày thêm, 23 nhãn ngữ nghĩa.
- Vector đặc trưng lưu dạng **BLOB float32**:
  - vector thô 1 286 × 4 byte ≈ 5,1 KB/ảnh;
  - vector PCA 256 × 4 byte = 1 KB/ảnh.
- Chuyển đổi giữa mảng và BLOB: `np.asarray(v, float32).tobytes()` và `np.frombuffer(b, float32)`.
- Lý do dùng BLOB thay vì 1 286 cột: SQLite giới hạn 2 000 cột mỗi bảng, và đọc một BLOB nhanh hơn đọc 1 286 cột rời.
- Có chỉ mục (index) trên `person_id` và `split` để lọc nhanh.

### Tầng 3: Mô hình và bộ đệm

- `pca_model.pkl`: Pipeline StandardScaler + PCA.
- `features.npy`, `image_ids.npy`: bản sao ma trận để nạp nhanh.

### Lúc chạy

Hệ thống nạp toàn bộ ma trận 1 000 × 256 vào RAM một lần (≈ 1 MB), mỗi truy vấn chỉ cần một phép nhân ma trận. Với 1 000 ảnh thì duyệt tuần tự (brute-force) là đủ nhanh. Nếu kho có hàng triệu ảnh thì cần cấu trúc chỉ mục đa chiều như KD-tree, LSH hoặc FAISS.

---

## Câu 7. Pipeline xử lý chi tiết từng bước

Hệ thống có **hai pha**: offline (chạy một lần để dựng CSDL) và online (chạy cho mỗi truy vấn).

### Pha OFFLINE (`1_extract_offline.py`, khoảng 1,6 phút)

```
Nạp danh mục CSV ─► Với mỗi ảnh: [Tách nền] ─► [Trích 1 286 chiều] ─► ghi features_raw
                                                        │
                    Học Scaler + PCA trên 1 000 ảnh gallery ─► chiếu 1 150 vector ─► ghi features_pca
```

### Pha ONLINE: một truy vấn đi qua 5 khối (khoảng 120–200 ms)

```
Ảnh bất kỳ ─► [1] Tiền xử lý ─► [2] Tách nền ─► [3] Trích đặc trưng ─► [4] PCA ─► [5] So khớp ─► Top-5
              (256×256)         (mặt nạ)         (1 286 chiều)          (256)       (cosine)
```

**Khối 1: Tiền xử lý** (`preprocess.py`)

1. **Phát hiện mặt bằng YuNet**: trước tiên thu nhỏ ảnh để cạnh dài ≤ 640 px. YuNet được huấn luyện trên ảnh cỡ vài trăm pixel; đưa nguyên ảnh 1024 px vào thì độ tin cậy tụt xuống 0,76. YuNet trả về khung mặt, 5 điểm mốc và điểm tin cậy.
2. **Chọn mặt chính**: chọn mặt có tích (diện tích × độ tin cậy) lớn nhất.
3. **Lọc tư thế** (chỉ áp dụng khi dựng dữ liệu):
   - `yaw = (x_mũi − x_giữa_hai_mắt) / khoảng_cách_hai_mắt`; nếu |yaw| > 0,18 thì mặt quay nghiêng, loại.
   - `pitch` phải nằm trong khoảng (0,25; 1,0), nếu không thì mặt cúi hoặc ngửa quá nhiều.
   - Độ tin cậy phải ≥ 0,85.
4. **Căn chỉnh bằng biến đổi đồng dạng**: tính góc nghiêng `θ = atan2(dy, dx)` giữa hai mắt và hệ số co giãn `s = (0,30 × 256) / khoảng_cách_hai_mắt`. Dựng ma trận affine (xoay + co giãn + tịnh tiến) để đưa hai mắt về (89,6; 102,4) và (166,4; 102,4), rồi `warpAffine` ra ảnh 256×256 bằng nội suy bicubic. Phép biến đổi làm trên **ảnh gốc** nên không mất nét.

**Khối 2: Tách nền** (`segmentation.py`, GrabCut có ràng buộc hình học)

1. **Tiên nghiệm hình học**: vì ảnh đã căn chỉnh, vị trí khuôn mặt đã biết trước. Dựng ellipse *lõi* (chắc chắn là người), ellipse *ngoài* (ra ngoài là nền) cộng thêm hình chữ nhật cho cổ và vai, và *dải* nằm giữa hai ellipse.
2. **GrabCut** 5 vòng lặp trên ảnh 128×128, khởi tạo bằng mặt nạ ở bước 1. GrabCut mô hình hoá màu người và màu nền bằng hai mô hình hỗn hợp Gauss (GMM), rồi dùng thuật toán cắt đồ thị (graph cut) để tìm biên tối ưu.
3. **Hình thái học**: mở (opening) để xoá chấm nhiễu, đóng (closing) để lấp khe, dùng kernel ellipse 5×5.
4. Giữ **thành phần liên thông lớn nhất** và lấp các lỗ bên trong.
5. **Ràng buộc lại**: lõi luôn giữ, phần ngoài ellipse ngoài luôn bỏ. Nhờ vậy không bao giờ cắt mất khuôn mặt.
6. **Phương án dự phòng**: nếu GrabCut lỗi thì dùng thẳng ellipse hình học.

**Khối 3: Trích đặc trưng**: chạy lại YuNet trên ảnh đã căn chỉnh để lấy điểm mốc chính xác, trích 12 khối như câu 3, chuẩn hoá L2 hai cấp, được vector 1 286 chiều.

**Khối 4: Giảm chiều**: `z = PCA(Scaler(v))`, được 256 chiều, rồi chuẩn hoá L2.

**Khối 5: So khớp**: `sim = M · z`, sắp xếp lấy top-5, tra bảng `images` lấy tên tệp và mã người, rồi tính cosine theo nhóm để hiển thị.

### Thời gian từng khối (trung bình trên 150 truy vấn)

| Khối | Thời gian |
|---|---|
| 1. Tiền xử lý | ≈ 0 ms (ảnh có sẵn đã căn chỉnh) |
| 2. Tách nền | ≈ 43 ms |
| 3. Trích đặc trưng | **≈ 75 ms** (chiếm phần lớn) |
| 4. Giảm chiều | ≈ 1,5 ms |
| 5. So khớp | ≈ 0,15 ms |

---

## Câu 8. Mô hình cơ sở dữ liệu là gì

### Về mặt lý thuyết

CSDL đa phương tiện không truy vấn bằng **so khớp chính xác** kiểu `WHERE ten = 'Lan'`, mà bằng **độ tương tự**: "tìm k đối tượng gần nhất với đối tượng mẫu" (truy vấn k-NN). Mỗi ảnh được biểu diễn bởi **3 loại thông tin**:

1. **Dữ liệu gốc**: tệp ảnh.
2. **Siêu dữ liệu và nhãn ngữ nghĩa**: mô tả bằng chữ hoặc số.
3. **Vector đặc trưng nội dung**: một điểm trong không gian nhiều chiều.

Dự án dùng **mô hình quan hệ (relational) mở rộng để chứa vector đặc trưng**, cài đặt bằng SQLite. Có thể gọi là mô hình lai: phần quan hệ quản lý siêu dữ liệu, còn phần vector phục vụ tìm kiếm theo nội dung (CBIR).

### Lược đồ 6 bảng

```
                     ┌──────────────────────┐
                     │ images               │
                     │ PK image_id          │
                     │    file_name UNIQUE  │
                     │    person_id (index) │
                     │    split (index)     │
                     │    rel_path, w, h... │
                     └──────────┬───────────┘
          1–1 │                 1–1 │                1–1 │
   ┌──────────▼───────┐ ┌──────────▼───────┐ ┌──────────▼───────┐
   │ attributes       │ │ features_raw     │ │ features_pca     │
   │ PK,FK image_id   │ │ PK,FK image_id   │ │ PK,FK image_id   │
   │ 23 cột 0/1       │ │ n_dim = 1286     │ │ n_dim = 256      │
   │ (Young, Smiling…)│ │ vector BLOB      │ │ vector BLOB      │
   └──────────────────┘ └──────────────────┘ └──────────────────┘

   ┌───────────────────┐        ┌─────────────────────────┐
   │ feature_groups    │        │ pca_model (chỉ 1 dòng)  │
   │ PK group_name     │        │ n_components = 256      │
   │ start_index,n_dim │        │ n_samples = 1000        │
   │ (mô tả cấu trúc   │        │ explained_var = 0,924   │
   │  vector thô)      │        │ model_path, trained_at  │
   └───────────────────┘        └─────────────────────────┘
```

| Bảng | Nội dung |
|---|---|
| `images` | Mỗi dòng một ảnh: tên tệp, `person_id`, thuộc tập nào (`gallery` / `query_same` / `query_unseen`), đường dẫn, kích thước |
| `attributes` | 23 nhãn ngữ nghĩa lấy từ CelebA-HQ (Young, Smiling, Eyeglasses, Bangs…) |
| `feature_groups` | Mô tả 4 nhóm đặc trưng: tên, vị trí bắt đầu, số chiều |
| `features_raw` | Vector thô 1 286 chiều, BLOB `float32` |
| `features_pca` | Vector 256 chiều sau PCA, BLOB `float32` |
| `pca_model` | Số chiều, số mẫu huấn luyện, phương sai giữ lại, thời điểm huấn luyện |

### Các điểm thiết kế đáng nói

- **Quan hệ 1–1** giữa `images` và ba bảng vệ tinh, dùng khoá ngoại với `ON DELETE CASCADE`: xoá một ảnh thì vector và nhãn của nó tự động bị xoá theo, nên vector không bao giờ lệch khỏi ảnh. Đây là ưu điểm so với cách giữ tệp `.npy` và `.csv` song song.
- **Tách vector thô và vector PCA thành hai bảng**: vector PCA dùng để xếp hạng nhanh, vector thô dùng để giải thích theo nhóm và để huấn luyện lại PCA mà không phải trích lại từ ảnh.
- `feature_groups` là **siêu dữ liệu về chính vector** (giống từ điển dữ liệu), cho biết cách cắt vector 1 286 chiều.
- `pca_model` có ràng buộc `CHECK (id = 1)` để đảm bảo chỉ tồn tại một mô hình hiện hành.
- Kết hợp được **truy vấn ngữ nghĩa và truy vấn nội dung**, ví dụ "lấy vector của các ảnh có Eyeglasses = 1" bằng một phép JOIN giữa `attributes` và `features_pca`.

Ví dụ truy vấn SQL trực tiếp:

```sql
-- 5 người có nhiều ảnh nhất trong CSDL
SELECT person_id, COUNT(*) AS n
FROM images WHERE split = 'gallery'
GROUP BY person_id ORDER BY n DESC LIMIT 5;

-- Vector PCA của các ảnh đeo kính
SELECT i.file_name, f.vector
FROM images i
JOIN attributes a   ON a.image_id = i.image_id
JOIN features_pca f ON f.image_id = i.image_id
WHERE a.Eyeglasses = 1 AND i.split = 'gallery';
```
