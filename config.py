"""Cấu hình chung cho hệ thống tìm kiếm ảnh chân dung phụ nữ."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"          # 1000+ ảnh chân dung đã chuẩn hoá 256x256
QUERY_DIR = ROOT / "data" / "queries"   # ảnh truy vấn (không nằm trong CSDL)
RAW_DIR = ROOT / "data" / "raw"         # ảnh gốc chưa xử lý
MASK_DEBUG_DIR = ROOT / "data" / "result_grabcut"   # ảnh debug mặt nạ tách nền
DB_DIR = ROOT / "database"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

DB_PATH = DB_DIR / "database.db"
FEATURES_NPY = DB_DIR / "features.npy"
FEATURES_CSV = DB_DIR / "features.csv"
PCA_PATH = DB_DIR / "pca_model.pkl"
RAW_CHECKPOINT = DB_DIR / "raw_features.npy"

# Mô hình phát hiện khuôn mặt YuNet (OpenCV Zoo)
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

# ---- Chuẩn hoá ảnh ----
# QUAN TRỌNG: IMG_SIZE phải phù hợp với độ phân giải ảnh NGUỒN.
# Quy trình ép hai mắt cách nhau 0,30 x IMG_SIZE pixel. Nếu khoảng cách hai mắt
# trong ảnh gốc nhỏ hơn con số đó thì ảnh bị PHÓNG TO và trở nên mờ.
#
#   Nguồn                     Khoảng cách 2 mắt   IMG_SIZE nên dùng
#   CelebA-HQ (1024x1024)         ~200-250 px        256  (thậm chí 512)
#   CelebA img_align (178x218)      ~37-40 px        128
#   Ảnh tự chụp (>= 1 MP)           >= 150 px        256
IMG_SIZE = 256                  # mọi ảnh trong CSDL: 256 x 256, JPEG
LEFT_EYE_POS = (0.35, 0.40)     # vị trí chuẩn của hai mắt sau căn chỉnh (tỉ lệ ảnh)
RIGHT_EYE_POS = (0.65, 0.40)
MAX_YAW_RATIO = 0.18            # lọc ảnh quay nghiêng
MIN_DET_SCORE = 0.85
DETECT_MAX_SIDE = 640           # thu nhỏ ảnh về cạnh dài này TRƯỚC khi chạy YuNet;
                                # việc căn chỉnh vẫn làm trên ảnh gốc nên không mất nét
MIN_SRC_SIZE = 256              # loại ảnh gốc nhỏ hơn mức này (đặt <= IMG_SIZE)

# ---- Bộ dữ liệu ----
# Đề bài chỉ yêu cầu >= 1000 ảnh, KHÔNG yêu cầu mỗi người phải có nhiều ảnh.
#
# MAX_IMGS_PER_PERSON quyết định cách tổ chức CSDL:
#   = 1  -> 1000 người khác nhau. Đa dạng nhất, dễ gom dữ liệu nhất. Nhưng mỗi
#           truy vấn chỉ có 1 ảnh đúng, nên Precision@5 tối đa chỉ 0,20 và top-5
#           trong bản demo gồm 5 người khác nhau, khó nhìn ra hệ thống làm tốt.
#   = 5  -> 200 người x 5 ảnh. CÂN BẰNG NHẤT, ĐÂY LÀ MẶC ĐỊNH. Mỗi truy vấn có
#           đúng 5 ảnh liên quan nên Precision@5 đo được đầy đủ (tối đa 1,00),
#           và top-5 có thể chứa nhiều ảnh cùng một người, demo trực quan hơn.
#   = 10 -> 100 người x 10 ảnh. Ít đa dạng, khó gom đủ dữ liệu.
#
# Chạy celeba_hq_meta.py để xem bảng khảo sát: với dữ liệu thực tế của bạn thì
# mỗi giá trị MAX gom được bao nhiêu ảnh và bao nhiêu người, trước khi quyết định.
#
# LƯU Ý khi đánh giá ở phần 4: Precision@5 tối đa = min(MAX_IMGS_PER_PERSON, 5)/5.
# Nếu đặt MAX = 1 thì trần là 0,20 — khi đó phải báo cáo Hit@1 và Hit@5 thay thế.
N_GALLERY = 1000                # tổng số ảnh trong CSDL
MAX_IMGS_PER_PERSON = 5         # số ảnh tối đa của MỘT người được đưa vào CSDL
N_QUERY_SAME = 100              # ảnh truy vấn của người ĐÃ có trong CSDL
N_QUERY_UNSEEN = 50             # ảnh truy vấn của người CHƯA có trong CSDL

# ---- Trích đặc trưng ----
PCA_DIM = 256                   # số chiều sau khi nén PCA
TOP_K = 5
