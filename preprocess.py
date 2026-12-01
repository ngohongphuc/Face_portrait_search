"""
Module TIỀN XỬ LÝ: phát hiện khuôn mặt, kiểm tra "chụp thẳng", căn chỉnh và chuẩn hoá kích thước.

Vào : ảnh BGR bất kỳ (numpy array)
Ra  : ảnh 256x256 đã căn chỉnh (2 mắt nằm ở vị trí cố định), 5 điểm mốc + khung mặt
      trong toạ độ ảnh đã căn chỉnh, và các chỉ số kiểm tra chất lượng.
"""
import math
import cv2
import numpy as np

import config as C


class FaceProcessor:
    def __init__(self, yunet_path=C.YUNET_PATH, score_threshold=0.6):
        if not yunet_path.exists():
            raise FileNotFoundError(f"Thiếu {yunet_path}. Chạy: python download_models.py")
        self.det = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320),
                                             score_threshold, 0.3, 5000)

    # ------------------------------------------------------------------ #
    def detect(self, img):
        """Trả về mảng N x 15: [x, y, w, h, 5 cặp (x,y) điểm mốc, score].

        YuNet được huấn luyện với ảnh đầu vào cỡ vài trăm pixel. Đưa thẳng ảnh
        1024x1024 vào thì khuôn mặt chiếm tỉ lệ quá lớn so với phân bố lúc huấn
        luyện, khiến độ tin cậy tụt mạnh và gần như mọi ảnh đều bị loại. Vì vậy
        việc phát hiện được thực hiện trên bản thu nhỏ (cạnh dài tối đa
        DETECT_MAX_SIDE), sau đó toạ độ khung và điểm mốc được nhân ngược về hệ
        toạ độ của ảnh gốc. Phép căn chỉnh phía sau vẫn chạy trên ảnh gốc nên
        không mất độ nét.
        """
        h, w = img.shape[:2]
        scale = min(1.0, C.DETECT_MAX_SIDE / max(h, w))
        if scale < 1.0:
            small = cv2.resize(img, (max(int(w * scale), 1), max(int(h * scale), 1)),
                               interpolation=cv2.INTER_AREA)
        else:
            small, scale = img, 1.0

        sh, sw = small.shape[:2]
        self.det.setInputSize((sw, sh))
        _, faces = self.det.detect(small)
        if faces is None:
            return np.zeros((0, 15), np.float32)

        faces = np.asarray(faces, np.float32).copy()
        if scale < 1.0:
            faces[:, :14] /= scale      # 4 toạ độ khung + 10 toạ độ điểm mốc
        return faces

    @staticmethod
    def best_face(faces):
        """Chọn mặt lớn nhất (theo diện tích x score) – ảnh chân dung có 1 người chính."""
        areas = faces[:, 2] * faces[:, 3] * faces[:, 14]
        return faces[int(np.argmax(areas))]

    # ------------------------------------------------------------------ #
    @staticmethod
    def parse(face):
        """Tách khung mặt & 5 điểm mốc; sắp xếp mắt/miệng theo trục x của ảnh."""
        box = face[:4].astype(np.float64)
        pts = face[4:14].reshape(5, 2).astype(np.float64)
        eyes = pts[[0, 1]][np.argsort(pts[[0, 1], 0])]      # mắt trái-ảnh, phải-ảnh
        mouth = pts[[3, 4]][np.argsort(pts[[3, 4], 0])]
        return {"box": box, "eye_l": eyes[0], "eye_r": eyes[1], "nose": pts[2],
                "mouth_l": mouth[0], "mouth_r": mouth[1], "score": float(face[14])}

    @staticmethod
    def alignment_matrix(eye_l, eye_r, size=C.IMG_SIZE):
        """Ma trận biến đổi đồng dạng (xoay + co giãn + tịnh tiến) đưa 2 mắt về vị trí chuẩn."""
        dx, dy = eye_r - eye_l
        angle = math.degrees(math.atan2(dy, dx))
        desired = (C.RIGHT_EYE_POS[0] - C.LEFT_EYE_POS[0]) * size
        scale = desired / max(math.hypot(dx, dy), 1e-6)
        center = (eye_l + eye_r) / 2.0
        M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, scale)
        M[0, 2] += size * 0.5 - center[0]
        M[1, 2] += size * C.LEFT_EYE_POS[1] - center[1]
        return M, angle

    @staticmethod
    def transform_points(M, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        return pts @ M[:, :2].T + M[:, 2]

    @staticmethod
    def pose_ratios(lm):
        """Ước lượng tư thế từ 5 điểm: yaw (quay trái/phải) và pitch (cúi/ngửa)."""
        d = np.linalg.norm(lm["eye_r"] - lm["eye_l"])
        mid = (lm["eye_l"] + lm["eye_r"]) / 2
        yaw = (lm["nose"][0] - mid[0]) / d
        pitch = (lm["nose"][1] - mid[1]) / d
        return float(yaw), float(pitch)

    # ------------------------------------------------------------------ #
    def process(self, img, size=C.IMG_SIZE, check_frontal=True):
        """Toàn bộ bước tiền xử lý. Trả về dict (ok=False kèm lý do nếu ảnh không đạt)."""
        faces = self.detect(img)
        if len(faces) == 0:
            return {"ok": False, "reason": "Không phát hiện được khuôn mặt"}
        lm = self.parse(self.best_face(faces))
        if lm["score"] < C.MIN_DET_SCORE and check_frontal:
            return {"ok": False, "reason": f"Độ tin cậy phát hiện thấp ({lm['score']:.2f})"}
        yaw, pitch = self.pose_ratios(lm)
        if check_frontal and abs(yaw) > C.MAX_YAW_RATIO:
            return {"ok": False, "reason": f"Mặt quay nghiêng (yaw ratio = {yaw:.2f})"}
        if check_frontal and not (0.25 < pitch < 1.0):
            return {"ok": False, "reason": f"Mặt cúi/ngửa quá nhiều (pitch ratio = {pitch:.2f})"}

        M, angle = self.alignment_matrix(lm["eye_l"], lm["eye_r"], size)
        aligned = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return {"ok": True, "aligned": aligned, "n_faces": int(len(faces)),
                "det_score": lm["score"], "roll_deg": float(angle),
                "yaw_ratio": yaw, "pitch_ratio": pitch, "affine": M}

    def landmarks_on_aligned(self, aligned):
        """Chạy lại phát hiện trên ảnh đã chuẩn hoá để lấy điểm mốc nhất quán cho trích đặc trưng."""
        faces = self.detect(aligned)
        if len(faces) == 0:
            return None, None
        face = self.best_face(faces)
        return face, self.parse(face)


def draw_landmarks(img, lm):
    """Vẽ khung mặt và 5 điểm mốc (dùng cho minh hoạ)."""
    out = img.copy()
    x, y, w, h = lm["box"].astype(int)
    cv2.rectangle(out, (x, y), (x + w, y + h), (90, 200, 90), 1)
    for k, col in [("eye_l", (255, 120, 0)), ("eye_r", (255, 120, 0)), ("nose", (0, 200, 255)),
                   ("mouth_l", (180, 60, 220)), ("mouth_r", (180, 60, 220))]:
        cv2.circle(out, tuple(int(v) for v in lm[k]), 3, col, -1)
    return out
