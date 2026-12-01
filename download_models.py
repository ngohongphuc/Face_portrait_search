"""Tải mô hình phát hiện khuôn mặt YuNet (OpenCV Zoo) về thư mục models/."""
import sys
import urllib.request
import config as C


def main():
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if C.YUNET_PATH.exists() and C.YUNET_PATH.stat().st_size > 10_000:
        print(f"[OK] {C.YUNET_PATH.name} đã có sẵn")
        return
    print(f"[..] Đang tải {C.YUNET_PATH.name}")
    try:
        urllib.request.urlretrieve(C.YUNET_URL, C.YUNET_PATH)
        print(f"[OK] {C.YUNET_PATH.stat().st_size / 1e6:.1f} MB")
    except Exception as e:
        print("Không tải được:", e)
        print("Hãy tải thủ công và đặt vào models/ :", C.YUNET_URL)
        sys.exit(1)


if __name__ == "__main__":
    main()
