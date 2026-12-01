"""
4_demo.py
=========
PHẦN 5 của đề bài: demo hệ thống.

Một máy chủ web nhỏ viết hoàn toàn bằng THƯ VIỆN CHUẨN của Python
(http.server). Không phải cài thêm Streamlit, Flask hay Gradio, nên chắc chắn
chạy được trên máy đã cài đủ thư viện cho các bước trước.

Giao diện cho phép:
    - chọn nhanh một ảnh truy vấn có sẵn trong data/queries/, hoặc
    - tải lên một ảnh chân dung bất kỳ từ máy;
rồi hiển thị:
    - ảnh đã căn chỉnh, mặt nạ tách nền, ảnh đã tách nền;
    - top-5 ảnh giống nhất kèm độ tương đồng tổng hợp và theo từng nhóm;
    - thời gian chạy của từng khối.

Chạy:
    python 4_demo.py
    python 4_demo.py --port 8080
rồi mở trình duyệt tại http://127.0.0.1:8000
Nhấn Ctrl + C để dừng.
"""
from __future__ import annotations

import argparse
import base64
import email.parser
import email.policy
import html
import socketserver
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np

import config as C
from search_engine import HeTimKiem

HE: HeTimKiem = None            # nạp một lần khi khởi động máy chủ


# ===================================================================== #
#  TIỆN ÍCH                                                             #
# ===================================================================== #
def anh_sang_base64(img, chieu_rong=220) -> str:
    """Mảng ảnh BGR -> chuỗi data URI để nhúng thẳng vào thẻ <img>."""
    h, w = img.shape[:2]
    if w != chieu_rong:
        img = cv2.resize(img, (chieu_rong, int(h * chieu_rong / w)),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def doc_multipart(rfile, content_type: str, content_length: int) -> dict:
    """Tách dữ liệu biểu mẫu multipart/form-data gửi lên từ trình duyệt.

    Python 3.13 đã gỡ bỏ module cgi khỏi thư viện chuẩn, nên hàm này tự phân
    tích bằng module email - vốn dùng chung một định dạng MIME.

    Trả về dict {tên trường: giá trị}, trong đó giá trị là chuỗi str với trường
    văn bản và là bytes với trường tệp.
    """
    than = rfile.read(content_length)
    thong_diep = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + than)
    kq = {}
    for phan in thong_diep.iter_parts():
        bo_cuc = phan.get("Content-Disposition", "")
        ten = phan.get_param("name", header="content-disposition")
        if not ten:
            continue
        ten_tep = phan.get_param("filename", header="content-disposition")
        noi_dung = phan.get_payload(decode=True) or b""
        if ten_tep:
            kq[ten] = noi_dung
            kq[ten + "__filename"] = ten_tep
        else:
            kq[ten] = noi_dung.decode("utf-8", "replace").strip()
    return kq


CSS = """
:root{--xanh:#2a7ab0;--cam:#d9742b;--nen:#f6f8fa;--vien:#d8e0e8;--chu:#1f2a33}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
     background:var(--nen);color:var(--chu);line-height:1.55}
.khung{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:21px;margin:0 0 4px}
.phu{color:#5b6b7a;font-size:13px;margin:0 0 22px}
.the{background:#fff;border:1px solid var(--vien);border-radius:10px;padding:18px;margin-bottom:18px}
.the h2{font-size:15px;margin:0 0 12px;color:var(--xanh)}
form{display:flex;gap:12px;flex-wrap:wrap;align-items:center}
select,input[type=file]{padding:7px 9px;border:1px solid var(--vien);border-radius:6px;
     font-size:13px;background:#fff;max-width:100%}
button{padding:8px 18px;border:0;border-radius:6px;background:var(--xanh);color:#fff;
     font-size:13px;font-weight:600;cursor:pointer}
button:hover{background:#226292}
.hang{display:flex;gap:14px;flex-wrap:wrap}
.o{text-align:center;font-size:11.5px;color:#55616c}
.o img{display:block;border-radius:7px;border:3px solid transparent;background:#eee}
.o.dung img{border-color:#3fa04a}
.o.truyvan img{border-color:var(--cam)}
.o b{display:block;font-size:12.5px;color:var(--chu);margin-top:5px}
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:6px 9px;border-bottom:1px solid var(--vien);text-align:right}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{background:#eef3f7;color:#44525e;font-weight:600}
tr.dung td{background:#eef7ef}
.loi{background:#fdecec;border:1px solid #f2b8b8;color:#8a2020;padding:12px;border-radius:8px}
.nho{font-size:11.5px;color:#6a7682;margin-top:8px}
"""


def trang(noi_dung: str) -> bytes:
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tìm kiếm ảnh chân dung</title><style>{CSS}</style></head><body>
<div class="khung">
<h1>Hệ CSDL tìm kiếm ảnh chân dung phụ nữ</h1>
<p class="phu">Nhập một ảnh chân dung, hệ thống trả về 5 ảnh giống nhất
trong cơ sở dữ liệu {HE.so_anh:,} ảnh.</p>
{noi_dung}
</div></body></html>""".encode("utf-8")


def khung_nhap() -> str:
    tuy_chon = sorted(p.name for p in C.QUERY_DIR.glob("*.jpg"))[:400]
    opts = "".join(f'<option value="{html.escape(t)}">{html.escape(t)}</option>'
                   for t in tuy_chon)
    return f"""
<div class="the"><h2>1. Chọn ảnh truy vấn có sẵn</h2>
  <form method="post" action="/tim" enctype="multipart/form-data">
    <select name="co_san">{opts}</select>
    <button type="submit">Tìm kiếm</button>
  </form>
  <p class="nho">Danh sách lấy từ thư mục data/queries/ — đây là các ảnh KHÔNG
  nằm trong cơ sở dữ liệu. Tên bắt đầu bằng q_same là người đã có trong CSDL,
  q_unseen là người chưa từng có.</p>
</div>
<div class="the"><h2>2. Hoặc tải lên ảnh của bạn</h2>
  <form method="post" action="/tim" enctype="multipart/form-data">
    <input type="file" name="tep" accept="image/*" required>
    <button type="submit">Tải lên và tìm kiếm</button>
  </form>
  <p class="nho">Ảnh tải lên sẽ được tự động phát hiện khuôn mặt, căn chỉnh hai
  mắt về vị trí chuẩn và cắt về 256 x 256 trước khi trích đặc trưng.</p>
</div>"""


def khung_ket_qua(phien, pid_that) -> str:
    # --- trung gian ---------------------------------------------------- #
    m = (phien.mat_na > 0).astype(np.uint8) * 255
    tach = cv2.bitwise_and(phien.anh_can_chinh, phien.anh_can_chinh, mask=m)
    tach[m == 0] = 255
    ty_le = (phien.mat_na > 0).sum() / phien.mat_na.size

    tg = "".join(
        f'<div class="o"><img src="{anh_sang_base64(a, 180)}"><b>{t}</b></div>'
        for a, t in ((phien.anh_can_chinh, "Đã căn chỉnh 256×256"),
                     (cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), f"Mặt nạ ({ty_le:.0%})"),
                     (tach, "Đã tách nền")))

    # --- top-5 ảnh ----------------------------------------------------- #
    o = [f'<div class="o truyvan"><img src="{anh_sang_base64(phien.anh_can_chinh)}">'
         f'<b>ẢNH TRUY VẤN</b>{html.escape(phien.duong_dan_truy_van.name)}</div>']
    for r in phien.ket_qua:
        img = cv2.imread(str(r.duong_dan))
        if img is None:
            continue
        lop = "o dung" if (pid_that is not None and r.person_id == pid_that) else "o"
        o.append(f'<div class="{lop}"><img src="{anh_sang_base64(img)}">'
                 f'<b>#{r.hang} &nbsp; {r.do_tuong_dong:.4f}</b>'
                 f'{html.escape(r.file_name)}<br>người {r.person_id}</div>')

    # --- bảng điểm ------------------------------------------------------ #
    dong = ""
    for r in phien.ket_qua:
        cls = ' class="dung"' if (pid_that is not None and r.person_id == pid_that) else ""
        dong += (f"<tr{cls}><td>{r.hang}</td><td>{html.escape(r.file_name)}</td>"
                 f"<td>{r.person_id}</td><td><b>{r.do_tuong_dong:.4f}</b></td>"
                 f"<td>{r.theo_nhom['Màu sắc']:.3f}</td>"
                 f"<td>{r.theo_nhom['Kết cấu']:.3f}</td>"
                 f"<td>{r.theo_nhom['Hình dáng']:.3f}</td>"
                 f"<td>{r.theo_nhom['Không gian']:.3f}</td></tr>")

    # --- thời gian ------------------------------------------------------ #
    tong = sum(phien.thoi_gian.values())
    tg_dong = "".join(
        f"<tr><td colspan=3>{k.split('_', 1)[1].replace('_', ' ')}</td>"
        f"<td>{v * 1000:.1f} ms</td><td colspan=4>{v / tong:.1%}</td></tr>"
        for k, v in phien.thoi_gian.items())

    nhan_dung = ""
    if pid_that is not None:
        n = sum(1 for r in phien.ket_qua if r.person_id == pid_that)
        nhan_dung = (f'<p class="nho">Người thật của ảnh truy vấn: <b>{pid_that}</b>. '
                     f'Số ảnh đúng trong top-{len(phien.ket_qua)}: <b>{n}</b> '
                     f'(viền xanh lá).</p>')

    return f"""
<div class="the"><h2>Kết quả trung gian: tiền xử lý và tách nền</h2>
  <div class="hang">{tg}</div>
  {'<p class="nho">' + html.escape(phien.ghi_chu) + '</p>' if phien.ghi_chu else ''}
</div>
<div class="the"><h2>Top {len(phien.ket_qua)} ảnh giống nhất</h2>
  <div class="hang">{''.join(o)}</div>{nhan_dung}
</div>
<div class="the"><h2>Độ tương đồng chi tiết</h2>
  <table><tr><th>Hạng</th><th>Tên tệp</th><th>Người</th><th>Tổng hợp</th>
  <th>Màu sắc</th><th>Kết cấu</th><th>Hình dáng</th><th>Không gian</th></tr>
  {dong}</table>
  <p class="nho">Cột <i>Tổng hợp</i> là cosine trên vector 256 chiều sau PCA, đây là
  điểm dùng để xếp hạng. Bốn cột còn lại là cosine tính riêng trên từng nhóm đặc
  trưng của vector thô sau khi trừ vector trung bình của CSDL, cho biết hai ảnh
  giống nhau chủ yếu nhờ nhóm nào.</p>
</div>
<div class="the"><h2>Thời gian chạy từng khối</h2>
  <table><tr><th colspan=3>Khối</th><th>Thời gian</th><th colspan=4>Tỉ lệ</th></tr>
  {tg_dong}
  <tr><td colspan=3><b>TỔNG</b></td><td><b>{tong * 1000:.1f} ms</b></td>
  <td colspan=4></td></tr></table>
</div>
<div class="the"><a href="/">&larr; Tìm ảnh khác</a></div>"""


# ===================================================================== #
class XuLy(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass                      # tắt log mặc định cho gọn màn hình

    def _tra(self, body: bytes, ma=200):
        self.send_response(ma)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._tra(trang(khung_nhap()))
        else:
            self._tra(trang('<div class="loi">Không tìm thấy trang.</div>'), 404)

    def do_POST(self):
        if self.path != "/tim":
            return self._tra(trang('<div class="loi">Đường dẫn không hợp lệ.</div>'), 404)
        tam = None
        try:
            form = doc_multipart(self.rfile, self.headers["Content-Type"],
                                 int(self.headers.get("Content-Length", 0)))

            if form.get("tep"):
                tam = Path(tempfile.mkstemp(suffix=".jpg")[1])
                tam.write_bytes(form["tep"])
                duong_dan = tam
            else:
                ten = form.get("co_san", "")
                duong_dan = C.QUERY_DIR / Path(ten).name     # chặn đường dẫn lạ
                if not duong_dan.exists():
                    raise FileNotFoundError(f"Không thấy ảnh {ten}")

            pid_that = None
            r = HE.db.con.execute("SELECT person_id FROM images WHERE file_name=?",
                                  (Path(duong_dan).name,)).fetchone()
            if r:
                pid_that = r[0]

            phien = HE.truy_van(duong_dan, top_k=C.TOP_K,
                                da_can_chinh=False if tam else None)
            self._tra(trang(khung_ket_qua(phien, pid_that)))

        except Exception as e:
            traceback.print_exc()
            self._tra(trang(
                f'<div class="loi"><b>Không xử lý được ảnh.</b><br>{html.escape(str(e))}'
                f'<br><br>Nếu đây là ảnh bạn tải lên, hãy thử ảnh khác có khuôn mặt rõ, '
                f'nhìn thẳng và đủ lớn.</div>'
                f'<div class="the"><a href="/">&larr; Quay lại</a></div>'), 500)
        finally:
            if tam and tam.exists():
                tam.unlink()


class MayChu(socketserver.TCPServer):
    """Máy chủ xử lý tuần tự, KHÔNG dùng đa luồng.

    Lý do: kết nối SQLite chỉ dùng được trong đúng luồng đã tạo ra nó. Một
    máy chủ đa luồng sẽ gọi CSDL từ luồng khác và báo lỗi. Demo chỉ phục vụ
    một người dùng, mỗi truy vấn khoảng 120 ms, nên xử lý tuần tự là đủ.
    """
    allow_reuse_address = True


def main():
    global HE
    ap = argparse.ArgumentParser(description="Demo hệ thống (Phần 5)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    print("Đang nạp cơ sở dữ liệu đặc trưng...")
    HE = HeTimKiem()
    print(f"Đã nạp {HE.so_anh:,} ảnh.\n")
    print(f"  Mở trình duyệt tại:  http://{args.host}:{args.port}")
    print("  Nhấn Ctrl + C để dừng máy chủ.\n")
    try:
        with MayChu((args.host, args.port), XuLy) as srv:
            srv.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        HE.close()


if __name__ == "__main__":
    main()
