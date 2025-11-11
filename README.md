# 🎯 PBL4 - Focus Monitoring System

Hệ thống camera giám sát sự tập trung của người học
Ứng dụng AI để nhận diện khuôn mặt, phân tích mức độ tập trung và hiển thị báo cáo theo thời gian thực.  
Đây là sản phẩm trong khuôn khổ **đồ án PBL4 - Đại học Bách Khoa Đà Nẵng (DUT)**.

---

## 🧠 Giới thiệu

- Sử dụng camera để theo dõi khuôn mặt người học.
- Phân tích trạng thái tập trung dựa trên **biểu cảm và chuyển động mắt, đầu**.
- Ghi nhận thông tin người học bằng **Face Recognition (FaceNet)**.
- Quản lý và hiển thị dữ liệu qua **giao diện web Django**.
- Hỗ trợ báo cáo thống kê sự tập trung theo thời gian.

---

## 🧩 Kiến trúc hệ thống
Camera → YOLOv8 (Face Detection)
→ FaceNet (Recognition)
→ Mediapipe (Attention Analysis)
→ Django Backend + MySQL
→ Web Dashboard


---

## 🧰 Công nghệ sử dụng

| Thành phần | Công nghệ |
|-------------|------------|
| **Ngôn ngữ chính** | Python |
| **Framework** | Django |
| **AI/ML** | PyTorch, Mediapipe, FaceNet (InceptionResnetV1), YOLOv8 |
| **Xử lý ảnh** | OpenCV, Numpy |
| **CSDL** | MySQL |
| **Giao diện** | HTML, CSS, JavaScript (Django Templates) |

---

## ⚙️ Cài đặt & Chạy thử

### 1️⃣ Clone dự án
```bash
git clone https://github.com/TuaLearnCode/CODE-DONE-1109.git
cd CODE-DONE-1109/giamsatatt
2️⃣ Tạo môi trường ảo
python -m venv39 .venv
.venv39\Scripts\activate

3️⃣ Cài thư viện
pip install -r requirements.txt

4️⃣ Cấu hình cơ sở dữ liệu

Mở file settings.py và cập nhật phần DATABASES theo cấu hình MySQL của bạn.

Sau đó chạy:

python manage.py makemigrations
python manage.py migrate

5️⃣ Chạy chương trình
python manage.py runserver


Mở trình duyệt: 👉 http://127.0.0.1:8000/

📂 Cấu trúc dự án
CODE-DONE-1109/
 ┣ 📂 giamsatatt/           # Source chính của hệ thống
 ┃ ┣ 📂 monitor/            # Xử lý nhận diện & giám sát
 ┃ ┣ 📂 static/             # CSS, JS, Images
 ┃ ┣ 📂 templates/          # Giao diện HTML
 ┃ ┣ 📜 recognition_engine.py
 ┃ ┣ 📜 views.py
 ┃ ┣ 📜 manage.py
 ┗ 📜 requirements.txt