# monitor/views.py
import os
import time
import threading
import cv2
import numpy as np
import torch

from django.http import StreamingHttpResponse, HttpResponseServerError, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render, redirect
from django.views.generic import ListView

# ====== Import models & forms ======
from .models.models import Student, Seasion, FocusRecord, FaceEmbedding
from .forms.forms import FocusRecordForm

# ====== Import AI modules của bạn ======
from .core.recognition.engine import RecognitionEngine, UNKNOWN_NAME, iou_xyxy  # noqa: F401
from .core.behavior.behavior_analyzer import BieuCamAnalyzer
from ultralytics import YOLO


# ==========================
# 1) Các view hiện có (giữ nguyên)
# ==========================
def home(request):
    # template: monitor/home.html
    return render(request, 'monitor/home.html')


class StudentListView(ListView):
    model = Student
    template_name = 'monitor/student_list.html'
    context_object_name = 'students'
    paginate_by = 20


class SeasionListView(ListView):
    model = Seasion
    template_name = 'monitor/seasion_list.html'
    context_object_name = 'seasions'
    paginate_by = 20


def focus_record_create(request):
    if request.method == 'POST':
        form = FocusRecordForm(request.POST)
        if form.is_valid():
            form.save()
            return redirect('monitor:seasion_list')
    else:
        form = FocusRecordForm()
    return render(request, 'monitor/focus_record_create.html', {'form': form})


# ==========================
# 2) Trang camera (HTML)
# ==========================
def camera_page(request):
    """
    Trang HTML hiển thị <img src="/camera/stream/"> để xem MJPEG.
    Template: monitor/camera.html
    """
    return render(request, 'monitor/camera.html')


# ==========================
# 3) Pipeline AI chạy nền + MJPEG stream
# ==========================

# --- Cấu hình ---
CAM_INDEX = 0
VIEW_W, VIEW_H = 640, 480
CONF_THRES = 0.45
RECOG_EVERY_N = 1

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "yolov8s-face-lindevs.pt")
FACES_DB_PATH = os.path.join(BASE_DIR, "faces_db.npz")



class _AIPipeline:
    """
    Đọc webcam trong thread nền, chạy YOLO + RecognitionEngine + BieuCamAnalyzer,
    vẽ overlay lên frame và lưu frame mới nhất để stream ra MJPEG.
    """
    def __init__(self):
        self.started = False
        self.lock = threading.Lock()
        self.cap = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.recog = None
        self.analyzer = None

        self.frame = None  # frame đã vẽ overlay (BGR)
        self.frame_count = 0
        self.latest_boxes = []
        self.latest_scores = []
        self.latest_names = []
        self.latest_confs = []
        self.last_analysis = None
        self.client_count = 0

    def start(self):
        with self.lock:
            if self.started:
                return

            # Mở webcam
            self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_MSMF)
            if not self.cap.isOpened():
                raise RuntimeError("Không mở được webcam.")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIEW_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIEW_H)

            # Load YOLO
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(f"Không tìm thấy model: {MODEL_PATH}")
            self.model = YOLO(MODEL_PATH)
            if torch.cuda.is_available():
                self.model.to("cuda")
            try:
                self.model.fuse()
            except Exception:
                pass

            # Load Recognition + Analyzer
            self.recog = RecognitionEngine(self.device)
            try:
                if os.path.exists(FACES_DB_PATH):
                    self.recog.load_db(FACES_DB_PATH)
            except Exception:
                pass

            self.analyzer = BieuCamAnalyzer()
            self.started = True

            # Start thread
            th = threading.Thread(target=self._loop, daemon=True)
            th.start()

    def _loop(self):
        while self.started and self.cap:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            f = cv2.resize(f, (VIEW_W, VIEW_H))
            self.frame_count += 1

            # Detect
            res = self.model(f, conf=CONF_THRES, verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes else np.zeros((0, 4), dtype=int)
            scores = res.boxes.conf.cpu().numpy().tolist() if res.boxes else []

            # Recognition
            if len(boxes) > 0 and (self.frame_count % RECOG_EVERY_N == 0):
                embs, idx = self.recog.embed_batch(f, boxes)
                if embs is not None:
                    pn, pc = self.recog.predict_batch(embs)
                    names = [UNKNOWN_NAME] * len(boxes)
                    confs = [0.0] * len(boxes)
                    for k, i in enumerate(idx):
                        names[i] = pn[k]
                        confs[i] = pc[k]
                else:
                    names = [UNKNOWN_NAME] * len(boxes)
                    confs = [0.0] * len(boxes)
            else:
                if len(self.latest_names) == len(boxes):
                    names = self.latest_names[:]
                    confs = self.latest_confs[:]
                else:
                    names = [UNKNOWN_NAME] * len(boxes)
                    confs = [0.0] * len(boxes)

            # Behavior analyzer (per-face + whole-frame)
            try:
                fb = [tuple(map(int, b)) for b in boxes] if len(boxes) > 0 else None
                analysis = self.analyzer.analyze_frame(f, face_boxes=fb)
            except Exception:
                analysis = None
            # store last analysis for external queries
            self.last_analysis = analysis

            # Vẽ overlay
            disp = f.copy()
            for i, ((x1, y1, x2, y2), sc) in enumerate(zip(boxes, scores)):
                name = names[i] if i < len(names) else UNKNOWN_NAME
                conf = confs[i] if i < len(confs) else 0.0
                color = (0, 255, 0) if name != UNKNOWN_NAME else (0, 0, 255)
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    disp,
                    f"{name} {conf:.2f} | det {sc:.2f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

            if analysis is not None:
                disp = self.analyzer.draw_analysis_info(disp, analysis)

            # Cập nhật state & frame
            self.latest_boxes = boxes
            self.latest_scores = scores
            self.latest_names = names
            self.latest_confs = confs
            self.frame = disp

        # cleanup
        try:
            if self.cap:
                self.cap.release()
        except Exception:
            pass
        self.cap = None

    def get_status(self):
        """Return a dict summarizing the latest detections and analysis."""
        try:
            faces = []
            analysis = self.last_analysis
            for i, box in enumerate(self.latest_boxes):
                name = self.latest_names[i] if i < len(self.latest_names) else UNKNOWN_NAME
                conf = float(self.latest_confs[i]) if i < len(self.latest_confs) else 0.0
                score = float(self.latest_scores[i]) if i < len(self.latest_scores) else 0.0
                face_state = None
                if analysis and isinstance(analysis.get('face_states'), list) and i < len(analysis.get('face_states')):
                    face_state = analysis['face_states'][i]
                faces.append({
                    'index': i,
                    'name': name,
                    'name_conf': conf,
                    'det_conf': score,
                    'box': [int(v) for v in box],
                    'analysis': face_state,
                })
            return {'running': self.started, 'clients': getattr(self, 'client_count', 0), 'faces': faces}
        except Exception as e:
            return {'running': self.started, 'clients': getattr(self, 'client_count', 0), 'faces': [], 'error': str(e)}

    def read_jpeg(self):
        if self.frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", self.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        return buf.tobytes()

    def stop(self):
        with self.lock:
            self.started = False


_PIPE = _AIPipeline()


def _mjpeg_generator():
    """Generator tạo multipart/x-mixed-replace (MJPEG)."""
    # register client
    _PIPE.client_count = getattr(_PIPE, 'client_count', 0) + 1
    try:
        try:
            _PIPE.start()
        except Exception as e:
            # gửi lỗi ngay trong stream để bạn thấy nguyên nhân
            yield b"--frame\r\nContent-Type: text/plain\r\n\r\nPipeline error: " + str(e).encode() + b"\r\n"
            return

        boundary = b"--frame"
        while True:
            frame = _PIPE.read_jpeg()
            if frame is None:
                time.sleep(0.01)
                continue
            yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
    finally:
        # unregister client and stop pipeline if no clients remain
        try:
            _PIPE.client_count = max(0, getattr(_PIPE, 'client_count', 1) - 1)
            if getattr(_PIPE, 'client_count', 0) <= 0:
                # give a short grace period
                time.sleep(0.2)
                _PIPE.stop()
        except Exception:
            pass


def camera_stream(request):
    """
    Trả về MJPEG stream. Trang HTML dùng:
      <img src="{% url 'monitor:camera_stream' %}">
    """
    try:
        return StreamingHttpResponse(
            _mjpeg_generator(),
            content_type="multipart/x-mixed-replace; boundary=frame"
        )
    except Exception as e:
        return HttpResponseServerError(f"Stream error: {e}")


def camera_status(request):
    """Return latest pipeline status as JSON."""
    try:
        status = _PIPE.get_status()
        return JsonResponse({'ok': True, 'status': status})
    except Exception as e:
        return JsonResponse({'ok': False, 'error': str(e)}, status=500)


@csrf_exempt
def upload_faces_db(request):
    """POST endpoint to upload a faces DB (e.g., faces_db.npz). Field name: 'faces_db'."""
    if request.method != 'POST':
        return JsonResponse({'ok': False, 'error': 'POST required'}, status=405)

    upload = request.FILES.get('faces_db')
    if not upload:
        return JsonResponse({'ok': False, 'error': 'No file uploaded (field faces_db).'}, status=400)

    save_path = FACES_DB_PATH
    try:
        # save uploaded file
        with open(save_path, 'wb') as out:
            for chunk in upload.chunks():
                out.write(chunk)
    except Exception as e:
        return JsonResponse({'ok': False, 'error': f'Failed to save file: {e}'}, status=500)

    # try to load into runtime recognition engine if available
    try:
        if hasattr(_PIPE, 'recog') and _PIPE.recog is not None:
            _PIPE.recog.load_db(save_path)
        return JsonResponse({'ok': True, 'path': save_path})
    except Exception as e:
        return JsonResponse({'ok': False, 'error': f'Saved but failed to load into engine: {e}'}, status=500)


@csrf_exempt
def register_face(request):
    """Register a face from the current pipeline frame. POST params: index, student_id."""
    if request.method != 'POST':
        return JsonResponse({'ok': False, 'error': 'POST required'}, status=405)

    idx = request.POST.get('index')
    student_id = request.POST.get('student_id')
    if idx is None or student_id is None:
        return JsonResponse({'ok': False, 'error': 'index and student_id required'}, status=400)
    
    try:
        idx = int(idx)
        student_id = int(student_id)
    except Exception:
        return JsonResponse({'ok': False, 'error': 'invalid index or student_id'}, status=400)

    # Kiểm tra Student tồn tại
    try:
        student = Student.objects.get(student_id=student_id)
    except Student.DoesNotExist:
        return JsonResponse({'ok': False, 'error': 'student not found'}, status=404)

    # Tạo embedding_name từ student_id
    embedding_name = f"student_{student_id}"

    # access current frame and boxes under lock
    try:
        with _PIPE.lock:
            frame = _PIPE.frame
            boxes = list(getattr(_PIPE, 'latest_boxes', []))
            recog = getattr(_PIPE, 'recog', None)
            if frame is None:
                return JsonResponse({'ok': False, 'error': 'no frame available'}, status=400)
            if recog is None:
                return JsonResponse({'ok': False, 'error': 'recognition engine not initialized'}, status=500)
            if idx < 0 or idx >= len(boxes):
                return JsonResponse({'ok': False, 'error': 'index out of range'}, status=400)
            box = boxes[idx]
            # compute embedding for this box
            embs, valid = recog.embed_batch(frame, [box])
            if embs is None or len(embs) == 0:
                return JsonResponse({'ok': False, 'error': 'failed to embed face'}, status=500)
            emb = embs[0]
            
            # Crop ảnh khuôn mặt để lưu
            x1, y1, x2, y2 = [int(v) for v in box]
            face_crop = frame[y1:y2, x1:x2]
            
            # Thêm vào RecognitionEngine với student_id
            recog.add_face(embedding_name, emb, student_id=student_id)
            
            # persist DB
            try:
                recog.save_db(FACES_DB_PATH)
            except Exception as e:
                return JsonResponse({'ok': False, 'error': f'added but failed to save DB: {e}'}, status=500)
            
            # Lưu FaceEmbedding record trong DB
            try:
                # Xoá FaceEmbedding cũ nếu tồn tại (OneToOne chỉ cho phép 1)
                FaceEmbedding.objects.filter(student_id=student_id).delete()
                
                # Lưu ảnh tạm (trong folder media)
                import tempfile
                from django.core.files.base import ContentFile
                _, temp_path = tempfile.mkstemp(suffix='.jpg')
                ok, buf = cv2.imencode('.jpg', face_crop)
                if ok:
                    with open(temp_path, 'wb') as f:
                        f.write(buf.tobytes())
                    with open(temp_path, 'rb') as f:
                        face_data = ContentFile(f.read(), name=f'face_{student_id}.jpg')
                    os.remove(temp_path)
                else:
                    face_data = None
                
                # Tạo FaceEmbedding record
                FaceEmbedding.objects.create(
                    student_id=student_id,
                    embedding_name=embedding_name,
                    face_image=face_data
                )
            except Exception as e:
                # Nếu lưu DB record fail, vẫn coi là thành công (embedding đã lưu trong faces_db.npz)
                pass
                
    except Exception as e:
        return JsonResponse({'ok': False, 'error': str(e)}, status=500)

    return JsonResponse({'ok': True, 'student_id': student_id, 'name': student.name})


def get_students(request):
    """Return JSON list of students for dropdown/autocomplete."""
    try:
        students = Student.objects.all().values('student_id', 'name', 'class_name')
        return JsonResponse({'ok': True, 'students': list(students)})
    except Exception as e:
        return JsonResponse({'ok': False, 'error': str(e)}, status=500)
