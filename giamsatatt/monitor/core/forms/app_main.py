# app_main.py
import os, time, threading, cv2, torch, numpy as np, tkinter as tk, textwrap
from tkinter import messagebox, simpledialog, filedialog
from tkinter import ttk
from PIL import Image, ImageTk
from ultralytics import YOLO

from giamsatatt.monitor.core.recognition.engine import RecognitionEngine, UNKNOWN_NAME, iou_xyxy
from camera_mode import CameraApp
from giamsatatt.monitor.core.behavior.behavior_analyzer import BieuCamAnalyzer

# ===== CẤU HÌNH =====
MODEL_PATH      = "../yolov8s-face-lindevs.pt"   # có thể thay yolov8n-face...
VIDEO_PATH      = "../Input_video/nhom4_video.mp4"
VIEW_W, VIEW_H  = 640, 480
CONF_THRES      = 0.45
TARGET_FPS      = 30.0

RECOG_ENABLED   = True
RECOG_THRES     = 0.60
RECOG_EVERY_N   = 1
FACE_MARGIN     = 0.15
DB_PATH_DEFAULT = "faces_db.npz"
LOOP_VIDEO      = False

OUT_VIDEO_DEFAULT = "nhom4_video_output.mp4"
# =====================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 Face Detection + Recognition (Video mode)")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # layout: left = video, right = info panel
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(padx=8, pady=8)

        self.left_panel = tk.Label(self.main_frame)
        self.left_panel.pack(side="left")
        self.left_panel.bind("<Button-1>", self.on_click_face)

        # Table (Treeview) on the right to show per-face states and alerts (outside video)
        self.info_frame = tk.Frame(self.main_frame)
        self.info_frame.pack(side="right", padx=(8,0), fill="y")

        cols = ("No","Name","Eyes","Mouth","Head","Behavior","Alerts")
        self.info_tree = ttk.Treeview(self.info_frame, columns=cols, show='headings', height=24)
        col_w = [40, 160, 120, 120, 140, 160, 340]
        for c, w in zip(cols, col_w):
            self.info_tree.heading(c, text=c)
            self.info_tree.column(c, width=w, anchor='w')

        self.info_vscroll = tk.Scrollbar(self.info_frame, orient='vertical', command=self.info_tree.yview)
        self.info_tree.configure(yscrollcommand=self.info_vscroll.set)
        self.info_vscroll.pack(side='right', fill='y')
        self.info_tree.pack(side='left', fill='both')
        # stable alternating row colors and an alert foreground tag
        try:
            # alternating backgrounds: row 1,3,5 -> light green; row 2,4,6 -> white
            # Note: row_even is used for i%2==0 (i==0 -> first row) so it becomes the green rows
            self.info_tree.tag_configure('row_even', background='#e8f7e8', foreground='#000000')
            self.info_tree.tag_configure('row_odd', background='#FFFFFF', foreground='#000000')
            # highlight alerts with a dark red foreground only (do not change background)
            self.info_tree.tag_configure('has_alert', foreground='#8B0000')
            # continuation rows (for wrapped alerts) use a slightly dimmer foreground
            self.info_tree.tag_configure('continuation', foreground='#333333')
        except Exception:
            pass

        btnf = tk.Frame(root); btnf.pack(pady=4)
        self.btn = tk.Button(btnf, text="Phát video", command=self.toggle); self.btn.pack(side="left", padx=5)
        tk.Button(btnf, text="Ghi video", command=self.toggle_record).pack(side="left", padx=5)
        tk.Button(btnf, text="Đăng ký khuôn mặt", command=self.enroll_one).pack(side="left", padx=5)
        tk.Button(btnf, text="Lưu DB", command=self.save_db).pack(side="left", padx=5)
        tk.Button(btnf, text="Tải DB", command=self.load_db).pack(side="left", padx=5)
        tk.Button(btnf, text="Xóa DB", command=self.clear_db).pack(side="left", padx=5)
        tk.Button(btnf, text="Mở Webcam (cửa sổ mới)", command=self.open_webcam_window).pack(side="left", padx=5)
        tk.Button(btnf, text="Thoát", command=self.on_close).pack(side="left", padx=5)

        self.status = tk.Label(root, text="Trạng thái: Sẵn sàng", anchor="w")
        self.status.pack(fill="x", padx=8, pady=(0,8))

        self.cap = None; self.running = False; self.period = 1.0/TARGET_FPS
        self.frame_lock = threading.Lock(); self.latest_frame = None
        self.det_lock = threading.Lock(); self.last_boxes=[]; self.last_scores=[]
        self.id_lock  = threading.Lock(); self.last_names=[]; self.last_confs=[]
        self.frame_count = 0

        self.force_recog_frames = 0; self.sticky = None; self.enrolling = False

        self.writer=None; self.recording=False; self.out_fps=TARGET_FPS; self.out_path=OUT_VIDEO_DEFAULT

        self.model = self.load_model(MODEL_PATH)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.recog = RecognitionEngine(self.device, recog_thres=RECOG_THRES, face_margin=FACE_MARGIN)
        self.analyzer = BieuCamAnalyzer()
        self.last_analysis = None
        self.cam_window = None

        self.root.after(16, self.gui_loop)

    def set_status(self, t): self.status.config(text=f"Trạng thái: {t}")

    def load_model(self, path):
        if not os.path.exists(path):
            messagebox.showerror("Lỗi", f"Không tìm thấy model: {path}"); self.root.destroy()
        m = YOLO(path)
        if torch.cuda.is_available():
            m.to("cuda"); self.set_status("Model GPU")
        else: self.set_status("Model CPU")
        try: m.fuse()
        except: pass
        return m

    # Control
    def toggle(self):
        if self.running: self.stop()
        else: self.start()

    def start(self):
        if not os.path.exists(VIDEO_PATH):
            messagebox.showerror("Lỗi", f"Không tìm thấy video: {VIDEO_PATH}"); return
        self.cap = cv2.VideoCapture(VIDEO_PATH)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi", "Không mở được video."); return

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 1e-3:
            self.period = 1.0 / fps; self.out_fps = fps
            self.set_status(f"Đang phát: {VIDEO_PATH} ({fps:.1f} FPS)")
        else:
            self.period = 1.0 / TARGET_FPS; self.out_fps = TARGET_FPS
            self.set_status(f"Đang phát: {VIDEO_PATH} (dùng {TARGET_FPS:.1f} FPS)")

        self.running = True; self.btn.config(text="Dừng")
        threading.Thread(target=self.capture_thread, daemon=True).start()
        threading.Thread(target=self.infer_thread, daemon=True).start()

    def stop(self):
        self.running = False; self.btn.config(text="Phát video"); self.set_status("Đã dừng")
        if self.cap: self.cap.release(); self.cap = None
        self._close_writer(); self.recording=False

    # Threads
    def capture_thread(self):
        while self.running and self.cap:
            t0 = time.time()
            ok, f = self.cap.read()
            if not ok:
                if LOOP_VIDEO and self.cap: self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                else: self.stop(); break
            f = cv2.resize(f, (VIEW_W, VIEW_H))
            with self.frame_lock: self.latest_frame = f.copy()
            dt = time.time()-t0
            if dt < self.period: time.sleep(self.period-dt)

    def infer_thread(self):
        while self.running:
            with self.frame_lock:
                frame = self.latest_frame.copy() if self.latest_frame is not None else None
            if frame is None:
                time.sleep(0.005); continue

            self.frame_count += 1
            res = self.model(frame, conf=CONF_THRES, verbose=False)[0]
            boxes  = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes else np.zeros((0,4), dtype=int)
            scores = res.boxes.conf.cpu().numpy().tolist()    if res.boxes else []

            names, confs = [], []
            force_now = self.force_recog_frames > 0
            if RECOG_ENABLED and len(boxes)>0 and (force_now or (self.frame_count % RECOG_EVERY_N == 0)):
                embs, idx = self.recog.embed_batch(frame, boxes)
                if embs is not None:
                    pn, pc = self.recog.predict_batch(embs)
                    names=[UNKNOWN_NAME]*len(boxes); confs=[0.0]*len(boxes)
                    for k,i in enumerate(idx): names[i]=pn[k]; confs[i]=pc[k]
                else:
                    names=[UNKNOWN_NAME]*len(boxes); confs=[0.0]*len(boxes)
            else:
                with self.id_lock:
                    if len(self.last_names)==len(boxes):
                        names=self.last_names[:]; confs=self.last_confs[:]
                    else:
                        names=[UNKNOWN_NAME]*len(boxes); confs=[0.0]*len(boxes)

            if self.force_recog_frames>0: self.force_recog_frames-=1

            if self.sticky is not None and len(boxes)>0 and self.sticky.get('ttl',0)>0:
                sbox=self.sticky['box']; sname=self.sticky['name']
                best_i,best_iou=-1,0.0
                for i,b in enumerate(boxes):
                    iou=iou_xyxy(tuple(b), tuple(sbox))
                    if iou>best_iou: best_i,best_iou=i,iou
                if best_i>=0 and best_iou>=0.3:
                    names[best_i]=sname; confs[best_i]=1.0; self.sticky['ttl']-=1

            with self.det_lock:
                self.last_boxes=boxes; self.last_scores=scores
            with self.id_lock:
                self.last_names=names; self.last_confs=confs

            # chạy analyzer B cho từng frame (pass face boxes so analyzer can run per-face crops)
            try:
                fb = [tuple(map(int, b)) for b in boxes] if len(boxes) > 0 else None
                self.last_analysis = self.analyzer.analyze_frame(frame, face_boxes=fb)
            except Exception:
                try:
                    self.last_analysis = self.analyzer.analyze_frame(frame)
                except Exception:
                    self.last_analysis = None

    
    # GUI loop
    def gui_loop(self):
        frame=None
        with self.frame_lock:
            if self.latest_frame is not None: frame=self.latest_frame.copy()
        if frame is not None:
            with self.det_lock, self.id_lock:
                boxes=list(self.last_boxes); scores=list(self.last_scores)
                names=list(self.last_names); confs=list(self.last_confs)

            for i, ((x1,y1,x2,y2), detc) in enumerate(zip(boxes, scores)):
                name = names[i] if i < len(names) else UNKNOWN_NAME
                simc = confs[i] if i < len(confs) else 0.0
                color=(0,255,0) if name!=UNKNOWN_NAME else (0,0,255)
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame, f"{name} {simc:.2f} | det {detc:.2f}",
                            (x1, max(20,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # per-face info is displayed in the external info_panel (Tk Text). Do not draw it on frame.

            # overlay analyzer (legacy whole-frame info)
            if self.last_analysis is not None:
                frame = self.analyzer.draw_analysis_info(frame, self.last_analysis)

            if self.recording and self.writer is not None:
                self.writer.write(frame)

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(Image.fromarray(img))
            self.left_panel.imgtk = imgtk; self.left_panel.config(image=imgtk)

            # update external info panel (per-face states, behaviors, alerts, stats)
            try:
                analysis = self.last_analysis if self.last_analysis is not None else {}
                face_states = analysis.get('face_states', []) if isinstance(analysis, dict) else []
                behs = analysis.get('behaviors', []) if isinstance(analysis, dict) else []
                alerts = analysis.get('alerts', []) if isinstance(analysis, dict) else []
                stats = analysis.get('statistics', {}) if isinstance(analysis, dict) else {}

                # build a fixed-width table with per-face alerts inline
                lines = []
                lines.append("Detected faces:")
                # table columns: No., Name, Eyes, Mouth, Head, Behavior, Alerts
                col_w = [4, 16, 14, 14, 16, 18, 36]
                headers = ["No.", "Name", "Eyes", "Mouth", "Head", "Behavior", "Alerts"]
                header = "".join(h.ljust(w) for h, w in zip(headers, col_w))
                sep = "-" * (sum(col_w))
                lines.append(header)
                lines.append(sep)

                for i, name in enumerate(names):
                    fs = face_states[i] if i < len(face_states) else None
                    # prefer behavior attached to face_state (fs['behavior']) else fall back to behs
                    beh = None
                    if fs and 'behavior' in fs and fs['behavior'] is not None:
                        beh = fs['behavior']
                    elif i < len(behs):
                        beh = behs[i]
                    beh_label = beh.get('label', '') if beh else ''
                    conf = beh.get('conf', 0.0) if beh else 0.0

                    eye_txt = "NO_FACE"; mouth_txt = "NO_FACE"; head_txt = ""
                    alerts_txt = ""
                    if fs:
                        eye_txt = fs.get('eye_state', ("NO_FACE", 0))[0]
                        mouth_txt = fs.get('mouth_state', ("NO_FACE", 0))[0]
                        head_states = fs.get('head_orientation', {}).get('states', [])
                        head_txt = ",".join(head_states) if head_states else 'HEAD_STRAIGHT'
                        alerts_for_face = fs.get('alerts', []) if fs.get('alerts') is not None else []
                        alerts_txt = ", ".join(alerts_for_face)

                    beh_txt = f"{beh_label} {conf:.2f}" if beh_label else ""

                    row = (
                        str(i+1).ljust(col_w[0]) +
                        name.ljust(col_w[1]) +
                        eye_txt.ljust(col_w[2]) +
                        mouth_txt.ljust(col_w[3]) +
                        head_txt.ljust(col_w[4]) +
                        beh_txt.ljust(col_w[5]) +
                        alerts_txt.ljust(col_w[6])
                    )
                    lines.append(row)

                # summary statistics below the table
                lines.append("")
                lines.append("Statistics:")
                lines.append(f"Session: {stats.get('session_time',0)/60:.1f} min")
                lines.append(f"Sleeping: {stats.get('sleeping_count',0)}")
                lines.append(f"Drowsy: {stats.get('drowsy_count',0)}")
                lines.append(f"Yawns: {stats.get('yawn_count',0)}")

                # populate Treeview table with per-face rows
                try:
                    # clear existing rows
                    for item in self.info_tree.get_children():
                        self.info_tree.delete(item)

                    # insert rows for each detected face
                    for i, name in enumerate(names):
                        fs = face_states[i] if i < len(face_states) else None
                        # prefer behavior attached to face_state
                        beh_list = []
                        if fs and 'behaviors' in fs and fs['behaviors']:
                            beh_list = fs['behaviors']
                        elif fs and 'behavior' in fs and fs['behavior'] is not None:
                            beh_list = [fs['behavior']]
                        elif i < len(behs) and behs[i] is not None:
                            beh_list = [behs[i]]
                        try:
                            beh_label = ", ".join(f"{b.get('label','')} {b.get('conf',0.0):.2f}" for b in beh_list) if beh_list else ''
                        except Exception:
                            beh_label = ''

                        eye_txt = "NO_FACE"; mouth_txt = "NO_FACE"; head_txt = ""; alerts_txt = ""
                        if fs:
                            eye_txt = fs.get('eye_state', ("NO_FACE", 0))[0]
                            mouth_txt = fs.get('mouth_state', ("NO_FACE", 0))[0]
                            head_states = fs.get('head_orientation', {}).get('states', [])
                            head_txt = ",".join(head_states) if head_states else 'HEAD_STRAIGHT'
                            alerts_for_face = fs.get('alerts', []) if fs.get('alerts') is not None else []
                            alerts_txt = ", ".join(alerts_for_face)

                        beh_txt = beh_label

                        # determine row tag for alternating color
                        row_tag = 'row_even' if (i % 2) == 0 else 'row_odd'

                        # if alerts too long, wrap on word boundaries and insert continuation rows
                        # MAX_ALERT_COL_CHARS controls approximate characters per Alerts column line
                        MAX_ALERT_COL_CHARS = 80
                        alert_chunks = []
                        if alerts_txt:
                            # use textwrap to wrap the whole alerts string on word boundaries
                            # this preserves whole alert phrases and avoids cutting words in half
                            try:
                                wrapped = textwrap.wrap(alerts_txt, width=MAX_ALERT_COL_CHARS)
                                alert_chunks = wrapped if wrapped else [alerts_txt]
                            except Exception:
                                # fallback to simple comma-based splitting
                                parts = [p.strip() for p in alerts_txt.split(',') if p.strip()]
                                cur = ''
                                for p in parts:
                                    if not cur:
                                        cur = p
                                    elif len(cur) + 2 + len(p) <= MAX_ALERT_COL_CHARS:
                                        cur = cur + ', ' + p
                                    else:
                                        alert_chunks.append(cur)
                                        cur = p
                                if cur:
                                    alert_chunks.append(cur)
                        else:
                            alert_chunks = []

                        # insert main row (first chunk shown in Alerts column)
                        first_alert = alert_chunks[0] if alert_chunks else ''
                        values = (str(i+1), name, eye_txt, mouth_txt, head_txt, beh_txt, first_alert)
                        tags = [row_tag]
                        if first_alert:
                            tags.append('has_alert')
                        self.info_tree.insert('', 'end', values=values, tags=tuple(tags))

                        # insert continuation rows for remaining alert chunks
                        for ac in alert_chunks[1:]:
                            cont_vals = ('', '', '', '', '', '', ac)
                            cont_tags = [row_tag, 'continuation']
                            # keep alert foreground if present
                            cont_tags.append('has_alert')
                            self.info_tree.insert('', 'end', values=cont_vals, tags=tuple(cont_tags))
                except Exception:
                    pass
            except Exception:
                pass

        self.root.after(16, self.gui_loop)

    # Enroll (click chọn bbox)
    def enroll_one(self):
        with self.det_lock:
            if len(self.last_boxes)==0:
                messagebox.showwarning("Thông báo","Chưa thấy khuôn mặt nào."); return
        self.enrolling=True; self.set_status("CLICK vào khuôn mặt để đăng ký...")

    def on_click_face(self, event):
        if not self.enrolling: return
        x,y=int(event.x),int(event.y)
        with self.det_lock, self.frame_lock:
            boxes=list(self.last_boxes)
            frame=self.latest_frame.copy() if self.latest_frame is not None else None
        if frame is None or len(boxes)==0:
            self.set_status("Chưa có frame/không có mặt."); self.enrolling=False; return
        chosen, area=-1, -1
        for i,(x1,y1,x2,y2) in enumerate(boxes):
            if x1<=x<=x2 and y1<=y<=y2:
                a=(x2-x1)*(y2-y1)
                if a>area: area=a; chosen=i
        if chosen<0:
            self.set_status("Không trúng khuôn mặt nào."); return
        box=boxes[chosen]
        name=simpledialog.askstring("Đăng ký","Nhập tên:", parent=self.root)
        if not name: self.set_status("Hủy đăng ký."); self.enrolling=False; return
        emb, idx = self.recog.embed_batch(frame, np.array([box]))
        if emb is None:
            messagebox.showerror("Lỗi","Không trích xuất embedding."); self.enrolling=False; return
        self.recog.add_face(name, emb[0])
        self.sticky={'box':box,'name':name,'ttl':30}; self.force_recog_frames=20
        self.set_status(f"Đăng ký: {name} (gallery={len(self.recog.names)})")
        self.enrolling=False

    # DB ops
    def save_db(self):
        if self.recog.embs is None or len(self.recog.names)==0:
            messagebox.showwarning("Thông báo","DB rỗng."); return
        path=filedialog.asksaveasfilename(defaultextension=".npz", initialfile=DB_PATH_DEFAULT,
                                          filetypes=[("NPZ","*.npz")])
        if not path: return
        try: self.recog.save_db(path); self.set_status(f"Đã lưu DB: {os.path.basename(path)}")
        except Exception as e: messagebox.showerror("Lỗi", str(e))

    def load_db(self):
        path=filedialog.askopenfilename(defaultextension=".npz", initialfile=DB_PATH_DEFAULT,
                                        filetypes=[("NPZ","*.npz")])
        if not path: return
        try: self.recog.load_db(path); self.set_status(f"Đã tải DB: {os.path.basename(path)} (N={len(self.recog.names)})")
        except Exception as e: messagebox.showerror("Lỗi", str(e))

    def clear_db(self):
        self.recog.embs=None; self.recog.names=[]
        self.set_status("Đã xóa DB trong bộ nhớ.")

    # Recording
    def _open_writer(self, path, fps):
        fourcc=cv2.VideoWriter_fourcc(*'mp4v')
        self.writer=cv2.VideoWriter(path, fourcc, float(fps), (VIEW_W, VIEW_H))
        if not self.writer.isOpened():
            self.writer.release(); self.writer=None
            raise RuntimeError("Không mở được VideoWriter.")

    def _close_writer(self):
        if self.writer is not None:
            try: self.writer.release()
            except: pass
            self.writer=None

    def toggle_record(self):
        if not self.recording:
            path=filedialog.asksaveasfilename(defaultextension=".mp4", initialfile=self.out_path,
                                              filetypes=[("MP4","*.mp4"),("AVI","*.avi"),("All","*.*")])
            if not path: return
            self.out_path=path
            try: self._open_writer(self.out_path, self.out_fps)
            except Exception as e: messagebox.showerror("Lỗi", str(e)); return
            self.recording=True; self.set_status(f"ĐANG GHI: {self.out_path}")
        else:
            self._close_writer(); self.recording=False
            self.set_status(f"Đã dừng ghi. Lưu tại: {self.out_path}")

    def open_webcam_window(self):
        # Open webcam in a new Toplevel window (CameraApp).
        try:
            # If window already exists and not destroyed, focus it
            if self.cam_window is not None and getattr(self.cam_window, 'winfo_exists', lambda: False)():
                try:
                    self.cam_window.focus()
                    return
                except Exception:
                    pass

            # create new CameraApp window; pass the recognition engine so DB/shared state is consistent
            self.cam_window = CameraApp(self.root, self.recog, model_path=MODEL_PATH)
            # ensure we clean up the reference when window is closed
            def _on_cam_close():
                try:
                    if hasattr(self.cam_window, 'stop'):
                        try: self.cam_window.stop()
                        except Exception: pass
                    try: self.cam_window.destroy()
                    except Exception: pass
                finally:
                    self.cam_window = None

            try:
                self.cam_window.protocol("WM_DELETE_WINDOW", _on_cam_close)
            except Exception:
                # protocol may fail on some platforms; fallback is fine
                pass
            self.cam_window.focus()
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không mở được cửa sổ Webcam:\n{e}")

    def on_close(self):
        self.stop()
        try:
            # close main Tk window
            if hasattr(self, 'root') and self.root is not None:
                self.root.destroy()
        except Exception:
            pass


if __name__ == "__main__":
    # Small runner so this module can be executed directly for debugging
    root = tk.Tk()
    app = App(root)
    # Start Tk mainloop (blocks until window closed)
    root.mainloop()
