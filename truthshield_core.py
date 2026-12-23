"""
truthshield_core.py
محرك الاستدلال والدمج المصحّح. ضعه في نفس مجلد النماذج وملف الواجهة.
الإصلاحات:
  1) تحديد فهرس فئة fake في V2 تلقائياً من metadata (كان الكود القديم يأخذ probs[1] = real).
  2) تطبيع umm بنفس mean/std الخاصة بالنموذج (ImageNet) بدل (x-0.5)/0.5.
  3) دمج بالـ logit بأوزان وعتبات مُعايَرة من calibration.json (تنتجها evaluate_models.py).
"""
import ast
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
UMM_PATH = HERE / "models" / "truthshield_umm_int8.onnx"
V2_PATH = HERE / "models" / "truthshield_v2.onnx"
CALIB_PATH = HERE / "config" / "calibration.json"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
UMM_FAKE_IDX = 0  # id2label: {0: 'artificial', 1: 'human'}


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def logit(p):
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def load_rgb(path):
    """قراءة صورة تدعم المسارات العربية على ويندوز."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"تعذر قراءة الصورة: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class TruthShieldEngine:
    def __init__(self, umm_path=UMM_PATH, v2_path=V2_PATH, calib_path=CALIB_PATH):
        for p in (umm_path, v2_path):
            if not Path(p).exists():
                raise FileNotFoundError(f"الملف غير موجود: {p}")
        prov = ["CPUExecutionProvider"]
        self.sess_umm = ort.InferenceSession(str(umm_path), providers=prov)
        self.sess_v2 = ort.InferenceSession(str(v2_path), providers=prov)
        self.umm_in = self.sess_umm.get_inputs()[0].name
        self.v2_in = self.sess_v2.get_inputs()[0].name
        self.v2_fake_idx = self._find_v2_fake_idx()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.calibrated = False
        self.w_umm, self.w_v2, self.bias = 0.5, 0.5, 0.0
        self.t_low, self.t_high = 0.35, 0.65
        self._load_calibration(calib_path)

    # ---------- إعداد ----------
    def _find_v2_fake_idx(self):
        meta = self.sess_v2.get_modelmeta().custom_metadata_map
        try:
            names = ast.literal_eval(meta["names"])
            for i, n in names.items():
                if str(n).lower().startswith("fake"):
                    return int(i)
        except Exception:
            pass
        print("تحذير: تعذر قراءة أسماء الفئات من V2، تم افتراض fake = 0")
        return 0

    def _load_calibration(self, path):
        path = Path(path)
        if not path.exists():
            print("تحذير: calibration.json غير موجود. الدمج غير معايَر؛ شغّل evaluate_models.py أولاً.")
            return
        c = json.loads(path.read_text(encoding="utf-8"))
        self.w_umm, self.w_v2, self.bias = c["w_umm"], c["w_v2"], c["bias"]
        self.t_low, self.t_high = c["t_low"], c["t_high"]
        self.calibrated = True

    # ---------- استدلال ----------
    def infer_umm(self, img_rgb):
        x = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        t = np.expand_dims(np.transpose(x, (2, 0, 1)), 0).astype(np.float32)
        logits = self.sess_umm.run(None, {self.umm_in: t})[0][0]
        return float(softmax(logits)[UMM_FAKE_IDX])

    def infer_v2(self, img_rgb):
        x = cv2.resize(img_rgb, (224, 224)).astype(np.float32) / 255.0
        t = np.expand_dims(np.transpose(x, (2, 0, 1)), 0).astype(np.float32)
        out = np.squeeze(self.sess_v2.run(None, {self.v2_in: t})[0])
        probs = out if (np.all(out >= 0) and 0.99 <= out.sum() <= 1.01) else softmax(out)
        return float(probs[self.v2_fake_idx])

    def crop_face(self, img_rgb):
        h, w = img_rgb.shape[:2]
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        if len(faces) == 0:
            return img_rgb, None
        x, y, fw, fh = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        px, py = int(fw * 0.15), int(fh * 0.15)
        face = img_rgb[max(0, y - py):min(h, y + fh + py), max(0, x - px):min(w, x + fw + px)]
        return face, (fw, fh)

    def score(self, img_rgb):
        face, box = self.crop_face(img_rgb)
        return self.infer_umm(img_rgb), self.infer_v2(face), face, box

    # ---------- دمج وقرار ----------
    def fuse(self, umm_fake, v2_fake):
        z = self.w_umm * logit(umm_fake) + self.w_v2 * logit(v2_fake) + self.bias
        return float(1.0 / (1.0 + np.exp(-z)))

    def decide(self, p_fake):
        if p_fake >= self.t_high:
            return "FAKE", "مزيفة أو مولدة بالذكاء الاصطناعي", "#ff4d4d", "مرتفع"
        if p_fake >= self.t_low:
            return "SUSPICIOUS", "مشبوهة / غير مؤكدة", "#ffaa00", "متوسط"
        return "REAL", "حقيقية / طبيعية", "#2ecc71", "منخفض"