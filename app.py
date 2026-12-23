import io
import time
from datetime import datetime
from pathlib import Path
from tkinter import (
    BOTH,
    END,
    LEFT,
    RIGHT,
    TOP,
    X,
    Y,
    Button,
    Frame,
    Label,
    Listbox,
    Scrollbar,
    StringVar,
    Text,
    Tk,
    Toplevel,
    filedialog,
    messagebox,
    ttk,
)

import cv2
import numpy as np
from PIL import Image, ImageTk

from truthshield_core import TruthShieldEngine

# ================= 1. تحميل المحرك (النموذجان + الدمج المعايَر) =================
load_start = time.perf_counter()
engine = TruthShieldEngine()
load_time_ms = (time.perf_counter() - load_start) * 1000

V2_W = V2_H = 224
face_cascade = engine.face_cascade
CALIB_NOTE = "معايَر" if engine.calibrated else "غير معايَر"


# ================= 2. التحليل الجنائي =================
def generate_heatmap_rgb(face_rgb, base_v2_fake, grid_size=8):
    """خريطة حساسية (Occlusion) لنموذج V2 فقط."""
    face_resized = cv2.resize(face_rgb, (V2_W, V2_H))
    heatmap = np.zeros((grid_size, grid_size), dtype=np.float32)
    step_h = max(1, V2_H // grid_size)
    step_w = max(1, V2_W // grid_size)

    for r in range(grid_size):
        for c in range(grid_size):
            occluded = face_resized.copy()
            occluded[r * step_h : (r + 1) * step_h, c * step_w : (c + 1) * step_w] = 128
            new_fake = engine.infer_v2(occluded)
            heatmap[r, c] = max(0.0, base_v2_fake - new_fake)

    max_impact = float(heatmap.max())
    heatmap_norm = np.clip(heatmap / max(max_impact, 0.15), 0.0, 1.0)
    heatmap_up = cv2.resize(heatmap_norm, (V2_W, V2_H), interpolation=cv2.INTER_CUBIC)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * heatmap_up), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(face_resized, 0.55, heatmap_rgb, 0.45, 0)
    return blended, max_impact


def generate_ela_rgb(img_rgb, quality=90):
    img_rgb = np.ascontiguousarray(img_rgb)
    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = np.array(Image.open(buf).convert("RGB"))

    diff = np.abs(img_rgb.astype(np.float32) - resaved.astype(np.float32))
    ela_mean = float(np.mean(diff))
    scale = 255.0 / max(float(np.max(diff)), 1.0)
    ela_vis = np.clip(diff * scale, 0, 255).astype(np.uint8)
    return ela_vis, ela_mean


def generate_fft_rgb(face_rgb):
    gray = cv2.cvtColor(cv2.resize(face_rgb, (V2_W, V2_H)), cv2.COLOR_RGB2GRAY)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = 20 * np.log(np.abs(fshift) + 1e-8)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    fft_bgr = cv2.applyColorMap(magnitude, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(fft_bgr, cv2.COLOR_BGR2RGB)


def apply_controlled_tamper(img_rgb, mode="cut_paste_box"):
    """تطبيق أنماط تلاعب قوية ومضبوطة لاختبار حساسية النظام"""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
    )

    if len(faces) > 0:
        x, y, fw, fh = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
    else:
        x, y, fw, fh = int(w * 0.25), int(h * 0.25), int(w * 0.5), int(h * 0.5)

    if mode == "cut_paste_box":
        sx1 = max(0, x + int(fw * 0.15))
        sy1 = max(0, y + int(fh * 0.20))
        sx2 = min(w, x + int(fw * 0.50))
        sy2 = min(h, y + int(fh * 0.55))
        patch = cv2.flip(out[sy1:sy2, sx1:sx2].copy(), 1)

        dx1 = max(0, x + int(fw * 0.45))
        dy1 = max(0, y + int(fh * 0.52))
        dx2 = min(w, dx1 + patch.shape[1])
        dy2 = min(h, dy1 + patch.shape[0])
        pw, ph = dx2 - dx1, dy2 - dy1
        if pw > 0 and ph > 0:
            out[dy1:dy2, dx1:dx2] = cv2.resize(patch, (pw, ph))

    elif mode == "color_shift":
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)
        roi = out[y1:y2, x1:x2].astype(np.float32)
        roi[:, :, 0] = np.clip(roi[:, :, 0] * 1.25 + 15, 0, 255)
        roi[:, :, 2] = np.clip(roi[:, :, 2] * 0.75, 0, 255)
        out[y1:y2, x1:x2] = roi.astype(np.uint8)

    elif mode == "strong_warp":
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)
        roi = out[y1:y2, x1:x2]
        if roi.size > 0:
            rw, rh = roi.shape[1], roi.shape[0]
            src_pts = np.float32([[0, 0], [rw - 1, 0], [0, rh - 1], [rw - 1, rh - 1]])
            dst_pts = np.float32(
                [
                    [rw * 0.08, rh * 0.05],
                    [rw * 0.92, 0],
                    [0, rh * 0.94],
                    [rw, rh * 0.88],
                ]
            )
            mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(roi, mat, (rw, rh), borderMode=cv2.BORDER_REFLECT)
            noise = np.random.normal(0, 14.0, warped.shape).astype(np.float32)
            out[y1:y2, x1:x2] = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(
                np.uint8
            )

    else:  # clone_patch
        src_x1 = max(0, x + int(fw * 0.15))
        src_y1 = max(0, y + int(fh * 0.45))
        src_x2 = min(w, x + int(fw * 0.45))
        src_y2 = min(h, y + int(fh * 0.75))
        patch = out[src_y1:src_y2, src_x1:src_x2]

        dst_cx = min(w - 1, x + int(fw * 0.62))
        dst_cy = min(h - 1, y + int(fh * 0.72))
        if patch.size > 0:
            mask = 255 * np.ones(patch.shape, dtype=patch.dtype)
            out = cv2.seamlessClone(patch, out, mask, (dst_cx, dst_cy), cv2.NORMAL_CLONE)

    return out


def analyze_rgb_array(img_rgb, source_name, source_path):
    t0 = time.perf_counter()
    orig_h, orig_w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
    )
    if len(faces) > 0:
        x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        pad_w, pad_h = int(w * 0.15), int(h * 0.15)
        face = img_rgb[
            max(0, y - pad_h) : min(orig_h, y + h + pad_h),
            max(0, x - pad_w) : min(orig_w, x + w + pad_w),
        ]
        face_status = f"تم اكتشاف وجه ({w}x{h} بكسل) مع هامش 15%"
    else:
        face = img_rgb
        face_status = "لم يُكتشف وجه واضح - تم فحص الصورة كاملة"

    face_resized = cv2.resize(face, (V2_W, V2_H))

    inf_t0 = time.perf_counter()
    prob_fake_umm = engine.infer_umm(img_rgb)
    prob_fake_v2 = engine.infer_v2(face_resized)
    prob_fake = engine.fuse(prob_fake_umm, prob_fake_v2)
    prob_real = 1.0 - prob_fake
    inf_ms = (time.perf_counter() - inf_t0) * 1000

    label, label_ar, color, risk = engine.decide(prob_fake)
    confidence = prob_fake * 100 if label != "REAL" else prob_real * 100

    heatmap_img, max_impact = generate_heatmap_rgb(face_resized, prob_fake_v2, grid_size=8)
    ela_img, ela_mean = generate_ela_rgb(face)  # على الوجه بحجمه الأصلي بدون تصغير
    fft_img = generate_fft_rgb(face_resized)
    total_ms = (time.perf_counter() - t0) * 1000

    return {
        "path": str(source_path),
        "name": source_name,
        "orig_size": f"{orig_w}x{orig_h} بكسل",
        "face_status": face_status,
        "label": label,
        "label_ar": label_ar,
        "confidence": confidence,
        "color": color,
        "risk": risk,
        "prob_fake_pct": prob_fake * 100,
        "prob_real_pct": prob_real * 100,
        "umm_fake_pct": prob_fake_umm * 100,
        "v2_fake_pct": prob_fake_v2 * 100,
        "max_heat_impact": max_impact * 100,
        "ela_mean": ela_mean,
        "inf_ms": inf_ms,
        "total_ms": total_ms,
        "orig_rgb": img_rgb,
        "face_rgb": face_resized,
        "heatmap_rgb": heatmap_img,
        "ela_rgb": ela_img,
        "fft_rgb": fft_img,
    }


def analyze_single_image(img_path):
    data = np.fromfile(img_path, dtype=np.uint8)
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"تعذر قراءة الصورة: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return analyze_rgb_array(img_rgb, Path(img_path).name, img_path)


def format_single_report(rec):
    return (
        "====================================================================\n"
        f"تقرير الفحص الجنائي للصورة: {rec['name']}\n"
        "====================================================================\n"
        f"- اسم الملف          : {rec['name']}\n"
        f"- مسار الملف         : {rec['path']}\n"
        f"- الأبعاد الأصلية    : {rec['orig_size']}\n"
        f"- حالة كشف الوجه     : {rec['face_status']}\n"
        "--------------------------------------------------------------------\n"
        f"- القرار النهائي     : {rec['label']} - {rec['label_ar']}\n"
        f"- درجة الخطورة المقدّرة : {rec['confidence']:.2f}%  (دمج {CALIB_NOTE})\n"
        f"- مستوى الخطورة      : {rec['risk']}\n"
        "--------------------------------------------------------------------\n"
        f"- نسبة التزييف (نموذج umm-maybe، وزن {engine.w_umm:.2f}) : {rec['umm_fake_pct']:.2f}%\n"
        f"- نسبة التزييف (نموذج V2، وزن {engine.w_v2:.2f})         : {rec['v2_fake_pct']:.2f}%\n"
        f"- النسبة المدمجة (تزييف / حقيقة)      : {rec['prob_fake_pct']:.2f}% / {rec['prob_real_pct']:.2f}%\n"
        "--------------------------------------------------------------------\n"
        f"- أعلى تأثير في خريطة الحساسية (V2)     : {rec['max_heat_impact']:.2f}%\n"
        f"- متوسط قيمة خطأ الضغط (ELA Mean)       : {rec['ela_mean']:.2f}\n"
        f"- زمن استدلال النموذجين / الزمن الكلي  : {rec['inf_ms']:.1f} ms / {rec['total_ms']:.0f} ms\n"
        "====================================================================\n"
    )


def compare_two_records(rec1, rec2):
    img1 = rec1["face_rgb"].astype(np.float32)
    img2 = cv2.resize(
        rec2["face_rgb"], (rec1["face_rgb"].shape[1], rec1["face_rgb"].shape[0])
    ).astype(np.float32)

    diff = np.abs(img1 - img2)
    diff_gray = np.mean(diff, axis=2)

    mean_diff = float(np.mean(diff_gray))
    similarity_pct = max(0.0, 100.0 - (mean_diff / 255.0) * 100.0)
    difference_pct = 100.0 - similarity_pct
    changed_mask = diff_gray > 18.0
    changed_pixels_pct = float(np.mean(changed_mask) * 100.0)

    h = diff_gray.shape[0]
    top_diff = float(np.mean(diff_gray[: h // 3, :]))
    mid_diff = float(np.mean(diff_gray[h // 3 : 2 * h // 3, :]))
    bot_diff = float(np.mean(diff_gray[2 * h // 3 :, :]))

    regions = {
        "الجزء العلوي (الجبهة والعيون)": top_diff,
        "الجزء الأوسط (الأنف والخدود)": mid_diff,
        "الجزء السفلي (الفم والابتسامة والذقن)": bot_diff,
    }
    most_changed_region = max(regions, key=regions.get)
    most_similar_region = min(regions, key=regions.get)

    norm_diff = cv2.normalize(diff_gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(norm_diff, cv2.COLORMAP_HOT)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    diff_overlay = cv2.addWeighted(img2.astype(np.uint8), 0.55, heat_rgb, 0.45, 0)

    report = (
        "====================================================================\n"
        "تقرير المقارنة الجنائية والتشابه بين الصورتين\n"
        "====================================================================\n"
        f"- الصورة الأولى (المرجع): {rec1['name']} | القرار: {rec1['label']} | التزييف: {rec1['prob_fake_pct']:.1f}%\n"
        f"- الصورة الثانية (المقارنة): {rec2['name']} | القرار: {rec2['label']} | التزييف: {rec2['prob_fake_pct']:.1f}%\n"
        "--------------------------------------------------------------------\n"
        f"- نسبة التشابه العام بين الوجهين        : {similarity_pct:.2f}%\n"
        f"- نسبة الاختلاف العام بين الوجهين       : {difference_pct:.2f}%\n"
        f"- نسبة البكسلات المتغيرة بوضوح         : {changed_pixels_pct:.2f}%\n"
        "--------------------------------------------------------------------\n"
        f"- المنطقة الأكثر تغيرا أو تعديلا       : {most_changed_region} (متوسط الاختلاف: {regions[most_changed_region]:.2f})\n"
        f"- المنطقة الأكثر تشابها وثباتا         : {most_similar_region} (متوسط الاختلاف: {regions[most_similar_region]:.2f})\n"
        "--------------------------------------------------------------------\n"
        "تفصيل شدة الاختلاف حسب مناطق الوجه:\n"
        f"  1. الجبهة والعيون        : {top_diff:.2f}\n"
        f"  2. الأنف والخدود         : {mid_diff:.2f}\n"
        f"  3. الفم والابتسامة والذقن: {bot_diff:.2f}\n"
        "====================================================================\n"
    )
    return diff_overlay, report


# ================= 3. واجهة لوحة التحكم التفاعلية =================
class TruthShieldDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("TruthShield AI - لوحة الفحص الجنائي التفاعلية")
        self.root.geometry("1280x820")
        self.root.configure(bg="#12161f")

        self.records = []
        self.current_idx = -1
        self.tk_images = []

        self._build_ui()

    def _build_ui(self):
        top_bar = Frame(self.root, bg="#1b2230", pady=10, padx=12)
        top_bar.pack(fill=X, side=TOP)

        Label(
            top_bar,
            text="TruthShield AI - لوحة الفحص والمقارنة الجنائية",
            bg="#1b2230",
            fg="#ffffff",
            font=("Segoe UI", 13, "bold"),
        ).pack(side=RIGHT, padx=10)

        Button(
            top_bar,
            text="+ إضافة صور للفحص",
            command=self.add_images,
            bg="#2563eb",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=5)

        Button(
            top_bar,
            text="تلاعب وفحص صورة",
            command=self.tamper_and_analyze_current,
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=5)

        Button(
            top_bar,
            text="مقارنة صورتين (كشف الفروقات)",
            command=self.open_compare_view,
            bg="#7c3aed",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=5)

        Button(
            top_bar,
            text="حفظ التقرير الشامل",
            command=self.export_all_reports,
            bg="#059669",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=5)

        Button(
            top_bar,
            text="مسح الكل",
            command=self.clear_all,
            bg="#dc2626",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=5)

        main_frame = Frame(self.root, bg="#12161f")
        main_frame.pack(fill=BOTH, expand=True, padx=10, pady=8)

        sidebar = Frame(main_frame, bg="#1b2230", width=260, padx=8, pady=8)
        sidebar.pack(side=RIGHT, fill=Y, padx=(8, 0))

        Label(
            sidebar,
            text="الصور المضافة (اضغط للعرض)",
            bg="#1b2230",
            fg="#cbd5e1",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e", pady=(0, 6))

        self.listbox = Listbox(
            sidebar,
            bg="#0f172a",
            fg="#f8fafc",
            selectbackground="#2563eb",
            font=("Segoe UI", 10),
            width=32,
            relief="flat",
            highlightthickness=0,
        )
        self.listbox.pack(fill=BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select_list)

        nav_frame = Frame(sidebar, bg="#1b2230", pady=8)
        nav_frame.pack(fill=X)
        Button(
            nav_frame,
            text="< السابق",
            command=self.prev_image,
            bg="#334155",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            width=11,
            relief="flat",
        ).pack(side=LEFT, padx=2)
        Button(
            nav_frame,
            text="التالي >",
            command=self.next_image,
            bg="#334155",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            width=11,
            relief="flat",
        ).pack(side=RIGHT, padx=2)

        content_frame = Frame(main_frame, bg="#12161f")
        content_frame.pack(side=LEFT, fill=BOTH, expand=True)

        self.verdict_var = StringVar(value="أضف صورة أو أكثر للبدء في الفحص الجنائي...")
        self.verdict_label = Label(
            content_frame,
            textvariable=self.verdict_var,
            bg="#1e293b",
            fg="#f8fafc",
            font=("Segoe UI", 11, "bold"),
            pady=10,
        )
        self.verdict_label.pack(fill=X, pady=(0, 8))

        self.panels_frame = Frame(content_frame, bg="#12161f")
        self.panels_frame.pack(fill=X, pady=(0, 8))

        self.panel_labels = []
        self.panel_titles = [
            "1. الوجه / الصورة المفحوصة",
            "2. خريطة حساسية V2 (Occlusion)",
            "3. تحليل مستوى الخطأ (ELA)",
            "4. طيف الترددات (FFT)",
        ]
        for title in self.panel_titles:
            box = Frame(self.panels_frame, bg="#1b2230", padx=6, pady=6)
            box.pack(side=LEFT, expand=True, fill=BOTH, padx=4)
            Label(
                box,
                text=title,
                bg="#1b2230",
                fg="#94a3b8",
                font=("Segoe UI", 9, "bold"),
            ).pack()
            lbl = Label(box, bg="#0f172a", width=220, height=220)
            lbl.pack(pady=4)
            self.panel_labels.append(lbl)

        report_frame = Frame(content_frame, bg="#1b2230", padx=10, pady=8)
        report_frame.pack(fill=BOTH, expand=True)

        Label(
            report_frame,
            text="التقرير الجنائي المفصل",
            bg="#1b2230",
            fg="#e2e8f0",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e", pady=(0, 4))

        scroll = Scrollbar(report_frame)
        scroll.pack(side=RIGHT, fill=Y)
        self.report_text = Text(
            report_frame,
            bg="#0f172a",
            fg="#f1f5f9",
            font=("Segoe UI", 10),
            yscrollcommand=scroll.set,
            relief="flat",
            padx=12,
            pady=10,
            wrap="word",
        )
        self.report_text.tag_configure("rtl", justify="right")
        self.report_text.pack(fill=BOTH, expand=True)
        scroll.config(command=self.report_text.yview)

        self.status_var = StringVar(
            value=(
                f"جاهز | زمن تحميل النموذجين: {load_time_ms:.0f} ms | "
                f"الدمج {CALIB_NOTE}: umm {engine.w_umm:.2f} + V2 {engine.w_v2:.2f}"
            )
        )
        Label(
            self.root,
            textvariable=self.status_var,
            bg="#0f172a",
            fg="#94a3b8",
            anchor="e",
            padx=10,
            pady=4,
            font=("Segoe UI", 9),
        ).pack(fill=X)

    def _set_report_text(self, text):
        self.report_text.delete("1.0", END)
        self.report_text.insert(END, text, "rtl")
        self.report_text.see("1.0")

    def _append_record(self, rec):
        self.records.append(rec)
        tag = (
            "[FAKE]"
            if rec["label"] == "FAKE"
            else ("[SUSP]" if rec["label"] == "SUSPICIOUS" else "[REAL]")
        )
        self.listbox.insert(END, f"{tag} {rec['name']}")
        self.current_idx = len(self.records) - 1
        self.listbox.selection_clear(0, END)
        self.listbox.selection_set(self.current_idx)
        self.show_record(self.current_idx)

    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="اختر صورة أو عدة صور للفحص",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not paths:
            return

        for i, path in enumerate(paths, start=1):
            self.status_var.set(f"جاري فحص الصورة {i}/{len(paths)}: {Path(path).name} ...")
            self.root.update()
            try:
                rec = analyze_single_image(path)
                self._append_record(rec)
            except Exception as e:
                messagebox.showerror("خطأ", f"تعذر فحص {path}:\n{e}")

        if self.records:
            self.status_var.set(f"تم فحص {len(self.records)} صورة بنجاح.")

    def tamper_and_analyze_current(self):
        if self.current_idx < 0 or not self.records:
            messagebox.showinfo(
                "تنبيه", "اختر صورة أولاً أو أضف صورة لإجراء التلاعب وفحصها."
            )
            return

        base_rec = self.records[self.current_idx]

        win = Toplevel(self.root)
        win.title("تلاعب وفحص صورة")
        win.geometry("440x220")
        win.configure(bg="#1b2230")

        Label(
            win,
            text=f"الصورة المحددة: {base_rec['name']}",
            bg="#1b2230",
            fg="#e2e8f0",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(14, 6))

        Label(
            win,
            text="اختر نوع التلاعب المراد تطبيقه ثم فحصه:",
            bg="#1b2230",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
        ).pack(pady=(2, 4))

        modes = {
            "قص ولصق رقعة معكوسة داخل الوجه (cut_paste_box)": "cut_paste_box",
            "تشويه هندسي وضجيج على الوجه (strong_warp)": "strong_warp",
            "تعديل ألوان وتباين قوي على الوجه (color_shift)": "color_shift",
            "لصق رقعة متجانسة داخل الوجه (clone_patch)": "clone_patch",
        }
        cb = ttk.Combobox(win, values=list(modes.keys()), state="readonly", width=48)
        cb.current(0)
        cb.pack(pady=4)

        def execute_tamper():
            mode_key = modes[cb.get()]
            win.destroy()
            self.status_var.set(f"جاري تطبيق التلاعب ({mode_key}) وفحص الصورة...")
            self.root.update()

            tampered_rgb = apply_controlled_tamper(base_rec["orig_rgb"], mode=mode_key)
            out_dir = Path("outputs/tamper")
            out_dir.mkdir(exist_ok=True)
            stem = Path(base_rec["name"]).stem
            out_file = out_dir / f"{stem}_tampered_{mode_key}.png"
            cv2.imencode(".png", cv2.cvtColor(tampered_rgb, cv2.COLOR_RGB2BGR))[1].tofile(
                str(out_file)
            )

            tampered_rec = analyze_rgb_array(
                tampered_rgb, out_file.name, out_file.resolve()
            )
            self._append_record(tampered_rec)

            delta_fake = tampered_rec["prob_fake_pct"] - base_rec["prob_fake_pct"]
            cmp_summary = (
                f"نتيجة تجربة التلاعب على الصورة: {base_rec['name']}\n"
                f"نوع التلاعب: {mode_key}\n"
                f"--------------------------------------------------------------------\n"
                f"- قبل التلاعب: {base_rec['label']} | تزييف: {base_rec['prob_fake_pct']:.2f}% "
                f"(umm: {base_rec['umm_fake_pct']:.1f}% | V2: {base_rec['v2_fake_pct']:.1f}%)\n"
                f"- بعد التلاعب: {tampered_rec['label']} | تزييف: {tampered_rec['prob_fake_pct']:.2f}% "
                f"(umm: {tampered_rec['umm_fake_pct']:.1f}% | V2: {tampered_rec['v2_fake_pct']:.1f}%)\n"
                f"- التغير في نسبة التزييف: {delta_fake:+.2f}%\n"
                f"- تم حفظ النسخة المعدلة في: {out_file.resolve()}\n"
                f"--------------------------------------------------------------------\n\n"
            )
            self._set_report_text(cmp_summary + format_single_report(tampered_rec))
            self.status_var.set(
                f"تم التلاعب والفحص: {base_rec['name']} ({base_rec['prob_fake_pct']:.1f}%) -> "
                f"{tampered_rec['name']} ({tampered_rec['prob_fake_pct']:.1f}%)"
            )

        Button(
            win,
            text="تطبيق التلاعب وفحص الآن",
            command=execute_tamper,
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=6,
            relief="flat",
        ).pack(pady=16)

    def on_select_list(self, _event):
        sel = self.listbox.curselection()
        if sel:
            self.current_idx = sel[0]
            self.show_record(self.current_idx)

    def prev_image(self):
        if not self.records:
            return
        self.current_idx = (self.current_idx - 1) % len(self.records)
        self.listbox.selection_clear(0, END)
        self.listbox.selection_set(self.current_idx)
        self.show_record(self.current_idx)

    def next_image(self):
        if not self.records:
            return
        self.current_idx = (self.current_idx + 1) % len(self.records)
        self.listbox.selection_clear(0, END)
        self.listbox.selection_set(self.current_idx)
        self.show_record(self.current_idx)

    def _set_panel_images(self, imgs_rgb):
        self.tk_images.clear()
        for lbl, arr in zip(self.panel_labels, imgs_rgb):
            pil_im = Image.fromarray(np.ascontiguousarray(arr)).resize(
                (220, 220), Image.Resampling.LANCZOS
            )
            tk_im = ImageTk.PhotoImage(pil_im)
            self.tk_images.append(tk_im)
            lbl.config(image=tk_im)

    def show_record(self, idx):
        rec = self.records[idx]
        self.verdict_var.set(
            f"[{idx+1}/{len(self.records)}] {rec['name']}  |  القرار: {rec['label']} ({rec['confidence']:.1f}%)  "
            f"|  umm: {rec['umm_fake_pct']:.1f}%  |  V2: {rec['v2_fake_pct']:.1f}%"
        )
        self.verdict_label.config(fg=rec["color"])

        self._set_panel_images(
            [rec["face_rgb"], rec["heatmap_rgb"], rec["ela_rgb"], rec["fft_rgb"]]
        )
        self._set_report_text(format_single_report(rec))

    def open_compare_view(self):
        if len(self.records) < 2:
            messagebox.showinfo("تنبيه", "أضف صورتين على الأقل أولاً لاستخدام وضع المقارنة.")
            return

        win = Toplevel(self.root)
        win.title("اختيار صورتين للمقارنة الجنائية")
        win.geometry("420x200")
        win.configure(bg="#1b2230")

        names = [f"{i+1}. {r['name']}" for i, r in enumerate(self.records)]
        Label(win, text="اختر الصورة الأولى (المرجع):", bg="#1b2230", fg="white").pack(
            pady=(12, 2)
        )
        cb1 = ttk.Combobox(win, values=names, state="readonly", width=45)
        cb1.current(0)
        cb1.pack()

        Label(win, text="اختر الصورة الثانية (للمقارنة):", bg="#1b2230", fg="white").pack(
            pady=(12, 2)
        )
        cb2 = ttk.Combobox(win, values=names, state="readonly", width=45)
        cb2.current(min(1, len(names) - 1))
        cb2.pack()

        def run_cmp():
            i1, i2 = cb1.current(), cb2.current()
            win.destroy()
            rec1, rec2 = self.records[i1], self.records[i2]
            diff_overlay, cmp_report = compare_two_records(rec1, rec2)

            self.verdict_var.set(f"مقارنة جنائية: {rec1['name']}  مقابل  {rec2['name']}")
            self.verdict_label.config(fg="#a78bfa")
            self._set_panel_images(
                [rec1["face_rgb"], rec2["face_rgb"], diff_overlay, rec2["ela_rgb"]]
            )
            self._set_report_text(cmp_report)

        Button(
            win,
            text="ابدأ المقارنة الآن",
            command=run_cmp,
            bg="#7c3aed",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=6,
            relief="flat",
        ).pack(pady=16)

    def export_all_reports(self):
        if not self.records:
            messagebox.showinfo("تنبيه", "لا توجد صور مفحوصة لحفظ تقريرها.")
            return

        out_path = Path(
            f"outputs/TruthShield_Full_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        lines = [
            "====================================================================",
            f"التقرير الجنائي الشامل - TruthShield AI ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
            f"عدد الصور المفحوصة: {len(self.records)}",
            "====================================================================\n",
        ]
        for idx, rec in enumerate(self.records, start=1):
            lines.append(f"الصورة رقم ({idx}):")
            lines.append(format_single_report(rec))

        out_path.write_text("\n".join(lines), encoding="utf-8")
        messagebox.showinfo("تم الحفظ", f"تم حفظ التقرير الشامل في:\n{out_path.resolve()}")

    def clear_all(self):
        self.records.clear()
        self.current_idx = -1
        self.listbox.delete(0, END)
        self.report_text.delete("1.0", END)
        self.verdict_var.set("تم مسح القائمة. أضف صوراً جديدة للبدء...")
        self.verdict_label.config(fg="#f8fafc")
        for lbl in self.panel_labels:
            lbl.config(image="")
        self.tk_images.clear()


if __name__ == "__main__":
    root = Tk()
    app = TruthShieldDashboard(root)
    root.mainloop()