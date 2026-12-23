import base64
import csv
import html
import io
import time
import webbrowser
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

FEEDBACK_ROOT = Path("feedback_data")
REPORTS_DIR = Path("outputs/reports")
RLM = "\u200f"  # Right-to-Left Mark لضبط محاذاة العربي والأرقام في Tkinter


def to_ar_digits(value):
    """تحويل الأرقام الإنجليزية إلى أرقام عربية هندية للعرض التقريري."""
    trans = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")
    return str(value).translate(trans)


def rgb_to_base64_png(img_rgb, size=(240, 240)):
    pil_im = Image.fromarray(np.ascontiguousarray(img_rgb))
    if size is not None:
        pil_im = pil_im.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def save_feedback_sample(rec, target_label, source_mode="auto"):
    """
    حفظ الصورة المصنفة في مجلدات التعلم المستمر (Active Learning):
    - auto: أرشفة تلقائية حسب قرار النظام
    - verified: تأكيد/تصحيح بشري جاهز لتدريب النسخة القادمة (EXP-002)
    """
    label_folder = target_label.lower()  # real / fake / suspicious
    sub_root = FEEDBACK_ROOT / ("verified" if source_mode == "verified" else "auto_archive")
    out_dir = sub_root / label_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    stem = Path(rec["name"]).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:40]
    out_img_path = out_dir / f"{safe_stem}_{ts}.jpg"

    bgr = cv2.cvtColor(rec["orig_rgb"], cv2.COLOR_RGB2BGR)
    cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(str(out_img_path))

    log_file = FEEDBACK_ROOT / "feedback_log.csv"
    write_header = not log_file.exists()
    with open(log_file, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp",
                    "mode",
                    "original_name",
                    "saved_path",
                    "model_label",
                    "final_label",
                    "umm_fake_pct",
                    "v2_fake_pct",
                    "fused_fake_pct",
                    "ela_mean",
                ]
            )
        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                source_mode,
                rec["name"],
                str(out_img_path),
                rec["label"],
                target_label.upper(),
                f"{rec['umm_fake_pct']:.2f}",
                f"{rec['v2_fake_pct']:.2f}",
                f"{rec['prob_fake_pct']:.2f}",
                f"{rec['ela_mean']:.2f}",
            ]
        )
    return out_img_path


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
        face_status = f"تم اكتشاف وجه بأبعاد ({to_ar_digits(w)} × {to_ar_digits(h)} بكسل) مع هامش ١٥٪"
    else:
        face = img_rgb
        face_status = "لم يُكتشف وجه واضح، وتم فحص الصورة كاملة"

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
    ela_img, ela_mean = generate_ela_rgb(face)
    fft_img = generate_fft_rgb(face_resized)
    total_ms = (time.perf_counter() - t0) * 1000

    rec = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "path": str(source_path),
        "name": source_name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "orig_size": f"{to_ar_digits(orig_w)} × {to_ar_digits(orig_h)} بكسل",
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
        "verified_label": None,
    }
    return rec


def analyze_single_image(img_path):
    data = np.fromfile(img_path, dtype=np.uint8)
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"تعذر قراءة الصورة: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return analyze_rgb_array(img_rgb, Path(img_path).name, img_path)


# ================= 3. صياغة التقرير الجنائي الذكي + التقرير المصور HTML =================
def build_ai_interpretation(rec):
    """توليد قراءة جنائية ذكية مفهومة للمستخدم النهائي."""
    if rec["label"] == "FAKE":
        summary = (
            "أظهرت الفحوصات مؤشرات قوية على أن هذه الصورة مولّدة بالذكاء الاصطناعي أو خضعت لتعديل رقمي مؤثر، "
            "حيث تجاوزت نسبة التزييف عتبة القرار المعتمدة."
        )
        recommendation = "عدم اعتماد الصورة كدليل موثوق دون التحقق من مصدرها الأصلي، ومراجعة المناطق المضيئة في لوحة ELA وخريطة الحساسية."
    elif rec["label"] == "SUSPICIOUS":
        summary = (
            "تقع الصورة في المنطقة الرمادية (مشتبه بها)؛ قد تكون صورة حقيقية خضعت لضغط شديد أو فلاتر تحسين، "
            "أو صورة معدّلة جزئياً."
        )
        recommendation = "يُنصح بالفحص البصري اليدوي لخريطة ELA وطيف الترددات FFT وطلب النسخة الأصلية غير المضغوطة."
    else:
        summary = (
            "تُظهر الصورة خصائص بصرية طبيعية متوافقة مع التصوير الفوتوغرافي الحقيقي، "
            "ولم يرصد المحرك الرئيسي بصمات توليد اصطناعي تتجاوز عتبة الاشتباه."
        )
        recommendation = "الصورة مرجّحة بأنها حقيقية ويمكن التعامل معها بدرجة موثوقية عالية."

    if rec["ela_mean"] < 3.0:
        ela_note = "تجانس طبيعي في مستوى ضغط الصورة (لا توجد فروقات ضغط حادة ظاهرة)."
    elif rec["ela_mean"] < 8.0:
        ela_note = "تفاوت متوسط في مستوى الضغط؛ قد ينتج عن إعادة الحفظ أو تعديل خفيف."
    else:
        ela_note = "تفاوت مرتفع في مستوى الخطأ؛ مؤشر يستدعي فحص المناطق الساطعة لاحتمال وجود قصّ أو لصق."

    if rec["max_heat_impact"] < 5.0:
        heat_note = "تأثير موضعي منخفض في خريطة الحساسية البصرية."
    else:
        heat_note = "تركّز واضح في خريطة الحساسية البصرية على مناطق محددة من الوجه."

    return summary, ela_note, heat_note, recommendation


def format_single_report(rec):
    summary, ela_note, heat_note, recommendation = build_ai_interpretation(rec)

    verdict_ar_badge = {
        "REAL": "حقيقية (أصلية)",
        "SUSPICIOUS": "مشتبه بها (تحتاج مراجعة)",
        "FAKE": "مزيفة / مولّدة بالذكاء الاصطناعي",
    }.get(rec["label"], rec["label_ar"])

    lines = [
        "══════════════════════════════════════════════════════════════",
        "🛡️ تقرير الفحص الجنائي الذكي — درع الحقيقة (TruthShield AI)",
        "══════════════════════════════════════════════════════════════",
        "",
        "١) الملخص التنفيذي والقرار النهائي:",
        f"• الحكم النهائي: {verdict_ar_badge}",
        f"• درجة الثقة في القرار: {to_ar_digits(format(rec['confidence'], '.2f'))}٪",
        f"• مستوى الخطورة: {rec['risk']}",
        f"• القراءة الذكية: {summary}",
        "",
        "٢) بيانات الصورة المفحوصة:",
        f"• اسم الملف: {rec['name']}",
        f"• الأبعاد الأصلية: {rec['orig_size']}",
        f"• حالة كشف الوجه: {rec['face_status']}",
        f"• وقت الفحص: {to_ar_digits(rec['timestamp'])}",
        "",
        "٣) مؤشرات محرك الذكاء الاصطناعي (الدمج المعايَر):",
        f"• احتمال التزييف الكلي: {to_ar_digits(format(rec['prob_fake_pct'], '.2f'))}٪  |  احتمال الحقيقة: {to_ar_digits(format(rec['prob_real_pct'], '.2f'))}٪",
        f"• محرك القرار الرئيسي (UMM - وزن {to_ar_digits(format(engine.w_umm, '.2f'))}): {to_ar_digits(format(rec['umm_fake_pct'], '.2f'))}٪ تزييف",
        f"• محرك الخريطة الحرارية (V2 - وزن {to_ar_digits(format(engine.w_v2, '.2f'))}): {to_ar_digits(format(rec['v2_fake_pct'], '.2f'))}٪ (للتفسير البصري فقط)",
        f"• عتبات القرار المعتمدة: أقل من ٣٥٪ حقيقية | ٣٥٪ إلى ٥٠٪ مشتبه بها | ٥٠٪ فأعلى مزيفة",
        "",
        "٤) قراءة الأدلة الجنائية البصرية:",
        f"• تحليل مستوى الخطأ (ELA): متوسط {to_ar_digits(format(rec['ela_mean'], '.2f'))} — {ela_note}",
        f"• خريطة الحساسية (Occlusion): أعلى تأثير {to_ar_digits(format(rec['max_heat_impact'], '.2f'))}٪ — {heat_note}",
        f"• طيف الترددات (FFT): متاح للمقارنة البصرية للكشف عن الأنماط الدورية للتوليد الصناعي.",
        f"• زمن الاستدلال / الزمن الكلي: {to_ar_digits(format(rec['inf_ms'], '.1f'))} مللي ثانية / {to_ar_digits(format(rec['total_ms'], '.0f'))} مللي ثانية",
        "",
        "٥) التوصية الجنائية:",
        f"• {recommendation}",
        "══════════════════════════════════════════════════════════════",
    ]
    return "\n".join(RLM + line for line in lines)


def export_printable_html_report(rec):
    """إنشاء تقرير HTML عربي RTL احترافي متضمن الصور الأربع وجاهز للطباعة كـ PDF."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary, ela_note, heat_note, recommendation = build_ai_interpretation(rec)

    badge_bg = {"REAL": "#059669", "SUSPICIOUS": "#d97706", "FAKE": "#dc2626"}.get(
        rec["label"], "#2563eb"
    )
    verdict_ar = {
        "REAL": "صورة حقيقية (أصلية)",
        "SUSPICIOUS": "صورة مشتبه بها (تحتاج مراجعة)",
        "FAKE": "صورة مزيفة / مولّدة بالذكاء الاصطناعي",
    }.get(rec["label"], rec["label_ar"])

    img_face_b64 = rgb_to_base64_png(rec["face_rgb"])
    img_heat_b64 = rgb_to_base64_png(rec["heatmap_rgb"])
    img_ela_b64 = rgb_to_base64_png(rec["ela_rgb"])
    img_fft_b64 = rgb_to_base64_png(rec["fft_rgb"])

    html_doc = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8" />
<title>تقرير الفحص الجنائي — TruthShield AI</title>
<style>
  * {{ box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Arial, sans-serif; }}
  body {{ background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px; direction: rtl; }}
  .page {{ max-width: 960px; margin: auto; background: #ffffff; border-radius: 14px; padding: 28px 32px; box-shadow: 0 8px 28px rgba(15,23,42,0.08); }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #e2e8f0; padding-bottom: 16px; margin-bottom: 20px; }}
  .title h1 {{ margin: 0; font-size: 24px; color: #0f172a; }}
  .title p {{ margin: 4px 0 0; color: #475569; font-size: 13px; }}
  .print-btn {{ background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: bold; cursor: pointer; font-size: 14px; }}
  .verdict-box {{ background: {badge_bg}; color: #fff; padding: 18px 22px; border-radius: 12px; margin-bottom: 22px; }}
  .verdict-box h2 {{ margin: 0 0 6px; font-size: 20px; }}
  .verdict-box p {{ margin: 0; font-size: 14px; opacity: 0.96; line-height: 1.7; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }}
  .card-img {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 8px; text-align: center; }}
  .card-img img {{ width: 100%; border-radius: 6px; display: block; }}
  .card-img span {{ display: block; margin-top: 8px; font-size: 12px; font-weight: bold; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 14px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 10px 12px; text-align: right; }}
  th {{ background: #f8fafc; color: #1e293b; width: 34%; }}
  .section-title {{ font-size: 16px; color: #1e293b; border-right: 4px solid #2563eb; padding-right: 10px; margin: 18px 0 10px; }}
  .rec-box {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 14px 16px; font-size: 14px; line-height: 1.8; }}
  .footer {{ margin-top: 24px; text-align: center; color: #64748b; font-size: 12px; border-top: 1px solid #e2e8f0; padding-top: 12px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .page {{ box-shadow: none; padding: 10px; }}
    .print-btn {{ display: none; }}
  }}
</style>
</head>
<body>
  <div class="page">
    <div class="header">
      <div class="title">
        <h1>🛡️ تقرير الفحص الجنائي الذكي — TruthShield AI</h1>
        <p>نظام محلي للتحقق من أصالة الصور وكشف التزييف العميق | تاريخ الفحص: {to_ar_digits(rec['timestamp'])}</p>
      </div>
      <button class="print-btn" onclick="window.print()">🖨️ طباعة / حفظ PDF</button>
    </div>

    <div class="verdict-box">
      <h2>القرار النهائي: {verdict_ar} — درجة الثقة: {to_ar_digits(f"{rec['confidence']:.2f}")}٪</h2>
      <p>{html.escape(summary)}</p>
    </div>

    <h3 class="section-title">اللوحات الجنائية والبصرية للصورة المفحوصة</h3>
    <div class="grid-4">
      <div class="card-img"><img src="data:image/png;base64,{img_face_b64}" /><span>١. الصورة / الوجه المفحوص</span></div>
      <div class="card-img"><img src="data:image/png;base64,{img_heat_b64}" /><span>٢. خريطة الحساسية (Occlusion)</span></div>
      <div class="card-img"><img src="data:image/png;base64,{img_ela_b64}" /><span>٣. تحليل مستوى الخطأ (ELA)</span></div>
      <div class="card-img"><img src="data:image/png;base64,{img_fft_b64}" /><span>٤. طيف الترددات (FFT)</span></div>
    </div>

    <h3 class="section-title">تفاصيل الفحص ومؤشرات الذكاء الاصطناعي</h3>
    <table>
      <tr><th>اسم الملف</th><td>{html.escape(rec['name'])}</td></tr>
      <tr><th>الأبعاد الأصلية وحالة الوجه</th><td>{rec['orig_size']} — {html.escape(rec['face_status'])}</td></tr>
      <tr><th>نسبة التزييف / الحقيقة (الدمج المعايَر)</th><td>تزييف: <strong>{to_ar_digits(f"{rec['prob_fake_pct']:.2f}")}٪</strong> &nbsp;|&nbsp; حقيقة: <strong>{to_ar_digits(f"{rec['prob_real_pct']:.2f}")}٪</strong></td></tr>
      <tr><th>محرك القرار الرئيسي (UMM - وزن {to_ar_digits(f"{engine.w_umm:.2f}")})</th><td>{to_ar_digits(f"{rec['umm_fake_pct']:.2f}")}٪ تزييف</td></tr>
      <tr><th>محرك التفسير البصري (V2 - وزن {to_ar_digits(f"{engine.w_v2:.2f}")})</th><td>{to_ar_digits(f"{rec['v2_fake_pct']:.2f}")}٪ (لخريطة الحساسية فقط)</td></tr>
      <tr><th>تحليل مستوى الخطأ (ELA)</th><td>متوسط {to_ar_digits(f"{rec['ela_mean']:.2f}")} — {html.escape(ela_note)}</td></tr>
      <tr><th>خريطة الحساسية (Occlusion)</th><td>أعلى تأثير {to_ar_digits(f"{rec['max_heat_impact']:.2f}")}٪ — {html.escape(heat_note)}</td></tr>
      <tr><th>زمن الاستدلال والزمن الكلي</th><td>{to_ar_digits(f"{rec['inf_ms']:.1f}")} مللي ثانية / {to_ar_digits(f"{rec['total_ms']:.0f}")} مللي ثانية</td></tr>
    </table>

    <h3 class="section-title">التوصية الجنائية</h3>
    <div class="rec-box">
      <strong>التوصية:</strong> {html.escape(recommendation)}
    </div>

    <div class="footer">
      تم إنشاء هذا التقرير محلياً بنسبة ١٠٠٪ عبر نظام <strong>TruthShield AI</strong> دون إرسال أي بيانات إلى خوادم خارجية.
    </div>
  </div>
</body>
</html>
"""
    stem = Path(rec["name"]).stem
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)[:40]
    out_file = REPORTS_DIR / f"Report_{safe_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    out_file.write_text(html_doc, encoding="utf-8")
    return out_file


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

    lines = [
        "══════════════════════════════════════════════════════════════",
        "🔍 تقرير المقارنة الجنائية والتشابه بين الصورتين",
        "══════════════════════════════════════════════════════════════",
        f"• الصورة الأولى (المرجع): {rec1['name']} — القرار: {rec1['label']} ({to_ar_digits(format(rec1['prob_fake_pct'], '.1f'))}٪ تزييف)",
        f"• الصورة الثانية (المقارنة): {rec2['name']} — القرار: {rec2['label']} ({to_ar_digits(format(rec2['prob_fake_pct'], '.1f'))}٪ تزييف)",
        "──────────────────────────────────────────────────────────────",
        f"• نسبة التشابه العام بين الوجهين: {to_ar_digits(format(similarity_pct, '.2f'))}٪",
        f"• نسبة الاختلاف العام بين الوجهين: {to_ar_digits(format(difference_pct, '.2f'))}٪",
        f"• نسبة البكسلات المتغيرة بوضوح: {to_ar_digits(format(changed_pixels_pct, '.2f'))}٪",
        "──────────────────────────────────────────────────────────────",
        f"• المنطقة الأكثر تغيّراً أو تعديلاً: {most_changed_region} (شدة: {to_ar_digits(format(regions[most_changed_region], '.2f'))})",
        f"• المنطقة الأكثر تشابهاً وثباتاً: {most_similar_region} (شدة: {to_ar_digits(format(regions[most_similar_region], '.2f'))})",
        "──────────────────────────────────────────────────────────────",
        "تفصيل شدة الاختلاف حسب مناطق الوجه:",
        f"  ١) الجبهة والعيون: {to_ar_digits(format(top_diff, '.2f'))}",
        f"  ٢) الأنف والخدود: {to_ar_digits(format(mid_diff, '.2f'))}",
        f"  ٣) الفم والابتسامة والذقن: {to_ar_digits(format(bot_diff, '.2f'))}",
        "══════════════════════════════════════════════════════════════",
    ]
    return diff_overlay, "\n".join(RLM + line for line in lines)


# ================= 4. واجهة لوحة التحكم التفاعلية =================
class TruthShieldDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("TruthShield AI — لوحة الفحص الجنائي الذكية")
        self.root.geometry("1320x860")
        self.root.configure(bg="#0f172a")

        self.records = []
        self.current_idx = -1
        self.tk_images = []

        self._build_ui()

    def _build_ui(self):
        # الشريط العلوي
        top_bar = Frame(self.root, bg="#1e293b", pady=10, padx=12)
        top_bar.pack(fill=X, side=TOP)

        Label(
            top_bar,
            text="🛡️ TruthShield AI — لوحة الفحص الجنائي الذكية",
            bg="#1e293b",
            fg="#f8fafc",
            font=("Segoe UI", 13, "bold"),
        ).pack(side=RIGHT, padx=8)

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
        ).pack(side=LEFT, padx=4)

        Button(
            top_bar,
            text="🖨️ طباعة التقرير المصوّر",
            command=self.print_current_html_report,
            bg="#0891b2",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        Button(
            top_bar,
            text="تلاعب وفحص صورة",
            command=self.tamper_and_analyze_current,
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        Button(
            top_bar,
            text="مقارنة صورتين",
            command=self.open_compare_view,
            bg="#7c3aed",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        Button(
            top_bar,
            text="حفظ التقرير الشامل",
            command=self.export_all_reports,
            bg="#059669",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=5,
            relief="flat",
        ).pack(side=LEFT, padx=4)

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
        ).pack(side=LEFT, padx=4)

        # المنطقة الرئيسية
        main_frame = Frame(self.root, bg="#0f172a")
        main_frame.pack(fill=BOTH, expand=True, padx=10, pady=8)

        # القائمة الجانبية
        sidebar = Frame(main_frame, bg="#1e293b", width=260, padx=8, pady=8)
        sidebar.pack(side=RIGHT, fill=Y, padx=(8, 0))

        Label(
            sidebar,
            text="الصور المفحوصة (اضغط للعرض)",
            bg="#1e293b",
            fg="#cbd5e1",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e", pady=(0, 6))

        self.listbox = Listbox(
            sidebar,
            bg="#0f172a",
            fg="#f8fafc",
            selectbackground="#2563eb",
            font=("Segoe UI", 10),
            width=30,
            relief="flat",
            highlightthickness=0,
        )
        self.listbox.pack(fill=BOTH, expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select_list)

        nav_frame = Frame(sidebar, bg="#1e293b", pady=8)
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

        # منطقة المحتوى
        content_frame = Frame(main_frame, bg="#0f172a")
        content_frame.pack(side=LEFT, fill=BOTH, expand=True)

        # بطاقة القرار + شريط الثقة
        verdict_card = Frame(content_frame, bg="#1e293b", padx=12, pady=8)
        verdict_card.pack(fill=X, pady=(0, 8))

        self.verdict_var = StringVar(value="أضف صورة أو أكثر للبدء في الفحص الجنائي الذكي...")
        self.verdict_label = Label(
            verdict_card,
            textvariable=self.verdict_var,
            bg="#1e293b",
            fg="#f8fafc",
            font=("Segoe UI", 12, "bold"),
            anchor="e",
        )
        self.verdict_label.pack(fill=X)

        self.conf_bar = ttk.Progressbar(
            verdict_card, orient="horizontal", mode="determinate", maximum=100
        )
        self.conf_bar.pack(fill=X, pady=(6, 2))

        # اللوحات الأربع
        self.panels_frame = Frame(content_frame, bg="#0f172a")
        self.panels_frame.pack(fill=X, pady=(0, 8))

        self.panel_labels = []
        self.panel_titles = [
            "١. الوجه / الصورة المفحوصة",
            "٢. خريطة الحساسية (Occlusion)",
            "٣. تحليل مستوى الخطأ (ELA)",
            "٤. طيف الترددات (FFT)",
        ]
        for title in self.panel_titles:
            box = Frame(self.panels_frame, bg="#1e293b", padx=6, pady=6)
            box.pack(side=LEFT, expand=True, fill=BOTH, padx=4)
            Label(
                box,
                text=title,
                bg="#1e293b",
                fg="#cbd5e1",
                font=("Segoe UI", 9, "bold"),
            ).pack()
            lbl = Label(box, bg="#0f172a", width=210, height=210)
            lbl.pack(pady=4)
            self.panel_labels.append(lbl)

        # شريط التعلم المستمر (Human-in-the-Loop)
        feedback_bar = Frame(content_frame, bg="#1e293b", padx=10, pady=6)
        feedback_bar.pack(fill=X, pady=(0, 8))

        Label(
            feedback_bar,
            text="🧠 التعلم المستمر (حفظ مؤكد لتقوية النموذج في EXP-002):",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=RIGHT, padx=6)

        Button(
            feedback_bar,
            text="✅ تأكيد حقيقية وحفظ للتدريب",
            command=lambda: self.confirm_current_label("REAL"),
            bg="#059669",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        Button(
            feedback_bar,
            text="❌ تأكيد مزيفة وحفظ للتدريب",
            command=lambda: self.confirm_current_label("FAKE"),
            bg="#dc2626",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        Button(
            feedback_bar,
            text="⚠️ حفظ كمشتبه بها للمراجعة",
            command=lambda: self.confirm_current_label("SUSPICIOUS"),
            bg="#d97706",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            relief="flat",
        ).pack(side=LEFT, padx=4)

        # التقرير الجنائي المفصل
        report_frame = Frame(content_frame, bg="#1e293b", padx=10, pady=8)
        report_frame.pack(fill=BOTH, expand=True)

        Label(
            report_frame,
            text="التقرير الجنائي الذكي المفصل",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="e", pady=(0, 4))

        scroll = Scrollbar(report_frame)
        scroll.pack(side=LEFT, fill=Y)
        self.report_text = Text(
            report_frame,
            bg="#0f172a",
            fg="#f1f5f9",
            font=("Segoe UI", 10),
            yscrollcommand=scroll.set,
            relief="flat",
            padx=14,
            pady=10,
            wrap="word",
        )
        self.report_text.tag_configure("rtl", justify="right")
        self.report_text.pack(fill=BOTH, expand=True)
        scroll.config(command=self.report_text.yview)

        self.status_var = StringVar(
            value=(
                f"جاهز | زمن تحميل النموذجين: {to_ar_digits(format(load_time_ms, '.0f'))} مللي ثانية | "
                f"الدمج {CALIB_NOTE}: UMM ({to_ar_digits(format(engine.w_umm, '.2f'))}) + V2 ({to_ar_digits(format(engine.w_v2, '.2f'))})"
            )
        )
        Label(
            self.root,
            textvariable=self.status_var,
            bg="#020617",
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

    def _append_record(self, rec, auto_archive=True):
        if auto_archive:
            try:
                save_feedback_sample(rec, rec["label"], source_mode="auto")
            except Exception:
                pass

        self.records.append(rec)
        tag = (
            "[مزيفة]"
            if rec["label"] == "FAKE"
            else ("[مشتبه]" if rec["label"] == "SUSPICIOUS" else "[حقيقية]")
        )
        self.listbox.insert(END, f"{tag} {rec['name']}")
        self.current_idx = len(self.records) - 1
        self.listbox.selection_clear(0, END)
        self.listbox.selection_set(self.current_idx)
        self.show_record(self.current_idx)

    def confirm_current_label(self, verified_label):
        if self.current_idx < 0 or not self.records:
            messagebox.showinfo("تنبيه", "اختر صورة مفحوصة أولاً لتأكيد تصنيفها وحفظها.")
            return

        rec = self.records[self.current_idx]
        saved_path = save_feedback_sample(rec, verified_label, source_mode="verified")
        rec["verified_label"] = verified_label
        ar_map = {"REAL": "حقيقية", "FAKE": "مزيفة", "SUSPICIOUS": "مشتبه بها"}
        self.status_var.set(
            f"تم حفظ العينة المؤكدة ({ar_map[verified_label]}) لتدريب EXP-002 في: {saved_path}"
        )
        messagebox.showinfo(
            "تم الحفظ للتعلم المستمر",
            f"تم حفظ الصورة بتصنيف مؤكّد ({ar_map[verified_label]}) في:\n{saved_path.resolve()}\n\n"
            "ستُستخدم هذه العينات المؤكدة لتقوية النموذج في الجولة التدريبية القادمة (EXP-002).",
        )

    def print_current_html_report(self):
        if self.current_idx < 0 or not self.records:
            messagebox.showinfo("تنبيه", "اختر صورة مفحوصة أولاً لطباعة تقريرها المصوّر.")
            return

        rec = self.records[self.current_idx]
        html_path = export_printable_html_report(rec)
        webbrowser.open(html_path.resolve().as_uri())
        self.status_var.set(f"تم فتح التقرير المصوّر الجاهز للطباعة: {html_path.name}")

    def add_images(self):
        paths = filedialog.askopenfilenames(
            title="اختر صورة أو عدة صور للفحص",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.bmp")],
        )
        if not paths:
            return

        for i, path in enumerate(paths, start=1):
            self.status_var.set(f"جاري فحص الصورة {to_ar_digits(i)}/{to_ar_digits(len(paths))}: {Path(path).name} ...")
            self.root.update()
            try:
                rec = analyze_single_image(path)
                self._append_record(rec, auto_archive=True)
            except Exception as e:
                messagebox.showerror("خطأ", f"تعذر فحص {path}:\n{e}")

        if self.records:
            self.status_var.set(
                f"تم فحص وأرشفة {to_ar_digits(len(self.records))} صورة بنجاح في feedback_data/auto_archive."
            )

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
        win.configure(bg="#1e293b")

        Label(
            win,
            text=f"الصورة المحددة: {base_rec['name']}",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(14, 6))

        Label(
            win,
            text="اختر نوع التلاعب المراد تطبيقه ثم فحصه:",
            bg="#1e293b",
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
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(base_rec["name"]).stem
            out_file = out_dir / f"{stem}_tampered_{mode_key}.png"
            cv2.imencode(".png", cv2.cvtColor(tampered_rgb, cv2.COLOR_RGB2BGR))[1].tofile(
                str(out_file)
            )

            tampered_rec = analyze_rgb_array(
                tampered_rgb, out_file.name, out_file.resolve()
            )
            self._append_record(tampered_rec, auto_archive=False)

            delta_fake = tampered_rec["prob_fake_pct"] - base_rec["prob_fake_pct"]
            cmp_lines = [
                f"🧪 نتيجة تجربة التلاعب على الصورة: {base_rec['name']} (النمط: {mode_key})",
                f"• قبل التلاعب: {base_rec['label']} ({to_ar_digits(format(base_rec['prob_fake_pct'], '.2f'))}٪ تزييف)",
                f"• بعد التلاعب: {tampered_rec['label']} ({to_ar_digits(format(tampered_rec['prob_fake_pct'], '.2f'))}٪ تزييف)",
                f"• التغير في نسبة التزييف: {to_ar_digits(format(delta_fake, '+.2f'))}٪",
                "",
            ]
            cmp_summary = "\n".join(RLM + line for line in cmp_lines) + "\n"
            self._set_report_text(cmp_summary + format_single_report(tampered_rec))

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
                (210, 210), Image.Resampling.LANCZOS
            )
            tk_im = ImageTk.PhotoImage(pil_im)
            self.tk_images.append(tk_im)
            lbl.config(image=tk_im)

    def show_record(self, idx):
        rec = self.records[idx]
        ar_verdict = {
            "REAL": "حقيقية",
            "SUSPICIOUS": "مشتبه بها",
            "FAKE": "مزيفة",
        }.get(rec["label"], rec["label"])

        self.verdict_var.set(
            f"{RLM}[{to_ar_digits(idx + 1)}/{to_ar_digits(len(self.records))}] {rec['name']}  |  "
            f"القرار: {ar_verdict} ({to_ar_digits(format(rec['confidence'], '.1f'))}٪)  |  "
            f"UMM: {to_ar_digits(format(rec['umm_fake_pct'], '.1f'))}٪  |  V2: {to_ar_digits(format(rec['v2_fake_pct'], '.1f'))}٪"
        )
        self.verdict_label.config(fg=rec["color"])
        self.conf_bar["value"] = rec["confidence"]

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
        win.configure(bg="#1e293b")

        names = [f"{i+1}. {r['name']}" for i, r in enumerate(self.records)]
        Label(win, text="اختر الصورة الأولى (المرجع):", bg="#1e293b", fg="white").pack(
            pady=(12, 2)
        )
        cb1 = ttk.Combobox(win, values=names, state="readonly", width=45)
        cb1.current(0)
        cb1.pack()

        Label(win, text="اختر الصورة الثانية (للمقارنة):", bg="#1e293b", fg="white").pack(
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

            self.verdict_var.set(f"{RLM}مقارنة جنائية: {rec1['name']}  مقابل  {rec2['name']}")
            self.verdict_label.config(fg="#a78bfa")
            self.conf_bar["value"] = 0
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

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / f"TruthShield_Full_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        lines = [
            f"{RLM}══════════════════════════════════════════════════════════════",
            f"{RLM}التقرير الجنائي الشامل — TruthShield AI ({to_ar_digits(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))})",
            f"{RLM}عدد الصور المفحوصة: {to_ar_digits(len(self.records))}",
            f"{RLM}══════════════════════════════════════════════════════════════\n",
        ]
        for idx, rec in enumerate(self.records, start=1):
            lines.append(f"{RLM}الصورة رقم ({to_ar_digits(idx)}):")
            lines.append(format_single_report(rec))

        out_path.write_text("\n".join(lines), encoding="utf-8-sig")
        messagebox.showinfo("تم الحفظ", f"تم حفظ التقرير الشامل في:\n{out_path.resolve()}")

    def clear_all(self):
        self.records.clear()
        self.current_idx = -1
        self.listbox.delete(0, END)
        self.report_text.delete("1.0", END)
        self.verdict_var.set("تم مسح القائمة. أضف صوراً جديدة للبدء...")
        self.verdict_label.config(fg="#f8fafc")
        self.conf_bar["value"] = 0
        for lbl in self.panel_labels:
            lbl.config(image="")
        self.tk_images.clear()


if __name__ == "__main__":
    root = Tk()
    app = TruthShieldDashboard(root)
    root.mainloop()