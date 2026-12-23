import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from truthshield_core import TruthShieldEngine, load_rgb

ROOT = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def save_rgb(img_rgb, out_path, jpeg_quality=None):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if jpeg_quality is not None:
        Image.fromarray(np.ascontiguousarray(img_rgb)).save(
            out_path, format="JPEG", quality=int(jpeg_quality), optimize=True
        )
    else:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError(f"فشل ترميز الصورة: {out_path}")
        out_path.write_bytes(buf.tobytes())


def detect_face_or_box(img_rgb, cascade):
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) > 0:
        return tuple(map(int, sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]))
    return int(w * 0.2), int(h * 0.2), max(40, int(w * 0.6)), max(40, int(h * 0.6))


def soft_blend_patch(base_rgb, patch_rgb, top_left, feather_px=12):
    """دمج رقعة بقناع ناعم متدرج لإخفاء حواف القص واللصق."""
    out = base_rgb.copy().astype(np.float32)
    h_img, w_img = out.shape[:2]
    x0, y0 = top_left
    ph, pw = patch_rgb.shape[:2]

    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w_img, x0 + pw), min(h_img, y0 + ph)
    if x2 <= x1 or y2 <= y1:
        return base_rgb.copy()

    px1, py1 = x1 - x0, y1 - y0
    px2, py2 = px1 + (x2 - x1), py1 + (y2 - y1)
    sub_patch = patch_rgb[py1:py2, px1:px2].astype(np.float32)

    mask = np.ones((y2 - y1, x2 - x1), dtype=np.float32)
    k = max(3, feather_px | 1)
    if k < min(mask.shape[0], mask.shape[1]):
        mask[0, :] = 0.0
        mask[-1, :] = 0.0
        mask[:, 0] = 0.0
        mask[:, -1] = 0.0
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    mask3 = np.expand_dims(mask, axis=2)
    out[y1:y2, x1:x2] = sub_patch * mask3 + out[y1:y2, x1:x2] * (1.0 - mask3)
    return np.clip(out, 0, 255).astype(np.uint8)


def tamper_hard(img_rgb, cascade, mode="subtle_feathered_splice", rng=None):
    """توليد أنماط تلاعب صعبة تحاول إخفاء آثار التعديل."""
    if rng is None:
        rng = np.random.default_rng(42)

    h, w = img_rgb.shape[:2]
    x, y, fw, fh = detect_face_or_box(img_rgb, cascade)
    out = img_rgb.copy()

    if mode == "subtle_feathered_splice":
        # نقل جزء صغير من منطقة متقاربة في الوجه مع دمج ناعم وضغط JPEG خفي
        sx1 = max(0, x + int(fw * 0.22))
        sy1 = max(0, y + int(fh * 0.25))
        sx2 = min(w, x + int(fw * 0.48))
        sy2 = min(h, y + int(fh * 0.50))
        patch = out[sy1:sy2, sx1:sx2].copy()
        if patch.size > 0:
            # تعديل طفيف جداً في السطوع (3%) لمحاكاة لصق دقيق
            patch = np.clip(patch.astype(np.float32) * 1.03 + 2.0, 0, 255).astype(np.uint8)
            dx = min(max(0, w - patch.shape[1] - 1), x + int(fw * 0.42))
            dy = min(max(0, h - patch.shape[0] - 1), y + int(fh * 0.48))
            out = soft_blend_patch(out, patch, (dx, dy), feather_px=10)

    elif mode == "micro_warp_and_grain":
        # تشويه هندسي خفيف جداً + ضجيج حبيبي متجانس يغطي آثار التشويه
        x1 = max(0, x - int(fw * 0.05))
        y1 = max(0, y - int(fh * 0.05))
        x2 = min(w, x + fw + int(fw * 0.05))
        y2 = min(h, y + fh + int(fh * 0.05))
        roi = out[y1:y2, x1:x2]
        if roi.size > 0:
            rh, rw = roi.shape[:2]
            src = np.float32([[0, 0], [rw - 1, 0], [0, rh - 1], [rw - 1, rh - 1]])
            dst = np.float32([
                [rw * 0.015, rh * 0.012],
                [rw * 0.985, rh * 0.008],
                [rw * 0.010, rh * 0.988],
                [rw * 0.988, rh * 0.985],
            ])
            mat = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(roi, mat, (rw, rh), borderMode=cv2.BORDER_REFLECT101)
            grain = rng.normal(0.0, 3.5, size=warped.shape).astype(np.float32)
            out[y1:y2, x1:x2] = np.clip(warped.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    elif mode == "local_tone_shift_recompress":
        # تغيير لوني خفيف جداً على منطقة الفم/الخد ثم إعادة ضغط
        sx1 = max(0, x + int(fw * 0.25))
        sy1 = max(0, y + int(fh * 0.50))
        sx2 = min(w, x + int(fw * 0.75))
        sy2 = min(h, y + int(fh * 0.82))
        patch = out[sy1:sy2, sx1:sx2].astype(np.float32)
        if patch.size > 0:
            patch[:, :, 0] = np.clip(patch[:, :, 0] * 1.05 + 3.0, 0, 255)
            patch[:, :, 1] = np.clip(patch[:, :, 1] * 0.98, 0, 255)
            out = soft_blend_patch(out, patch.astype(np.uint8), (sx1, sy1), feather_px=12)

    else:  # dual_pass_jpeg_mask
        # تمرير عبر ضغط JPEG متوسط لإخفاء الآثار الرقمية الدقيقة
        pil_im = Image.fromarray(np.ascontiguousarray(out))
        import io
        buf = io.BytesIO()
        pil_im.save(buf, format="JPEG", quality=76)
        buf.seek(0)
        out = np.array(Image.open(buf).convert("RGB"))

    return out


def main():
    source_real_dir = ROOT / "eval_data" / "real"
    if not source_real_dir.exists():
        print("مجلد eval_data/real غير موجود. ضع صوراً حقيقية فيه أو عدّل source_real_dir.")
        return

    real_files = sorted(p for p in source_real_dir.rglob("*") if p.suffix.lower() in EXTS)
    if not real_files:
        print("لا توجد صور حقيقية داخل eval_data/real.")
        return

    engine = TruthShieldEngine()
    rng = np.random.default_rng(2026)

    hard_tamper_dir = ROOT / "outputs" / "hard_test" / "tampered_hard"
    eval_out_real = ROOT / "outputs" / "hard_eval_dataset" / "real"
    eval_out_fake_tamper = ROOT / "outputs" / "hard_eval_dataset" / "fake" / "hard_tampered"
    eval_out_fake_ai = ROOT / "outputs" / "hard_eval_dataset" / "fake" / "ai_generated"

    for d in (hard_tamper_dir, eval_out_real, eval_out_fake_tamper, eval_out_fake_ai):
        d.mkdir(parents=True, exist_ok=True)

    modes = [
        "subtle_feathered_splice",
        "micro_warp_and_grain",
        "local_tone_shift_recompress",
        "dual_pass_jpeg_mask",
    ]

    manifest_rows = []
    limit = min(len(real_files), 60)

    for idx, src_path in enumerate(real_files[:limit], 1):
        img_rgb = load_rgb(src_path)
        shutil.copy2(src_path, eval_out_real / f"{idx:03d}_{src_path.name}")

        mode = modes[(idx - 1) % len(modes)]
        tampered = tamper_hard(img_rgb, engine.face_cascade, mode=mode, rng=rng)

        out_name = f"{idx:03d}_{src_path.stem}_{mode}.jpg"
        out_path = hard_tamper_dir / out_name
        save_rgb(tampered, out_path, jpeg_quality=82)
        shutil.copy2(out_path, eval_out_fake_tamper / out_name)

        u_orig, v_orig, _, _ = engine.score(img_rgb)
        p_orig = engine.fuse(u_orig, v_orig)

        u_tamp, v_tamp, _, _ = engine.score(tampered)
        p_tamp = engine.fuse(u_tamp, v_tamp)

        manifest_rows.append([
            out_name,
            src_path.name,
            mode,
            f"{p_orig:.4f}",
            f"{p_tamp:.4f}",
            f"{(p_tamp - p_orig):+.4f}",
        ])

    manifest_csv = ROOT / "outputs" / "hard_test" / "hard_tamper_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tampered_file", "source_real", "hard_mode", "prob_fake_orig", "prob_fake_tampered", "delta"])
        w.writerows(manifest_rows)

    print(f"تم توليد {len(manifest_rows)} صورة متلاعبة صعبة في: {hard_tamper_dir}")
    print(f"تم تجهيز مجلد التقييم في: {ROOT / 'outputs' / 'hard_eval_dataset'}")
    print(f"أضف صورك المولّدة بالذكاء الاصطناعي الصعبة داخل: {eval_out_fake_ai}")
    print(f"تم حفظ سجل الاختبار في: {manifest_csv}")


if __name__ == "__main__":
    main()