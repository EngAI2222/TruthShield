import csv
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from truthshield_core import TruthShieldEngine, load_rgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
V4_PATH = HERE / "models" / "truthshield_convnext_v4.onnx"
EVAL_DIR = HERE / "eval_data"
HARD_DIR = HERE / "outputs" / "hard_test" / "tampered_hard"
OUT_CSV = HERE / "outputs" / "v4_benchmark_scores.csv"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
V4_FAKE_IDX = 1  # Colab training mapping: 0 = REAL, 1 = FAKE


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def load_v4_session(model_path: Path):
    if not model_path.exists():
        sys.exit(f"ERROR: Model file not found: {model_path}")
    print(f"ONNX Runtime version: {ort.__version__}")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    out_meta = sess.get_outputs()[0]
    print(f"OK: Loaded ConvNeXt-v4 | input: {in_meta.name} {in_meta.shape} | output: {out_meta.name} {out_meta.shape}")
    return sess, in_meta.name


def infer_v4(sess, in_name: str, img_rgb: np.ndarray) -> float:
    pil = Image.fromarray(np.ascontiguousarray(img_rgb)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    x = np.asarray(pil, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    t = np.expand_dims(np.transpose(x, (2, 0, 1)), 0).astype(np.float32)
    out = sess.run(None, {in_name: t})[0]
    logits = np.squeeze(out)
    if logits.ndim != 1 or logits.shape[0] != 2:
        raise ValueError(f"Unexpected ConvNeXt-v4 output shape: {out.shape}")
    return float(softmax(logits)[V4_FAKE_IDX])


def summarize(name: str, y: np.ndarray, scores: np.ndarray, thr: float, times_ms: list):
    preds = (scores >= thr).astype(int)
    auc = roc_auc_score(y, scores) if len(set(y.tolist())) == 2 else float("nan")
    acc = accuracy_score(y, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, preds, average="binary", zero_division=0
    )
    fpr = float(preds[y == 0].mean()) if (y == 0).any() else float("nan")
    avg_ms = float(np.mean(times_ms)) if times_ms else 0.0
    print(
        f"{name:22s} | thr={thr:.2f} | AUC={auc:.4f} | Acc={acc*100:5.1f}% | "
        f"Prec={prec*100:5.1f}% | Rec={rec*100:5.1f}% | FPR={fpr*100:5.1f}% | "
        f"F1={f1*100:5.1f}% | {avg_ms:6.1f} ms"
    )


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    engine = TruthShieldEngine()
    v4_sess, v4_in = load_v4_session(V4_PATH)

    items = []
    for cls_name, label in (("real", 0), ("fake", 1)):
        cls_dir = EVAL_DIR / cls_name
        if cls_dir.exists():
            for p in sorted(cls_dir.rglob("*")):
                if p.suffix.lower() in EXTS:
                    items.append((p, label, p.parent.name if label == 1 else "real"))

    if not items:
        sys.exit(f"ERROR: No images found in {EVAL_DIR}")

    print(f"\nScanning {len(items)} images in eval_data/ (Real={sum(y==0 for _,y,_ in items)} | Fake={sum(y==1 for _,y,_ in items)})")
    print("=" * 116)
    print(f"{'File':34s} | {'True':5s} | {'UMM':6s} | {'V2':6s} | {'Base':6s} | {'V4-Full':7s} | {'V4-Face':7s} | {'Face'}")
    print("-" * 116)

    rows = []
    y_true = []
    s_umm, s_v2, s_base, s_v4_full, s_v4_face = [], [], [], [], []
    t_umm, t_v2, t_v4 = [], [], []

    for p, y, group in items:
        img_rgb = load_rgb(p)
        face, box = engine.crop_face(img_rgb)

        t0 = time.perf_counter()
        p_umm = engine.infer_umm(img_rgb)
        t_umm.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        p_v2 = engine.infer_v2(face)
        t_v2.append((time.perf_counter() - t0) * 1000)

        p_base = engine.fuse(p_umm, p_v2)

        t0 = time.perf_counter()
        p_v4_full = infer_v4(v4_sess, v4_in, img_rgb)
        t_v4.append((time.perf_counter() - t0) * 1000)

        p_v4_face = infer_v4(v4_sess, v4_in, face) if box is not None else p_v4_full

        y_true.append(y)
        s_umm.append(p_umm)
        s_v2.append(p_v2)
        s_base.append(p_base)
        s_v4_full.append(p_v4_full)
        s_v4_face.append(p_v4_face)

        face_flag = "YES" if box is not None else "NO"
        short_name = p.name[:34]
        print(
            f"{short_name:34s} | {'FAKE' if y==1 else 'REAL':5s} | "
            f"{p_umm*100:5.1f}% | {p_v2*100:5.1f}% | {p_base*100:5.1f}% | "
            f"{p_v4_full*100:6.1f}% | {p_v4_face*100:6.1f}% | {face_flag}"
        )

        rows.append([
            str(p), y, group,
            f"{p_umm:.5f}", f"{p_v2:.5f}", f"{p_base:.5f}",
            f"{p_v4_full:.5f}", f"{p_v4_face:.5f}", int(box is not None)
        ])

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "label_fake", "group", "umm_fake", "v2_fake", "base_fused", "v4_full_fake", "v4_face_fake", "has_face"])
        w.writerows(rows)

    y_arr = np.array(y_true)
    t_high = float(getattr(engine, "t_high", 0.5))
    cal_flag = getattr(engine, "calibrated", False)
    print("\n" + "=" * 116)
    print(f"Summary (Baseline calibrated={cal_flag}, t_high={t_high:.3f}):")
    summarize("UMM (int8)", y_arr, np.array(s_umm), 0.50, t_umm)
    summarize("V2 (face crop)", y_arr, np.array(s_v2), 0.50, t_v2)
    summarize("Baseline (UMM+V2)", y_arr, np.array(s_base), t_high, [a + b for a, b in zip(t_umm, t_v2)])
    summarize("ConvNeXt-v4 (full)", y_arr, np.array(s_v4_full), 0.50, t_v4)
    summarize("ConvNeXt-v4 (face)", y_arr, np.array(s_v4_face), 0.50, t_v4)
    print(f"\nSaved detailed CSV to: {OUT_CSV}")

    if HARD_DIR.exists():
        hard_files = sorted(p for p in HARD_DIR.rglob("*") if p.suffix.lower() in EXTS)
        if hard_files:
            print(f"\nHard tamper test ({len(hard_files)} images in {HARD_DIR.name}):")
            hu, hv, hb, hv4 = [], [], [], []
            for p in hard_files:
                img_rgb = load_rgb(p)
                u, v = engine.score(img_rgb)[:2]
                hu.append(u)
                hv.append(v)
                hb.append(engine.fuse(u, v))
                hv4.append(infer_v4(v4_sess, v4_in, img_rgb))
            hu, hv, hb, hv4 = map(np.array, (hu, hv, hb, hv4))
            print(f"  UMM         -> avg fake: {hu.mean()*100:5.1f}% | detected >=0.50: {(hu>=0.5).mean()*100:5.1f}%")
            print(f"  V2          -> avg fake: {hv.mean()*100:5.1f}% | detected >=0.50: {(hv>=0.5).mean()*100:5.1f}%")
            print(f"  Base Fused  -> avg fake: {hb.mean()*100:5.1f}% | detected >=t_hi: {(hb>=t_high).mean()*100:5.1f}%")
            print(f"  ConvNeXt-v4 -> avg fake: {hv4.mean()*100:5.1f}% | detected >=0.50: {(hv4>=0.5).mean()*100:5.1f}%")


if __name__ == "__main__":
    main()
