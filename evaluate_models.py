"""
evaluate_models.py
يقيّم النموذجين والدمج على صورك أنت، ويكتب calibration.json.

هيكل المجلد المطلوب (بجانب هذا الملف):
  eval_data/
    real/   صور حقيقية (جوالك، واتساب، كاميرات مختلفة) - يفضّل 200+
    fake/   صور مولّدة بأدوات حديثة. تقدر تقسمها لمجلدات فرعية باسم الأداة
            مثل fake/midjourney  fake/sdxl  fake/dalle  لتحصل على نتيجة لكل أداة.

التشغيل:  python evaluate_models.py
المتطلبات: pip install scikit-learn numpy opencv-python onnxruntime
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from truthshield_core import CALIB_PATH, TruthShieldEngine, load_rgb, logit

sys.stdout.reconfigure(encoding="utf-8")
DATA = Path("eval_data")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect(cls):
    return sorted(p for p in (DATA / cls).rglob("*") if p.suffix.lower() in EXTS)


def rates(y, score, thr):
    pred = score >= thr
    tpr = pred[y == 1].mean() if (y == 1).any() else float("nan")
    fpr = pred[y == 0].mean() if (y == 0).any() else float("nan")
    return tpr, fpr


def main():
    real, fake = collect("real"), collect("fake")
    print(f"حقيقية: {len(real)} | مزيفة: {len(fake)}")
    if min(len(real), len(fake)) < 50:
        print("تحذير: العينة صغيرة جداً، النتائج غير موثوقة (المطلوب 200+ لكل فئة).")
    if not real or not fake:
        sys.exit("ضع الصور في eval_data/real و eval_data/fake")

    eng = TruthShieldEngine()
    print(f"فهرس fake في V2: {eng.v2_fake_idx}")

    rows = []
    items = [(p, 0) for p in real] + [(p, 1) for p in fake]
    for i, (p, y) in enumerate(items, 1):
        try:
            u, v, _, _ = eng.score(load_rgb(p))
            group = p.parent.name if y == 1 else "real"
            rows.append((str(p), y, group, u, v))
        except Exception as e:
            print("تخطي", p.name, e)
        if i % 50 == 0:
            print(f"  {i}/{len(items)}")

    with open("outputs/scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label_fake", "group", "umm_fake", "v2_fake"])
        w.writerows(rows)

    y = np.array([r[1] for r in rows])
    groups = np.array([r[2] for r in rows])
    umm = np.array([r[3] for r in rows])
    v2 = np.array([r[4] for r in rows])

    print("\n=== AUC لكل نموذج (0.5 = عشوائي، أقل من 0.5 = مقلوب) ===")
    auc_umm, auc_v2 = roc_auc_score(y, umm), roc_auc_score(y, v2)
    print(f"umm : {auc_umm:.3f}")
    print(f"V2  : {auc_v2:.3f}")
    for name, a in (("umm", auc_umm), ("V2", auc_v2)):
        if a < 0.5:
            print(f"تحذير: {name} AUC أقل من 0.5. غالباً فهرس الفئة أو المعالجة خاطئة.")

    # دمج معايَر (تقييم بالـ cross-validation حتى لا نغش على نفس البيانات)
    X = np.column_stack([[logit(a) for a in umm], [logit(b) for b in v2]])
    clf = LogisticRegression(class_weight="balanced", C=1.0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    p_cv = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    auc_f = roc_auc_score(y, p_cv)
    print(f"الدمج (CV): {auc_f:.3f}")

    clf.fit(X, y)
    w_umm, w_v2 = clf.coef_[0]
    print(f"\nالأوزان المتعلمة: umm={w_umm:.2f}  V2={w_v2:.2f}  bias={clf.intercept_[0]:.2f}")
    if w_umm < 0 or w_v2 < 0:
        print("تحذير: وزن سالب يعني أن النموذج يعمل عكس المتوقع على بياناتك.")

    fpr, tpr, thr = roc_curve(y, p_cv)
    i_hi = max(0, np.searchsorted(fpr, 0.05, side="right") - 1)
    t_high = float(thr[i_hi])
    t_low = float(min(thr[np.argmax(tpr - fpr)], t_high))
    print(f"عتبة FAKE (إنذار كاذب 5%): {t_high:.3f}  | TPR = {tpr[i_hi]:.2%}")
    print(f"عتبة SUSPICIOUS: {t_low:.3f}")

    print("\n=== الأداء عند عتبة 0.5 لكل نموذج منفرداً ===")
    for name, s in (("umm", umm), ("V2", v2)):
        t, f = rates(y, s, 0.5)
        print(f"{name}: كشف المزيف {t:.1%} | حقيقية تُصنَّف مزيفة {f:.1%}")

    print("\n=== كشف المزيف حسب المصدر (بعد الدمج وعتبة FAKE) ===")
    for g in sorted(set(groups) - {"real"}):
        m = groups == g
        print(f"{g:20s} n={m.sum():4d}  TPR={(p_cv[m] >= t_high).mean():.1%}")

    CALIB_PATH.write_text(
        json.dumps(
            {"w_umm": float(w_umm), "w_v2": float(w_v2), "bias": float(clf.intercept_[0]),
             "t_low": t_low, "t_high": t_high, "auc_fused_cv": float(auc_f), "n": len(rows)},
            indent=2),
        encoding="utf-8")
    print(f"\nتم حفظ {CALIB_PATH.name}")

    print("\n=== الحكم ===")
    best_single = max(auc_umm, auc_v2)
    if auc_f < 0.85:
        print("لا تعتمده بعد: الأداء ضعيف على بياناتك. حسّن البيانات (انظر فلتر V3) أو بدّل النموذج.")
    elif auc_f < 0.95:
        print("مقبول كنموذج أولي للمشروع، بشرط ذكر حدوده بوضوح في العرض.")
    else:
        print("أداء قوي على بياناتك. وثّق مصدر الصور وحجم العينة في التقرير.")
    if auc_f <= best_single + 0.01:
        print("الدمج لا يضيف شيئاً فوق أفضل نموذج منفرد. الأبسط أن تعتمد الأفضل وحده.")


if __name__ == "__main__":
    main()