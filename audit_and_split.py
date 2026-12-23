import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "eval_data"  # يجب أن يحتوي على real/ و fake/
OUT_DIR = ROOT / "outputs"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# أنماط اللواحق التي تضاف عند توليد نسخ متلاعبة حتى نجمعها مع صورتها الأصلية
TAMPER_SUFFIX_RE = re.compile(
    r"(_tampered_.*|_subtle_feathered_splice|_micro_warp_and_grain|_local_tone_shift_recompress|_dual_pass_jpeg_mask)$",
    re.IGNORECASE,
)


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> str:
    """بصمة بصرية (Perceptual dHash) لكشف الصور المتطابقة بصرياً حتى لو تغيّر حجمها أو ضغطها."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def extract_group_key(path: Path) -> str:
    """استخراج مفتاح المجموعة لمنع تسرب الصورة الأصلية ونسختها المعدّلة بين Train و Test."""
    stem = path.stem
    stem = re.sub(r"^\d{3}_", "", stem)  # إزالة الترقيم البادئ مثل 001_
    stem = TAMPER_SUFFIX_RE.sub("", stem)
    return stem.lower()


def audit_dataset(data_dir: Path):
    records = []
    corrupted = []
    md5_seen = defaultdict(list)
    dhash_seen = defaultdict(list)
    ext_stats = {"real": Counter(), "fake": Counter()}
    size_stats = {"real": [], "fake": []}

    for cls_name, label in (("real", 0), ("fake", 1)):
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            print(f"⚠️ المجلد غير موجود: {cls_dir}")
            continue

        files = sorted(p for p in cls_dir.rglob("*") if p.suffix.lower() in EXTS)
        for p in files:
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
                    dhash = compute_dhash(im)
                md5 = compute_md5(p)
            except Exception as e:
                corrupted.append({"path": str(p), "error": str(e)})
                continue

            sub_group = p.parent.name if cls_name == "fake" else "real"
            rec = {
                "path": str(p),
                "label": label,
                "class": cls_name,
                "source_group": sub_group,
                "leak_group": extract_group_key(p),
                "ext": p.suffix.lower(),
                "width": w,
                "height": h,
                "md5": md5,
                "dhash": dhash,
            }
            records.append(rec)
            md5_seen[md5].append(rec)
            dhash_seen[dhash].append(rec)
            ext_stats[cls_name][p.suffix.lower()] += 1
            size_stats[cls_name].append((w, h))

    # كشف التكرارات المتقاطعة بين real و fake (خطيرة جداً)
    cross_class_dups = []
    for h_val, items in dhash_seen.items():
        classes = {it["class"] for it in items}
        if len(classes) > 1:
            cross_class_dups.append({"dhash": h_val, "files": [it["path"] for it in items]})

    # إزالة التكرارات التامة (MD5) والمتقاطعة للاحتفاظ بعينة نظيفة
    bad_hashes = {d["dhash"] for d in cross_class_dups}
    clean_records = []
    kept_md5 = set()
    removed_dups = 0

    for rec in records:
        if rec["dhash"] in bad_hashes or rec["md5"] in kept_md5:
            removed_dups += 1
            continue
        kept_md5.add(rec["md5"])
        clean_records.append(rec)

    report = {
        "total_scanned": len(records) + len(corrupted),
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted[:20],
        "exact_or_cross_duplicates_removed": removed_dups,
        "cross_class_conflicts_count": len(cross_class_dups),
        "cross_class_conflicts_sample": cross_class_dups[:10],
        "clean_counts": {
            "real": sum(1 for r in clean_records if r["label"] == 0),
            "fake": sum(1 for r in clean_records if r["label"] == 1),
            "total": len(clean_records),
        },
        "extension_distribution": {k: dict(v) for k, v in ext_stats.items()},
        "avg_resolution": {
            cls: (
                [round(float(np.mean([s[0] for s in sizes])), 1), round(float(np.mean([s[1] for s in sizes])), 1)]
                if sizes else [0, 0]
            )
            for cls, sizes in size_stats.items()
        },
    }
    return clean_records, report


def group_aware_split(clean_records, train_ratio=0.70, val_ratio=0.15, seed=42):
    """تقسيم يحافظ على بقاء نفس leak_group في قسم واحد مع توازن الفئات."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in clean_records:
        groups[r["leak_group"]].append(r)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    total = len(clean_records)
    t_target = int(total * train_ratio)
    v_target = int(total * val_ratio)

    splits = {"train": [], "val": [], "test": []}
    for gk in group_keys:
        items = groups[gk]
        if len(splits["train"]) < t_target:
            splits["train"].extend(items)
        elif len(splits["val"]) < v_target:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)

    return splits


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_DIR.exists():
        print(f"❌ لم يُعثر على مجلد البيانات: {DATA_DIR}")
        return

    print("🔍 جاري تدقيق البيانات وفحص التكرارات والصيغ...")
    clean_records, report = audit_dataset(DATA_DIR)

    report_path = OUT_DIR / "dataset_audit_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ ملخص تدقيق البيانات (Gate 1) ================")
    print(f"إجمالي الصور المفحوصة : {report['total_scanned']}")
    print(f"صور تالفة              : {report['corrupted_count']}")
    print(f"تكرارات/تعارضات حُذفت : {report['exact_or_cross_duplicates_removed']}")
    print(f"تعارضات بين Real/Fake : {report['cross_class_conflicts_count']}")
    print(f"الصور النظيفة الجاهزة : Real={report['clean_counts']['real']} | Fake={report['clean_counts']['fake']}")
    print(f"توزيع الصيغ            : {report['extension_distribution']}")
    print(f"متوسط الأبعاد (W, H)   : {report['avg_resolution']}")

    if report["clean_counts"]["total"] == 0:
        print("❌ لا توجد صور نظيفة للتقسيم.")
        return

    splits = group_aware_split(clean_records)
    manifest_path = OUT_DIR / "split_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "label_fake", "class", "source_group", "leak_group"])
        for split_name, items in splits.items():
            for r in items:
                w.writerow([split_name, r["path"], r["label"], r["class"], r["source_group"], r["leak_group"]])

    print("\n================ ملخص التقسيم الآمن (Gate 2) ================")
    for split_name, items in splits.items():
        n_real = sum(1 for r in items if r["label"] == 0)
        n_fake = sum(1 for r in items if r["label"] == 1)
        print(f"{split_name:5s} -> Total: {len(items):4d} (Real: {n_real:4d} | Fake: {n_fake:4d})")

    print(f"\n✅ تم حفظ تقرير التدقيق في: {report_path}")
    print(f"✅ تم حفظ جدول التقسيم في : {manifest_path}")


if __name__ == "__main__":
    main()