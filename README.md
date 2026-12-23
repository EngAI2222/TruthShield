<!--
╔══════════════════════════════════════════════════════════════════════╗
║                                                                      ║
║   🛡️  TruthShield AI — Local Forensic Deepfake Detection System      ║
║   درع الحقيقة AI — نظام جنائي محلي لكشف الصور المزيفة بالذكاء الاصطناعي ║
║                                                                      ║
║   Offline-First, Edge-Deployable Computer Vision & Forensics         ║
║   Powered by Quantized ONNX Runtime + Quality Gate Methodology       ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
-->

<div align="center">

# 🛡️ TruthShield AI
### درع الحقيقة AI — نظام التحليل الجنائي وكشف التزييف العميق محلياً

<p align="center">
  <strong>نظام رؤية حاسوبية وتحليل جنائي محلي 100% — يكشف الصور المولّدة والمتلاعبة بالذكاء الاصطناعي</strong><br/>
  <em>Zero Cloud. 99.03% ROC-AUC. 1.1% False Positive Rate. 100% Privacy.</em>
</p>

<!-- Primary Badges -->
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.23.2-005CED?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Metrics-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

<!-- Benchmark & Status Badges -->
[![ROC-AUC](https://img.shields.io/badge/External_ROC--AUC-99.03%25-10B981?style=for-the-badge)](#-نتائج-التقييم-الخارجي-144-صورة-واقعية)
[![FPR](https://img.shields.io/badge/False_Positive_Rate-1.1%25-22C55E?style=for-the-badge)](#-نتائج-التقييم-الخارجي-144-صورة-واقعية)
[![Offline First](https://img.shields.io/badge/Offline_First-100%25-0EA5E9?style=for-the-badge)](#-الخصوصية-والأمان)
[![Quality Gates](https://img.shields.io/badge/Quality_Gates-6%2F6_Passed-8B5CF6?style=for-the-badge)](#-دراسة-حالة-هندسية-بوابة-الجودة-gate-6-واختلاف-المجال)
[![Made in Yemen](https://img.shields.io/badge/Made_in-Yemen-DC2626?style=for-the-badge)](https://en.wikipedia.org/wiki/Yemen)

<!-- Language Switcher -->
<p align="center">
  <strong>🇾🇪 العربية</strong> · <a href="#-english-version">🇬🇧 English</a>
</p>

</div>

---

## 📚 جدول المحتويات

- [نظرة عامة](#-نظرة-عامة)
- [الميزات الرئيسية](#-الميزات-الرئيسية)
- [معمارية النظام وفصل الأدوار](#-معمارية-النظام-وفصل-الأدوار)
- [نتائج التقييم الخارجي (144 صورة واقعية)](#-نتائج-التقييم-الخارجي-144-صورة-واقعية)
- [دراسة حالة هندسية: بوابة الجودة (Gate 6) واختلاف المجال](#-دراسة-حالة-هندسية-بوابة-الجودة-gate-6-واختلاف-المجال)
- [معايرة القرار (Calibration)](#-معايرة-القرار-calibration)
- [هيكلة المشروع](#-هيكلة-المشروع)
- [البدء السريع والتثبيت](#-البدء-السريع-والتثبيت)
- [الخصوصية والأمان](#-الخصوصية-والأمان)
- [خارطة الطريق (EXP-002)](#-خارطة-الطريق-exp-002)
- [English Version](#-english-version)

---

## 🎯 نظرة عامة

**TruthShield AI** هو نظام محلي متكامل للرؤية الحاسوبية والتحليل الجنائي الرقمي، صُمّم لكشف الصور المولّدة بالذكاء الاصطناعي (GANs & Diffusion) والصور المتلاعبة في ظروف الاستخدام الواقعي (كاميرات الهواتف، كاميرات الحاسوب، وصور واتساب المضغوطة).

بُني النظام وفق **منهجية بوابات الجودة الهندسية (6 Quality Gates)** لضمان عدم الوقوع في فخ الدقة المخبرية الوهمية، وتحقيق أقل معدل إنذار كاذب ممكن على الصور الحقيقية.

### 💡 لماذا TruthShield AI؟

| التحدي في أنظمة الكشف التقليدية | حل TruthShield AI |
| :--- | :--- |
| ⚠️ الاعتماد على خوادم سحابية (انتهاك خصوصية الصور) | ✅ **محلي 100%** — يعمل عبر ONNX Runtime على المعالج (CPU) بدون إنترنت |
| ⚠️ ارتفاع الإنذارات الكاذبة على صور الهواتف الحقيقية | ✅ **معدل إنذار كاذب 1.1% فقط** على 91 صورة هاتف وكاميرا حقيقية |
| ⚠️ قرار "صندوق أسود" بلا تفسير للمستخدم | ✅ **تحليل جنائي بصري متكامل** (`Occlusion Heatmap` + `ELA` + `FFT`) |
| ⚠️ دمج نماذج ضعيفة يفسد دقة النظام الفعلي | ✅ **فصل صارم للأدوار** (`w_umm = 1.0`, `w_v2 = 0.0`) + **بوابة الجودة 6** |
| ⚠️ عدم وجود اختبار ميداني موثّق | ✅ **سكربت قياس آلي** (`compare_v4_benchmark.py`) يوثّق الأداء على 144 صورة |

---

## ✨ الميزات الرئيسية

### 🧠 استدلال محلي فائق الكفاءة
- **محرك ONNX مكمّم (`Int8`):** يعمل محلياً عبر `CPUExecutionProvider` دون الحاجة إلى كرت شاشة خارجي أو اتصال بالإنترنت.
- **دقة ميدانية عالية:** حقق **`99.03% ROC-AUC`** ودقة **`97.2%`** و **`F1-Score = 96.2%`** في الاختبار الخارجي.

### 🔬 لوحة التحليل الجنائي الرقمي (`app.py`)
| الأداة الجنائية | الوظيفة |
| :--- | :--- |
| **كشف الوجه والقصّ الآلي** | تحديد منطقة الوجه تلقائياً للتحليل الدقيق |
| **Occlusion Sensitivity Heatmap** | خريطة حرارية توضّح المناطق التي أثّرت في قرار التزييف |
| **ELA (Error Level Analysis)** | كشف فروقات ضغط JPEG والتعديلات الموضعية (Photoshop) |
| **FFT (Fast Fourier Transform)** | فحص الطيف الترددي لكشف بصمات التوليد الصناعي |
| **المقارنة الثنائية والتقارير** | مقارنة صورتين جنباً إلى جنب وتصدير تقارير عربية منسّقة (RTL) |

---

## 🏗️ معمارية النظام وفصل الأدوار

| النموذج | الملف | الدور في النظام | الوزن في القرار |
| :--- | :--- | :--- | :---: |
| **`UMM (Int8)`** | `truthshield_umm_int8.onnx` | **محرك القرار الرئيسي** في الإنتاج (`app.py`) | **`1.0`** |
| **`V2 (Face Crop)`** | `truthshield_v2.onnx` | **التفسير البصري فقط** (توليد خريطة `Occlusion Heatmap`) | **`0.0`** |
| **`ConvNeXt-v4`** | `truthshield_convnext_v4.onnx` | **دراسة حالة بحثية (`EXP-001`)** — مستبعد من الإنتاج عبر Gate 6 | **خارج الإنتاج** |

---

## 📊 نتائج التقييم الخارجي (144 صورة واقعية)

تم تقييم النظام على مجموعة اختبار خارجية لم يرها النموذج أثناء التدريب مكوّنة من **144 صورة** (`91` صورة حقيقية من كاميرات هواتف، كاميرات لابتوب، وواتساب + `53` صورة مزيفة من StyleGAN2، نماذج Diffusion، وحالات تزييف واقعية):

| النموذج | الدور | العتبة | `ROC-AUC` | الدقة (`Acc`) | `Precision` | `Recall` | الإنذار الكاذب (`FPR`) | `F1-Score` | زمن الفحص (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TruthShield (UMM Int8)`** | **محرك الإنتاج** | `0.50` | **0.9903** | **97.2%** | **98.0%** | **94.3%** | **1.1%** | **96.2%** | `696.6 ms` |
| **`V2 (Face Crop)`** | **خريطة حرارية فقط** | `0.50` | `0.5317` | `47.9%` | `39.8%` | `81.1%` | `71.4%` | `53.4%` | `44.9 ms` |
| **`ConvNeXt-v4 (Full)`** | **مرفوض (Gate 6)** | `0.50` | `0.5316` | `38.2%` | `37.3%` | `100.0%` | `97.8%` | `54.4%` | `305.9 ms` |
| **`ConvNeXt-v4 (Face)`** | **مرفوض (Gate 6)** | `0.50` | `0.4450` | `47.2%` | `41.1%` | `100.0%` | `83.5%` | `58.2%` | `305.9 ms` |

---

## 🧪 دراسة حالة هندسية: بوابة الجودة (Gate 6) واختلاف المجال

خلال التجربة **`EXP-001`**، تم تدريب نموذج **`ConvNeXt-Tiny`** مخصص وتصديره بصيغة **`ONNX` (`106.21 MB`)**:
- **الاختبار الداخلي (In-Domain):** حقق أداءً ظاهرياً مبهراً (**`ROC-AUC = 0.9895`**) بسرعة استدلال عالية (`306 ms`).
- **الاختبار الخارجي الميداني (Out-of-Domain):** انهار الأداء إلى **`ROC-AUC = 0.5316`** وارتفع الإنذار الكاذب إلى **`97.8%`** على صور الهواتف الحقيقية بسبب ظاهرة **اختلاف المجال (Domain Shift)**.
- **قرار بوابة الجودة (`Gate 6`):** تم **رفض دمج `ConvNeXt-v4` في `app.py`** والإبقاء على **`UMM (Int8)`** كمحرك إنتاج رئيسي؛ حمايةً لموثوقية النظام وتوثيقاً لمنهجية التحقق الصارمة.

---

## ⚙️ معايرة القرار (Calibration)

يتم التحكم في منطق الدمج والعتبات عبر الملف `config/calibration.json`:

```json
{
  "w_umm": 1.0,
  "w_v2": 0.0,
  "bias": 0.0,
  "t_low": 0.35,
  "t_high": 0.50
}
```

- **أقل من `35%`** ← **`REAL`** (صورة حقيقية)
- **بين `35%` و `50%`** ← **`SUSPICIOUS`** (مشتبه بها — يُنصح بفحص `ELA` و `FFT`)
- **`50%` فأعلى** ← **`FAKE`** (صورة مزيفة / مولّدة بالذكاء الاصطناعي)

---

## 📁 هيكلة المشروع

```text
TruthShield/
├── app.py                      # الواجهة الرئيسية ولوحة التحليل الجنائي
├── truthshield_core.py         # محرك الاستدلال ONNX وكشف الوجوه والمعايرة
├── compare_v4_benchmark.py     # سكربت الاختبار الخارجي وبوابة الجودة (Gate 6)
├── evaluate_models.py          # أدوات تقييم النماذج وحساب المقاييس
├── audit_and_split.py          # سكربت التدقيق وتقسيم البيانات الآمن (Gate 1 & 2)
├── build_hard_test_set.py      # بناء مجموعة اختبارات التلاعب الصعب
├── requirements.txt            # المكتبات المطلوبة بإصداراتها الدقيقة
├── config/
│   └── calibration.json        # أوزان النماذج وعتبات القرار المعايرة
├── models/                     # مجلد نماذج ONNX (مستبعد من Git لحجمه الكبير)
├── eval_data/                  # مجلد صور الاختبار real/ و fake/ (مستبعد للخصوصية)
└── outputs/                    # تقارير CSV والنتائج المصدّرة (مستبعد من Git)
```

---

## 🚀 البدء السريع والتثبيت

### 1. استنساخ المستودع
```bash
git clone [https://github.com/EngAI2222/TruthShield.git](https://github.com/EngAI2222/TruthShield.git)
cd TruthShield
```

### 2. تثبيت المكتبات
```bash
pip install -r requirements.txt
```

### 3. تجهيز ملفات النماذج (ONNX)
نظراً لأن أحجام ملفات النماذج تتجاوز حد GitHub القياسي (`100 MB`)، ضع ملفات النماذج داخل مجلد `models/` قبل التشغيل:
- `models/truthshield_umm_int8.onnx` *(مطلوب — المحرك الرئيسي)*
- `models/truthshield_v2.onnx` *(مطلوب — الخريطة الحرارية)*
- `models/truthshield_convnext_v4.onnx` *(اختياري — لتشغيل سكربت المقارنة `compare_v4_benchmark.py`)*

### 4. تشغيل التطبيق
```bash
python app.py
```

### 5. تشغيل الاختبار الخارجي (Benchmark)
```bash
python compare_v4_benchmark.py
```

---

## 🔒 الخصوصية والأمان

- ✅ **لا يتم إرسال أي صورة لأي خادم خارجي** — كامل المعالجة تتم محلياً على جهاز المستخدم.
- ✅ **حماية البيانات الشخصية في المستودع:** تم استبعاد مجلدات الصور (`eval_data/`) والمخرجات (`outputs/`) عبر `.gitignore`.

---

## 🔮 خارطة الطريق (`EXP-002`)

- إعادة تدريب **`ConvNeXt-Tiny`** على مجموعة بيانات متعددة المصادر (صور كاميرا وهاتف خام + ضغط واتساب + مولّدات Diffusion و GAN حديثة) لسد فجوة **Domain Shift** والاستفادة من تفوّقه في السرعة (`2.2×` أسرع من `UMM`).

---

## 🇬🇧 English Version

**TruthShield AI** is a 100% offline, local forensic deepfake & AI-image detection system built with quantized **ONNX Runtime** and a strict **6-Gate Quality Engineering Methodology**.

- **Production Engine (`UMM Int8`):** Achieved **`99.03% ROC-AUC`**, **`97.2% Accuracy`**, **`96.2% F1-Score`**, and **`1.1% FPR`** across **144 unseen real-world images** (`91 Real`, `53 Fake`).
- **Role-Separated Architecture:** `UMM` drives the calibrated decision (`w_umm=1.0`, `t_low=0.35`, `t_high=0.50`), while `V2` (`w_v2=0.0`) provides **Occlusion Sensitivity Heatmaps** alongside **ELA** and **FFT** forensic analysis.
- **Gate 6 Case Study (`Domain Shift`):** Custom `ConvNeXt-v4` achieved `98.95%` internal AUC but dropped to `53.16%` external AUC (`97.8% FPR`) on smartphone photos, so it was scientifically rejected from `app.py` and documented as `EXP-001`.

<div align="center">
  <sub>Built with rigor in Sana'a, Yemen 🇾🇪 — <strong>TruthShield AI</strong></sub>
</div>
