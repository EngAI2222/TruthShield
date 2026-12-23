# 🛡️ TruthShield AI — Local Forensic Deepfake & AI-Image Detection System

**TruthShield AI** is an offline-first, edge-deployable computer vision and digital forensics system designed to detect AI-generated and manipulated images in real-world conditions (smartphone cameras, webcams, and compressed social media imagery).

Built with a strict **Quality Gate Engineering Methodology**, the system prioritizes low false-positive rates on authentic real-world photos while providing interpretable forensic visualizations.

---

## ✨ Key Features

- **100% Local & Offline Inference:** Powered by quantized ONNX Runtime (`CPUExecutionProvider`) with zero cloud API dependencies.
- **Role-Separated Dual-Model Pipeline:**
  - **Primary Decision Engine (`UMM Int8`):** Handles final authenticity scoring with calibrated thresholds (`t_low = 0.35`, `t_high = 0.50`).
  - **Visual Explanation Engine (`V2`):** Dedicated exclusively to generating **Occlusion Sensitivity Heatmaps** (`w_v2 = 0.0` in final decision to prevent false alarms).
- **Multi-Modal Digital Forensics Dashboard (`app.py`):**
  - Face Detection & Cropping
  - Occlusion Sensitivity Heatmap
  - **ELA** (Error Level Analysis) for compression anomalies
  - **FFT** (Fast Fourier Transform) frequency spectrum inspection
  - Pairwise Image Comparison & RTL Arabic Forensic Reporting
- **Rigorous Benchmarking (`compare_v4_benchmark.py`):** Automated external evaluation pipeline measuring `ROC-AUC`, `Accuracy`, `Precision`, `Recall`, `FPR`, `F1-Score`, and CPU latency.

---

## 📊 External Benchmark Results (144 Real-World Images)

Evaluated on an external, unseen dataset of **144 images** (`91 Real` from smartphone cameras, webcams, and WhatsApp; `53 Fake` from StyleGAN2, Diffusion models, and real-world deepfakes):

| Model | Role | Threshold | ROC-AUC | Accuracy | Precision | Recall | FPR | F1-Score | Avg Latency (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TruthShield (UMM Int8)`** | **Production Decision** | `0.50` | **0.9903** | **97.2%** | **98.0%** | **94.3%** | **1.1%** | **96.2%** | `696.6 ms` |
| **`V2 (Face Crop)`** | **Heatmap Only (`w=0.0`)** | `0.50` | `0.5317` | `47.9%` | `39.8%` | `81.1%` | `71.4%` | `53.4%` | `44.9 ms` |
| **`ConvNeXt-v4 (Full)`** | **Excluded (Gate 6)** | `0.50` | `0.5316` | `38.2%` | `37.3%` | `100.0%` | `97.8%` | `54.4%` | `305.9 ms` |
| **`ConvNeXt-v4 (Face)`** | **Excluded (Gate 6)** | `0.50` | `0.4450` | `47.2%` | `41.1%` | `100.0%` | `83.5%` | `58.2%` | `305.9 ms` |

### Decision Calibration (`config/calibration.json`)
```json
{
  "w_umm": 1.0,
  "w_v2": 0.0,
  "bias": 0.0,
  "t_low": 0.35,
  "t_high": 0.5
}
```
- `< 35%` → **`REAL`**
- `35% – 50%` → **`SUSPICIOUS`** (flagged for manual ELA/FFT inspection)
- `>= 50%` → **`FAKE`**

---

## 🧪 Engineering Case Study: Gate 6 & Domain Shift

During **Experiment `EXP-001`**, a custom `ConvNeXt-Tiny` model (`truthshield_convnext_v4.onnx`, `106.21 MB`) was trained and exported to ONNX:
- **Internal Validation (In-Domain):** Achieved **`ROC-AUC = 0.9895`** with fast CPU inference (`~306 ms`).
- **External Field Test (Out-of-Domain):** Performance collapsed to **`ROC-AUC = 0.5316`** with a **`97.8%` False Positive Rate** on authentic smartphone and webcam photos due to **Domain Shift**.
- **Gate 6 Decision:** The model was **rejected from production (`app.py`)** and retained solely as a documented benchmark case study, protecting production reliability (`FPR = 1.1%`).

---

## 📁 Project Structure

```text
TruthShield/
├── app.py                      # Main interactive forensic dashboard
├── truthshield_core.py         # Core ONNX inference, face cropping & fusion engine
├── compare_v4_benchmark.py     # External benchmark & Quality Gate evaluation script
├── config/
│   └── calibration.json        # Calibrated weights and decision thresholds
├── models/                     # Place ONNX models here (excluded from Git)
├── eval_data/                  # Local test images: real/ & fake/ (excluded from Git)
└── outputs/                    # Benchmark CSVs & exported reports (excluded from Git)
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR_USERNAME>/TruthShield.git
cd TruthShield
```

### 2. Install Dependencies
```bash
pip install numpy pillow opencv-python onnxruntime scikit-learn matplotlib
```

### 3. Download Models
Because ONNX weights exceed GitHub's standard file size limits, place the following files inside the `models/` directory before running:
- `models/truthshield_umm_int8.onnx` (Required — Primary engine)
- `models/truthshield_v2.onnx` (Required — Occlusion heatmap)
- `models/truthshield_convnext_v4.onnx` (Optional — For running `compare_v4_benchmark.py`)

### 4. Run the Application
```bash
python app.py
```

### 5. Run External Benchmark
```bash
python compare_v4_benchmark.py
```

---

## 🔮 Future Work (`EXP-002`)
- Retrain `ConvNeXt-Tiny` on multi-source real camera datasets (raw mobile photos, webcam captures, heavy JPEG/WhatsApp compression) paired with modern Diffusion & GAN generators to eliminate Domain Shift and leverage its `2.2x` speed advantage over `UMM`.
