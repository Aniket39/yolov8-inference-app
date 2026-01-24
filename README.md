<div align="center">

# 🎯 YOLOv8 Image Inference App

### A complete end-to-end YOLOv8 image inference application with an interactive Streamlit UI

![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue?style=for-the-badge&logo=yolo)
![Python](https://img.shields.io/badge/Python-3.8+-yellow?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-AI-green?style=for-the-badge)

---

**Load trained models • Run inference • Visualize detections • Deploy with ease**

[Features](#-features) • [Architecture](#-project-architecture) • [Setup](#️-setup-instructions) • [Usage](#-usage)

</div>

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🔍 Core Capabilities
- **YOLOv8 Model Inference** on images
- **Real-time Object Detection** with bounding boxes
- **Streamlit Web Interface** for easy interaction
- **Modular Code Structure** for maintainability

</td>
<td width="50%">

### ⚡ Configurable Parameters
- **Confidence Threshold** adjustment
- **IoU Threshold** tuning
- **Maximum Detections** control
- **Visual Customization** options

</td>
</tr>
</table>

---

## 🏗️ Project Architecture

```
yolov8-inference-app/
│
├── 📱 app.py                 # Streamlit UI
├── 🧠 inference.py           # Model loading & inference
├── 🎨 visualize.py           # Bounding box drawing
├── 🧪 test.py                # CLI inference test
├── 📋 requirements.txt       # Python dependencies
│
└── 📂 sample_images/
    └── test.jpg
```

---

## ⚙️ Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/yolov8-inference-app.git
cd yolov8-inference-app
```

**2. Create virtual environment**
```bash
python -m venv venv
```

**3. Activate environment**

- **Windows:**
  ```bash
  venv\Scripts\activate
  ```
- **macOS/Linux:**
  ```bash
  source venv/bin/activate
  ```

**4. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### Command Line Inference

Run inference via CLI:

```bash
python test.py
```

**Output:** Detection results saved to `outputs/output.jpg`

### Web Application

Launch the Streamlit interface:

```bash
streamlit run app.py
```

**Access at:** `http://localhost:8501`

### Streamlit Features

1. 📤 **Upload** an image (JPG, PNG, JPEG)
2. 🎚️ **Adjust** detection parameters
   - Confidence threshold
   - IoU threshold
   - Maximum detections
3. 👁️ **View** results instantly with bounding boxes

---

## 🔧 Model Details

| Property | Value |
|----------|-------|
| **Model** | YOLOv8 (Ultralytics) |
| **Format** | `best.pt` |
| **Task** | Image-based object detection |
| **Framework** | PyTorch |

---

## 🎓 Engineering Highlights

- ✅ **Modular Architecture** — Separation of inference, visualization, and UI logic
- ✅ **Production-Ready** — Proper handling of temporary uploaded files
- ✅ **Git Best Practices** — Comprehensive `.gitignore` configuration
- ✅ **Clean Code** — Well-documented and maintainable codebase
- ✅ **Scalable Design** — Easy to extend with new features

---

## 📊 Sample Output

```
Detections: 5 objects found
├── person (0.94 confidence)
├── car (0.89 confidence)
├── bicycle (0.87 confidence)
├── dog (0.82 confidence)
└── backpack (0.76 confidence)
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👨‍💻 Author

**Aniket Singh**

*YOLOv8 • Computer Vision • Streamlit*

[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/Aniket39)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://linkedin.com/in/aniket15)

---

<div align="center">

### ⭐ Star this repo if you find it useful!

**Made with ❤️ and YOLOv8**

</div>
