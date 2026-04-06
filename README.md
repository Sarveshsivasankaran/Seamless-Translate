# SeamlessTranslate 🌐

A professional, high-performance web translation and transcription suite powered by Meta's **[SeamlessM4T](https://huggingface.co/facebook/hf-seamless-m4t-medium)**. This version features a senior-grade refactored FastAPI backend and a premium, glassmorphism-inspired dark UI.

---

## ✨ Features

- **Multi-Modal Translation** — Seamlessly translate text or audio across 100+ languages.
- **Microphone Integration** — Real-time speech recognition synchronized with your source language.
- **Intelligent TTS (Sound)** — Accurate audio playback using BCP-47 language mappings for native accents.
- **Senior Backend Architecture** — Thread-safe `ModelManager`, lazy-loading, and adaptive precision (FP16/FP32).
- **Security-First** — Fully compliant with modern PyTorch security standards (CVE-2025-32434).
- **Premium UI** — Animated mesh backgrounds, glassmorphism components, and a mobile-responsive layout.

---

## 🏗️ Project Structure

```text
Day-3/
├── main.py            # Senior-grade FastAPI backend (ModelManager + REST API)
├── requirements.txt   # Python dependencies
├── index.html         # Premium Frontend (serves from root or /static)
└── README.md          # Documentation
```

---

## 🛠️ Quick Start

### 1. Environment Setup
We recommend using Python 3.10+ and a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate
```

### 2. Install Dependencies
This project requires **PyTorch 2.6.0+** for security.

```bash
# CPU Version (Standard)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# GPU Version (Optional but recommended for speed)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Launch the Engine
```bash
python main.py
```
*Note: On the first run, the model (~5GB) will be downloaded from Hugging Face.*

---

## 🌐 API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive UI |
| `GET` | `/health` | System status and memory check |
| `POST` | `/translate` | High-fidelity text-to-text translation |
| `POST` | `/transcribe` | S2TT (Speech-to-Translated-Text) |
| `GET` | `/languages` | Dynamic list of 100+ supported languages |

---

## 💻 Hardware Requirements

| Setup | RAM / VRAM | Performance |
| :--- | :--- | :--- |
| **Standard Laptop** | 8 GB - 16 GB RAM | Fast (~2s - 5s per translation) |
| **Consumer GPU** | 6 GB+ VRAM | Instant (~0.5s - 1s) |
| **Production Server**| 16 GB+ Dedicated | High-throughput ready |

---

## ☁️ Deployment Suggestions

### 1. Hugging Face Spaces (Recommended)
The most "native" way to deploy. Use a **Docker** template.
- **Pros**: Free tier available, built-in support for Transformers, easy GPU upgrades.
- **Setup**: Create a new Space, select Docker, and push your code.

### 2. Render / Railway
Best for pure API deployments.
- **Pros**: Automatic Git deployments, easy domain mapping.
- **Note**: Ensure you select an instance with at least **8GB RAM** to accommodate the SeamlessM4T model weights.

### 3. DigitalOcean Droplet / AWS EC2
For full control.
- **Pros**: Dedicated resources, no "cold starts" like serverless.
- **Setup**: Use a Linux VPS with an Nginx reverse proxy. 16GB RAM is recommended for production stability.

### 4. Google Cloud Run
Serverless with massive scale.
- **Pros**: Only pay when people use the app, can scale to 0.
- **Warning**: High "cold start" times (30s+) while the model loads into memory on the first request.

---

## 📋 License
This project is for educational use. The underlying model is subject to [Meta's Research License](https://huggingface.co/facebook/hf-seamless-m4t-medium).
"# Seamless-Translate" 
