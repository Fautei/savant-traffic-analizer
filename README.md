# Savant-based Traffic Analyzer

This application suite demonstrates high-performance, GPU-accelerated traffic analysis pipelines built on the [Savant framework](https://github.com/insight-platform/Savant). The system supports real-time video analytics using NVIDIA DeepStream and TensorRT technologies.

## 🚘 Features

### 1. Car Detection and Classification

### 2. License Plate Recognition (LPR)

### 3. Traffic Metering

![Traffic analisis](assets/traffic-analizer.webp)

## ✅ Supported Platforms

- **NVIDIA Turing / Ampere GPUs**
- **NVIDIA Jetson Orin family**

---

## ⚙️ Getting Started

### Prerequisites

```bash
git clone https://github.com/insight-platform/Savant.git
cd Savant
git lfs pull
./utils/check-environment-compatible
```

> 🧠 Configure Ubuntu 22.04 for Savant pipelines:  
> [Runtime Configuration Guide](https://insight-platform.github.io/Savant/develop/getting_started/0_configure_prod_env.html)

---

## 🚀 Run a Demo

Module includes x86 and Jetson launch options.

### Launch

```bash

# Launch
docker compose -f docker-compose.x86.yml up
# or Jetson:
docker compose -f docker-compose.l4t.yml up
```

Access:
- RTSP: `rtsp://127.0.0.1:554/stream/video`
- LL-HLS: `http://127.0.0.1:888/stream/video`
- Grafana Dashboard: [http://127.0.0.1:3000](http://127.0.0.1:3000)  
  Login: `admin` / `admin`

---

## 🔮 Future Plans

Currently working on expanding the capabilities of the Traffic Analyzer suite. Upcoming enhancements include:

- **Custom Vehicle Recognition Model**  
  A unified deep learning model for simultaneous classification of:
  - **Vehicle make**
  - **Vehicle model**
  - **Vehicle type**

This model will be optimized for deployment within the Savant framework using TensorRT and will support fine-tuning on domain-specific datasets.

Stay tuned for updates and community contribution opportunities!

---

## 📄 License

MIT License  
© 2025 Insight Platform