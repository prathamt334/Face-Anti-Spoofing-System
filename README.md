# Face Anti-Spoofing System

An advanced biometric security system that detects and prevents face spoofing attacks using deep learning and computer vision.

## 🚀 Features

- **Real-time Detection**: Live camera feed analysis with sub-second response
- **Multi-Attack Protection**: Defense against photos, videos, and 3D masks
- **High Accuracy**: 95%+ detection accuracy
- **Web Interface**: User-friendly Flask-based dashboard
- **Model Training**: Built-in training interface with progress tracking
- **Performance Analytics**: Detailed metrics and visualization

## 🛠️ Technology Stack

### Backend
- **Framework**: Flask 2.3.3
- **Machine Learning**: TensorFlow 2.13.0, Keras
- **Computer Vision**: OpenCV 4.8.1
- **Data Processing**: NumPy, Pandas

### Frontend
- **UI Framework**: Bootstrap 5.1.3
- **Icons**: Font Awesome 6.0
- **Charts**: Matplotlib, Custom CSS visualizations
- **JavaScript**: Vanilla JS with Fetch API

### Model Architecture
- **Base Model**: MobileNetV2
- **Input Size**: 128x128x3
- **Classes**: 2 (Real, Spoof)
- **Parameters**: ~2.3 Million

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd face_anti_spoofing_project