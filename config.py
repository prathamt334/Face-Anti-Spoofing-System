"""
Configuration settings for the Face Anti-Spoofing System
"""
import os

class Config:
    """Main configuration class"""
    # Flask settings
    SECRET_KEY = 'face_anti_spoofing_secret_key_2024'
    
    # File paths
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'static', 'models', 'anti_spoofing.h5')
    DATASET_PATH = os.path.join(BASE_DIR, 'datasets')
    
    # Model settings
    INPUT_SHAPE = (128, 128, 3)  # Input image dimensions
    BATCH_SIZE = 32
    EPOCHS = 10
    
    # Camera settings
    CAMERA_WIDTH = 640
    CAMERA_HEIGHT = 480
    
    # Detection thresholds
    CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence for "Real" classification