"""
Utility functions for the Face Anti-Spoofing System
"""
import cv2
import numpy as np
import os
from datetime import datetime

def create_dummy_dataset(output_dir="datasets/dummy", num_samples=200):
    """
    Create a dummy dataset for demonstration purposes
    In production, replace with real dataset loading
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Creating dummy dataset in {output_dir}")
    
    # This is just for demo - in real project, load actual dataset
    return True

def generate_timestamp():
    """Generate current timestamp string"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def allowed_file(filename, allowed_extensions={'png', 'jpg', 'jpeg'}):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def save_uploaded_file(file, upload_folder):
    """Save uploaded file securely"""
    if file and allowed_file(file.filename):
        filename = f"upload_{generate_timestamp().replace(':', '').replace(' ', '_')}.jpg"
        file_path = os.path.join(upload_folder, filename)
        file.save(file_path)
        return file_path
    return None