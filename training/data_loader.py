"""
Data loading utilities for Face Anti-Spoofing dataset
"""
import os
import cv2
import numpy as np
from tqdm import tqdm

def load_dataset(dataset_path, target_size=(128, 128)):
    """
    Load face anti-spoofing dataset from directory structure
    Expected structure:
    dataset/
    ├── train/
    │   ├── real/
    │   └── spoof/
    ├── val/
    │   ├── real/
    │   └── spoof/
    └── test/
        ├── real/
        └── spoof/
    """
    print(f"📂 Loading dataset from: {dataset_path}")
    
    data = []
    labels = []
    
    # Label mapping
    label_map = {'real': 0, 'spoof': 1}
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at {dataset_path}")
        return None, None
    
    # Load images from each split
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(dataset_path, split)
        
        if not os.path.exists(split_path):
            print(f"⚠️ Split {split} not found, skipping...")
            continue
            
        for label_name, label_val in label_map.items():
            label_path = os.path.join(split_path, label_name)
            
            if not os.path.exists(label_path):
                print(f"⚠️ Label path {label_path} not found, skipping...")
                continue
            
            # Get all image files
            image_files = [f for f in os.listdir(label_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            print(f"📁 Processing {split}/{label_name}: {len(image_files)} images")
            
            # Load and preprocess each image
            for image_file in tqdm(image_files, desc=f"{split}/{label_name}"):
                image_path = os.path.join(label_path, image_file)
                
                try:
                    # Load image
                    img = cv2.imread(image_path)
                    if img is None:
                        continue
                    
                    # Convert BGR to RGB
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Resize to target size
                    img_resized = cv2.resize(img_rgb, target_size)
                    
                    # Normalize pixel values
                    img_normalized = img_resized / 255.0
                    
                    data.append(img_normalized)
                    labels.append(label_val)
                    
                except Exception as e:
                    print(f"⚠️ Error loading {image_path}: {e}")
                    continue
    
    print(f"✅ Dataset loaded: {len(data)} images, {np.sum(np.array(labels)==0)} real, {np.sum(np.array(labels)==1)} spoof")
    
    return np.array(data), np.array(labels)

def preprocess_single_image(image_path, target_size=(128, 128)):
    """
    Preprocess a single image for prediction
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, target_size)
        img_normalized = img_resized / 255.0
        
        return img_normalized
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None