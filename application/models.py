"""
Machine Learning model handling for Face Anti-Spoofing
"""
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import os

class AntiSpoofingModel:
    """Handles face anti-spoofing model operations"""
    
    def __init__(self):
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.is_loaded = False
    
    def create_model(self, input_shape=(128, 128, 3)):
        """
        Create a CNN model for face anti-spoofing detection
        """
        print("Creating new anti-spoofing model...")
        
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Classifier
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(2, activation='softmax')  # 2 outputs: Real, Spoof
        ])
        
        # Compile the model
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        print("Model created successfully!")
        return model
    
    def load_model(self, model_path):
        """
        Load a pre-trained model from file
        """
        try:
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                self.is_loaded = True
                print(f"Model loaded successfully from {model_path}")
                return True
            else:
                print(f"Model file not found at {model_path}")
                return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def save_model(self, model_path):
        """
        Save the current model to file
        """
        if self.model:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.model.save(model_path)
            print(f"Model saved to {model_path}")
            return True
        return False
    
    def detect_faces(self, frame):
        """
        Detect faces in a frame using Haar Cascade
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        return faces
    
    def preprocess_face(self, face_roi, target_size=(128, 128)):
        """
        Preprocess face ROI for model prediction
        """
        # Resize to target size
        face_roi = cv2.resize(face_roi, target_size)
        # Normalize pixel values
        face_roi = face_roi / 255.0
        # Add batch dimension
        face_roi = np.expand_dims(face_roi, axis=0)
        return face_roi
    
    def predict(self, frame):
        """
        Perform anti-spoofing prediction on a frame
        Returns: processed_frame, result, confidence, color
        """
        if not self.is_loaded:
            return frame, "Model Not Loaded", 0.0, (255, 165, 0)  # Orange
        
        # Detect faces
        faces = self.detect_faces(frame)
        
        if len(faces) == 0:
            return frame, "No Face Detected", 0.0, (255, 255, 0)  # Yellow
        
        # Process each face
        for (x, y, w, h) in faces:
            try:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                # Preprocess for model
                processed_face = self.preprocess_face(face_roi)
                
                # Make prediction
                predictions = self.model.predict(processed_face, verbose=0)
                real_confidence = predictions[0][0]  # Confidence for "Real" class
                spoof_confidence = predictions[0][1]  # Confidence for "Spoof" class
                
                # Determine result
                if real_confidence > 0.7:  # Adjust threshold as needed
                    result = "REAL"
                    color = (0, 255, 0)  # Green
                    confidence = real_confidence
                else:
                    result = "SPOOF"
                    color = (0, 0, 255)  # Red
                    confidence = spoof_confidence
                
                # Draw bounding box and label
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{result} ({confidence:.2f})", 
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                return frame, result, confidence, color
                
            except Exception as e:
                print(f"Error processing face: {e}")
                continue
        
        return frame, "Processing Error", 0.0, (255, 0, 255)  # Purple

# Global model instance
anti_spoofing_model = AntiSpoofingModel()