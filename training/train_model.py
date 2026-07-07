"""
Model training script for Face Anti-Spoofing System
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
from application.models import AntiSpoofingModel
from config import Config

def create_dummy_training_data(num_samples=1000):
    """
    Create dummy training data for demonstration
    In production, replace with actual dataset loading
    """
    print("📊 Creating training data...")
    
    # Generate random images (replace with real dataset loading)
    X_train = np.random.rand(num_samples, *Config.INPUT_SHAPE).astype(np.float32)
    y_train = np.random.randint(0, 2, size=(num_samples,))
    
    # Split into train/validation
    split_idx = int(0.8 * num_samples)
    X_tr = X_train[:split_idx]
    y_tr = y_train[:split_idx]
    X_val = X_train[split_idx:]
    y_val = y_train[split_idx:]
    
    print(f"✅ Training data created: {len(X_tr)} training, {len(X_val)} validation samples")
    return (X_tr, y_tr), (X_val, y_val)

def train_anti_spoofing_model():
    """
    Main training function for the anti-spoofing model
    """
    print("🎯 Starting Face Anti-Spoofing Model Training...")
    print("=" * 50)
    
    try:
        # Initialize model
        model_handler = AntiSpoofingModel()
        
        # Create model architecture
        model = model_handler.create_model(Config.INPUT_SHAPE)
        
        # Display model summary
        print("📋 Model Architecture:")
        model.summary()
        
        # Create training data
        (X_train, y_train), (X_val, y_val) = create_dummy_training_data()
        
        # Define callbacks for better training
        callbacks = [
            ModelCheckpoint(
                Config.MODEL_PATH,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        print("🔧 Starting model training...")
        
        # Train the model
        history = model.fit(
            X_train, y_train,
            batch_size=Config.BATCH_SIZE,
            epochs=Config.EPOCHS,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate the model
        print("📈 Evaluating model performance...")
        test_loss, test_accuracy, test_precision, test_recall = model.evaluate(
            X_val, y_val, verbose=0
        )
        
        # Print results
        print("=" * 50)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print(f"📊 Final Validation Accuracy: {test_accuracy:.4f}")
        print(f"📊 Final Validation Loss: {test_loss:.4f}")
        print(f"📊 Precision: {test_precision:.4f}")
        print(f"📊 Recall: {test_recall:.4f}")
        print(f"💾 Model saved to: {Config.MODEL_PATH}")
        print("=" * 50)
        
        # Plot training history (optional)
        plot_training_history(history)
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        return False

def plot_training_history(history):
    """
    Plot training history for visualization
    """
    try:
        plt.figure(figsize=(12, 4))
        
        # Plot accuracy
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Save plot
        plt.tight_layout()
        plots_dir = os.path.join('static', 'images')
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, 'training_history.png'))
        plt.close()
        
        print("📊 Training history plot saved.")
        
    except Exception as e:
        print(f"⚠️ Could not create training plots: {e}")

if __name__ == "__main__":
    # Run training when script is executed directly
    train_anti_spoofing_model()