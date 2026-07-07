"""
All routes for the Face Anti-Spoofing web application
"""
from flask import (Blueprint, render_template, Response, request, 
                   jsonify, flash, redirect, url_for, session)
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image

from application.models import anti_spoofing_model
from application.utils import generate_timestamp, save_uploaded_file
from config import Config

# Create blueprint
main_bp = Blueprint('main', __name__)

# Global variables for camera
camera = None
detection_active = False

@main_bp.route('/')
def index():
    """Homepage - Introduction to the system"""
    return render_template('index.html', 
                         model_loaded=anti_spoofing_model.is_loaded,
                         title="Home - Face Anti-Spoofing System")

@main_bp.route('/dashboard')
def dashboard():
    """Main dashboard with system overview"""
    stats = {
        'model_status': 'Loaded' if anti_spoofing_model.is_loaded else 'Not Loaded',
        'detections_today': 150,
        'accuracy': '95.2%',
        'false_positive_rate': '2.1%'
    }
    return render_template('dashboard.html', 
                         stats=stats,
                         title="Dashboard - Face Anti-Spoofing")

@main_bp.route('/live-detection')
def live_detection():
    """Real-time face anti-spoofing detection page"""
    return render_template('live_detection.html',
                         model_loaded=anti_spoofing_model.is_loaded,
                         title="Live Detection")

@main_bp.route('/train-model')
def train_model_page():
    """Model training interface"""
    return render_template('train_model.html',
                         title="Train Model")

@main_bp.route('/results')
def results():
    """Results and analytics page"""
    # Demo data - replace with actual results in production
    performance_data = {
        'accuracy': 95.2,
        'precision': 94.8,
        'recall': 95.5,
        'f1_score': 95.1
    }
    
    confusion_matrix = {
        'true_real': 480,
        'true_spoof': 465,
        'false_real': 15,
        'false_spoof': 20
    }
    
    return render_template('results.html',
                         performance=performance_data,
                         confusion_matrix=confusion_matrix,
                         title="Results & Analytics")

@main_bp.route('/about')
def about():
    """About page with project information"""
    team_members = [
        {'name': 'Pratham Tatkundwar', 'role': 'Lead Developer', 'id': '47'},
        {'name': 'Om Sawarkar', 'role': 'ML Engineer', 'id': '42'},
        {'name': 'Kalyanee Lavhale', 'role': 'Data Scientist', 'id': '28'}
    ]
    
    return render_template('about.html',
                         team=team_members,
                         guide='Mr. Moreshwar Mahale',
                         title="About the Project")

# API Routes
@main_bp.route('/api/load-model', methods=['POST'])
def load_model():
    """API endpoint to load the pre-trained model"""
    try:
        success = anti_spoofing_model.load_model(Config.MODEL_PATH)
        if success:
            return jsonify({
                'status': 'success',
                'message': 'Model loaded successfully!'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to load model. Please train the model first.'
            })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Error loading model: {str(e)}'
        })

@main_bp.route('/api/start-training', methods=['POST'])
def start_training():
    """API endpoint to start model training"""
    try:
        # Import training module
        from training.train_model import train_anti_spoofing_model
        
        # Start training (in production, run this in background)
        result = train_anti_spoofing_model()
        
        if result:
            return jsonify({
                'status': 'success',
                'message': 'Model training completed successfully!'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Model training failed. Check the console for details.'
            })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Training error: {str(e)}'
        })

@main_bp.route('/video-feed')
def video_feed():
    """Video streaming route for real-time detection"""
    def generate_frames():
        global camera, detection_active
        
        camera = cv2.VideoCapture(0)
        detection_active = True
        
        while detection_active:
            success, frame = camera.read()
            if not success:
                break
            
            # Perform anti-spoofing detection
            if anti_spoofing_model.is_loaded:
                frame, result, confidence, color = anti_spoofing_model.predict(frame)
            else:
                # Show demo mode
                frame, _, _, _ = anti_spoofing_model.predict(frame)
                cv2.putText(frame, "DEMO MODE - Load Model for Real Detection", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        if camera:
            camera.release()
    
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@main_bp.route('/api/stop-detection', methods=['POST'])
def stop_detection():
    """API endpoint to stop real-time detection"""
    global detection_active, camera
    detection_active = False
    if camera:
        camera.release()
        camera = None
    return jsonify({'status': 'success', 'message': 'Detection stopped'})

@main_bp.route('/api/upload-image', methods=['POST'])
def upload_image():
    """API endpoint for image upload and detection"""
    if 'image' not in request.files:
        return jsonify({'status': 'error', 'message': 'No image uploaded'})
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'})
    
    try:
        # Read image
        image = Image.open(file.stream)
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Perform detection
        if anti_spoofing_model.is_loaded:
            processed_frame, result, confidence, color = anti_spoofing_model.predict(frame)
        else:
            return jsonify({
                'status': 'error', 
                'message': 'Model not loaded. Please load or train the model first.'
            })
        
        # Convert back to base64
        _, buffer = cv2.imencode('.jpg', processed_frame)
        processed_image = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'status': 'success',
            'result': result,
            'confidence': float(confidence),
            'processed_image': f'data:image/jpeg;base64,{processed_image}'
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Processing error: {str(e)}'})