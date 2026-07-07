"""
Main entry point for the Face Anti-Spoofing Flask Application
"""
from application import create_app

# Create Flask application instance
app = create_app()

if __name__ == '__main__':
    print("🚀 Starting Face Anti-Spoofing System...")
    print("📍 Access the application at: http://localhost:5000")
    print("📍 Dashboard: http://localhost:5000/dashboard")
    print("📍 Live Detection: http://localhost:5000/live-detection")
    print("⏹️  Press CTRL+C to stop the application")
    
    # Run the application
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True  # Better for handling multiple requests
    )