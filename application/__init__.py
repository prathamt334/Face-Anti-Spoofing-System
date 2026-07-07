"""
Flask application factory
"""
from flask import Flask
from config import Config

def create_app():
    """Create and configure the Flask application"""
    app = Flask(__name__)
    app.config.from_object(Config)
    
    # Register blueprints/routes
    from application.routes import main_bp
    app.register_blueprint(main_bp)
    
    return app