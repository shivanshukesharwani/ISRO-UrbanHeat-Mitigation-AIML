"""
app.py
======
Main entry point for the ISRO Urban Heat Mitigation Flask web application.
Initializes the Flask app, registers blueprints, warms up the model and dataset cache,
and starts the development server.
"""

import sys
import logging
from pathlib import Path
from flask import Flask

# Add root directory to sys.path to ensure src imports work properly
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.utils import setup_logging
from services.model_service import get_model, get_geo_dataset

# Initialize logging
logger = setup_logging("isro_pipeline")

def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static"
    )
    
    app.config["SECRET_KEY"] = "isro_urban_heat_mitigation_secret_key"
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload size
    
    # Warm up caches
    try:
        logger.info("Warming up model and dataset caches...")
        get_model()
        get_geo_dataset()
        logger.info("Caches warmed up successfully.")
    except Exception as e:
        logger.error("Failed to warm up caches: %s", str(e))
        logger.warning("Application will continue to load, caches will load on first request.")
        
    # Register blueprints
    from routes.main import main_bp
    from routes.dashboard import dashboard_bp
    from routes.cooling import cooling_bp
    from routes.predict import predict_bp
    from routes.analytics import analytics_bp
    from routes.explainability import explainability_bp
    
    app.register_blueprint(main_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(cooling_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(explainability_bp)
    
    logger.info("All Flask Blueprints registered successfully.")
    return app


app = create_app()


if __name__ == "__main__":
    logger.info("Starting ISRO Urban Heat Mitigation Flask web application...")
    app.run(host="127.0.0.1", port=5000, debug=True)
