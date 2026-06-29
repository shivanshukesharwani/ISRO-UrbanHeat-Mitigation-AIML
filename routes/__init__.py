"""
routes/__init__.py
==================
Blueprint initialization and registration setup.
"""

from flask import Blueprint

# Define blueprints
main_bp = Blueprint("main", __name__)
dashboard_bp = Blueprint("dashboard", __name__)
cooling_bp = Blueprint("cooling", __name__)
predict_bp = Blueprint("predict", __name__)
analytics_bp = Blueprint("analytics", __name__)
explainability_bp = Blueprint("explainability", __name__)
