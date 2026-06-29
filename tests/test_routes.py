"""
tests/test_routes.py
====================
Unit tests for the Flask web application routes.
Verifies that all page templates render and return HTTP 200.
"""

import unittest
from app import create_app


class TestAppRoutes(unittest.TestCase):
    def setUp(self):
        """Set up test client."""
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_home_route(self):
        """Test home page."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_dashboard_route(self):
        """Test dashboard page."""
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)

    def test_heatmap_route(self):
        """Test heatmap page."""
        response = self.client.get("/heatmap")
        self.assertEqual(response.status_code, 200)

    def test_cooling_route(self):
        """Test cooling simulation page."""
        response = self.client.get("/cooling")
        self.assertEqual(response.status_code, 200)

    def test_predict_route(self):
        """Test batch prediction page."""
        response = self.client.get("/predict")
        self.assertEqual(response.status_code, 200)

    def test_analytics_route(self):
        """Test analytics page."""
        response = self.client.get("/analytics")
        self.assertEqual(response.status_code, 200)

    def test_explainability_route(self):
        """Test explainability page."""
        response = self.client.get("/explainability")
        self.assertEqual(response.status_code, 200)

    def test_reports_route(self):
        """Test reports page."""
        response = self.client.get("/reports")
        self.assertEqual(response.status_code, 200)

    def test_about_route(self):
        """Test about page."""
        response = self.client.get("/about")
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
