import unittest
from unittest.mock import patch

from app import app


class HealthRouteTests(unittest.TestCase):
    def test_get_and_head_succeed_without_starting_websocket(self):
        client = app.test_client()

        with patch("app.start_ws_server") as start_ws_server:
            get_response = client.get("/health")
            head_response = client.head("/health")

        self.assertEqual(get_response.status_code, 200)
        self.assertEqual(get_response.get_data(), b"")
        self.assertEqual(head_response.status_code, 200)
        self.assertEqual(head_response.get_data(), b"")
        start_ws_server.assert_not_called()


if __name__ == "__main__":
    unittest.main()
