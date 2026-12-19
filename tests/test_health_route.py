import unittest

from app import app


class HealthRouteTests(unittest.TestCase):
    def test_get_and_head_succeed(self):
        client = app.test_client()

        get_response = client.get("/health")
        head_response = client.head("/health")

        self.assertEqual(get_response.status_code, 200)
        self.assertEqual(get_response.get_data(), b"")
        self.assertEqual(head_response.status_code, 200)
        self.assertEqual(head_response.get_data(), b"")

    def test_live_voice_websocket_route_is_registered(self):
        routes = {rule.rule for rule in app.url_map.iter_rules()}

        self.assertIn("/live-voice", routes)


if __name__ == "__main__":
    unittest.main()
