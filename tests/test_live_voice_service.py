import asyncio
import json
import unittest
from unittest.mock import patch

import httpx

from services.live_voice_service import (
    _AsyncWebSocketAdapter,
    _persist_application_update,
)


class FakeWebSocket:
    def __init__(self):
        self.messages = []

    async def send(self, message):
        self.messages.append(json.loads(message))


class FakeSyncWebSocket:
    def __init__(self):
        self.received = ["text frame", b"audio frame", None]
        self.sent = []

    def receive(self):
        return self.received.pop(0)

    def send(self, message):
        self.sent.append(message)


class AsyncWebSocketAdapterTests(unittest.TestCase):
    def test_adapts_sync_receive_and_send(self):
        websocket = FakeSyncWebSocket()
        adapter = _AsyncWebSocketAdapter(websocket)

        async def exercise_adapter():
            received = [message async for message in adapter]
            await adapter.send("reply")
            return received

        received = asyncio.run(exercise_adapter())

        self.assertEqual(received, ["text frame", b"audio frame"])
        self.assertEqual(websocket.sent, ["reply"])


class PersistApplicationUpdateTests(unittest.IsolatedAsyncioTestCase):
    @patch(
        "services.live_voice_service.update_application",
        side_effect=httpx.ReadTimeout("database read timed out"),
    )
    async def test_timeout_is_reported_without_raising(self, update_application):
        websocket = FakeWebSocket()

        saved = await _persist_application_update(
            websocket, "application-id", {"transcript": []}
        )

        self.assertFalse(saved)
        self.assertEqual(len(websocket.messages), 1)
        self.assertEqual(websocket.messages[0]["type"], "persistence_error")

    @patch("services.live_voice_service.update_application")
    async def test_successful_update_has_no_error_message(self, update_application):
        websocket = FakeWebSocket()

        saved = await _persist_application_update(
            websocket, "application-id", {"transcript": []}
        )

        self.assertTrue(saved)
        update_application.assert_called_once_with("application-id", {"transcript": []})
        self.assertEqual(websocket.messages, [])


if __name__ == "__main__":
    unittest.main()
