import asyncio
from typing import Any, Dict, Set
from fastapi import WebSocket


class ConnectionManager:
    """Manages active WebSocket clients for live event streaming."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.add(websocket)

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            self.active_connections.discard(websocket)

    async def broadcast_json(self, message: Dict[str, Any]):
        async with self._lock:
            clients = list(self.active_connections)

        disconnected = []
        for ws in clients:
            try:
                await ws.send_json(message)
            except Exception:
                disconnected.append(ws)

        if disconnected:
            async with self._lock:
                for ws in disconnected:
                    self.active_connections.discard(ws)

    def connection_count(self) -> int:
        return len(self.active_connections)


ws_manager = ConnectionManager()
