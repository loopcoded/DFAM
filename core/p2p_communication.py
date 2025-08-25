# core/p2p_communication.py
# Each agent runs a WebSocket server and client peers.
# Agents broadcast queries and facts to peers, no central server.

import asyncio
import websockets
import random
import json
import logging
from typing import Dict, List, Callable, Optional


logger = logging.getLogger(__name__)


class P2PNode:
    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
       self.agent_id = agent_id
       self.listen_port = listen_port
       self.peer_urls = peer_urls # e.g. ["ws://localhost:8002", ...]
       self.handlers: Dict[str, Callable] = {}
       self._server: Optional[websockets.server.Serve] = None
       self._server_task: Optional[asyncio.Task] = None
    
    
    def register_handler(self, message_type: str, handler: Callable):
        """Register function to handle incoming messages of given type."""
        self.handlers[message_type] = handler

    async def _serve(self, websocket):
        """Incoming WebSocket connections will call this (websockets v15+)."""
        async for raw in websocket:
          try:
              msg = json.loads(raw)
              mtype = msg.get("type")
              if mtype in self.handlers:
                  asyncio.create_task(self.handlers[mtype](msg))
              else:
                  logger.debug("[%s] no handler for type=%s", self.agent_id, mtype)
          except Exception as e:
              logger.exception("[%s] error handling message: %s", self.agent_id, e)


    async def start_server(self):
        """Start listening for peer connections."""
        if self._server:
            return self._server
        self._server = await websockets.serve(self._serve, "localhost", self.listen_port)
        logger.info("[%s] P2P server listening on ws://localhost:%d", self.agent_id, self.listen_port)
        return self._server
    
    
    async def stop_server(self):
        """Stop the WebSocket server."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            logger.info("[%s] P2P server stopped", self.agent_id)

    
    async def broadcast(self, message: Dict, peers: List[str] = None, fanout: int = 3):
        """Broadcast a message to a random subset of peers (gossip)."""
        targets = peers or random.sample(self.peer_urls, k=min(fanout, len(self.peer_urls)))
        payload = json.dumps(message)
        await asyncio.gather(*(self._send_to_peer(url, payload) for url in targets), return_exceptions=True)

    async def _send_to_peer(self, url: str, payload: str):
       """Send a message to a single peer."""
       try:
           async with websockets.connect(url) as ws:
               await ws.send(payload)
       except Exception:
           logger.debug("[%s] peer unreachable: %s", self.agent_id, url)
    
# Example usage:
# node = P2PNode("AgentA", 8001, ["ws://localhost:8002","ws://localhost:8003"])
# node.register_handler("query", handle_query)
# node.register_handler("fact", handle_fact)
# asyncio.run(node.start_server())