# core/gossip_protocol.py
import asyncio
import random
import time
import json
import hashlib
from typing import Dict, Any, List, Set
from .p2p_communication import P2PNode

class GossipProtocol:
    """
    Ack-based selective gossip with:
    - TTL, hop count
    - Deduplication by content_hash
    - Adaptive √N fanout
    - Per-peer ACK tracking
    - Auto-forward retry (bounded)
    - Metrics
    """

    def __init__(self, agent_id: str, p2p: P2PNode, max_retries: int = 3):
        self.agent_id = agent_id
        self.p2p = p2p
        self.knowledge_base: Dict[str, Dict[str, Any]] = {}
        self.gossip_history: Dict[str, Set[str]] = {}
        self.gossip_ack_history: Dict[str, Set[str]] = {}
        self.retry_counts: Dict[str, Dict[str, int]] = {}
        self._received_times: Dict[str, float] = {}

        self.metrics = {"received": 0, "deduped": 0, "forwarded": 0, "acked": 0, "invalid": 0}

        self.retention_seconds = 60 * 60  # 1 hour
        self.retry_interval = 1.0         # seconds between retries
        self.max_retries = max_retries

        # background cleanup
        asyncio.create_task(self._cleanup_loop())

        # register ack handler
        self.p2p.register_handler("ack", self.receive_ack)

    @staticmethod
    def _content_core(msg: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "performative": msg.get("performative", msg.get("type", "")),
            "query": msg.get("query", ""),
            "result": msg.get("result", {}),
            "schema_version": msg.get("schema_version", "v1")
        }

    @classmethod
    def _content_hash(cls, msg: Dict[str, Any]) -> str:
        core = cls._content_core(msg)
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()

    async def _cleanup_loop(self):
        while True:
            now = time.time()
            to_remove = [h for h, t in self._received_times.items() if now - t > self.retention_seconds]
            for h in to_remove:
                self._received_times.pop(h, None)
                self.knowledge_base.pop(h, None)
                self.gossip_history.pop(h, None)
                self.gossip_ack_history.pop(h, None)
                self.retry_counts.pop(h, None)
            await asyncio.sleep(60)

    async def receive_gossip(self, message: Dict[str, Any], sender_url: str = None):
        self.metrics["received"] += 1

        if not isinstance(message, dict) or ("query" not in message and "result" not in message):
            self.metrics["invalid"] += 1
            return

        ttl = int(message.get("ttl", 3))
        if ttl <= 0:
            return

        sender = message.get("sender", message.get("agent_id", sender_url or "unknown"))
        content_hash = self._content_hash(message)

        # Deduplicate
        if content_hash in self.knowledge_base:
            self.metrics["deduped"] += 1
            return

        # Store record
        now = time.time()
        self.knowledge_base[content_hash] = {
            "message": dict(message),
            "received_at": now,
            "first_sender": sender,
            "hops": int(message.get("hops", 0)),
        }
        self.gossip_history[content_hash] = set()
        self.gossip_ack_history[content_hash] = set()
        self.retry_counts[content_hash] = {}
        self._received_times[content_hash] = now

        # Send ACK back to sender
        if sender_url:
            asyncio.create_task(self.send_ack(content_hash, sender_url))

        # Forward message
        forward_msg = dict(message)
        forward_msg["ttl"] = ttl - 1
        forward_msg["hops"] = int(message.get("hops", 0)) + 1
        forward_msg["origin"] = forward_msg.get("origin", sender)

        asyncio.create_task(self._gossip_to_peers(content_hash, forward_msg))

    async def send_ack(self, content_hash: str, peer_url: str):
        ack_msg = {"type": "ack", "content_hash": content_hash, "sender": self.agent_id}
        try:
            await self.p2p.broadcast(ack_msg, peers=[peer_url])
            self.metrics["acked"] += 1
        except Exception:
            return

    async def receive_ack(self, message: Dict[str, Any]):
        content_hash = message.get("content_hash")
        sender = message.get("sender")
        if content_hash and sender:
            self.gossip_ack_history.setdefault(content_hash, set()).add(sender)
            self.metrics["acked"] += 1

    async def _gossip_to_peers(self, content_hash: str, message: Dict[str, Any]):
        await asyncio.sleep(random.uniform(0.01, 0.05))

        if message.get("ttl", 0) <= 0:
            return

        peer_urls = list(self.p2p.peer_urls or [])
        if not peer_urls:
            return

        self.gossip_ack_history.setdefault(content_hash, set())
        self.retry_counts.setdefault(content_hash, {})

        candidates = [p for p in peer_urls if p not in self.gossip_ack_history[content_hash]]
        if not candidates:
            return

        fanout = max(1, int(len(peer_urls) ** 0.5))
        if len(candidates) > fanout * 2:
            fanout = min(len(candidates), fanout * 2)

        targets = random.sample(candidates, k=min(fanout, len(candidates)))
        self.gossip_history.setdefault(content_hash, set()).update(targets)

        # update retry count
        for t in targets:
            self.retry_counts[content_hash].setdefault(t, 0)

        try:
            await self.p2p.broadcast(message, peers=targets, fanout=len(targets))
            self.metrics["forwarded"] += len(targets)
        except Exception:
            return

        # Retry unacked peers with bounded retries
        asyncio.create_task(self._retry_unacked(content_hash, message))

    async def _retry_unacked(self, content_hash: str, message: Dict[str, Any]):
        await asyncio.sleep(self.retry_interval)

        peer_urls = list(self.p2p.peer_urls or [])
        candidates = [p for p in peer_urls if p not in self.gossip_ack_history.get(content_hash, set())]
        if not candidates or message.get("ttl", 0) <= 0:
            return

        # filter by max_retries
        candidates = [p for p in candidates if self.retry_counts[content_hash].get(p, 0) < self.max_retries]
        if not candidates:
            return

        for p in candidates:
            if p not in self.retry_counts[content_hash]:
                self.retry_counts[content_hash][p] = 0
            self.retry_counts[content_hash][p] += 1

        await self._gossip_to_peers(content_hash, message)

    # ------------------ querying ------------------
    def get_all_knowledge(self) -> List[Dict[str, Any]]:
        return [rec["message"] for rec in self.knowledge_base.values()]

    def search_knowledge(self, query: str) -> List[Dict[str, Any]]:
        q = (query or "").lower()
        return [
            rec["message"]
            for rec in self.knowledge_base.values()
            if q in str(rec["message"].get("query", "")).lower()
        ]

    def get_metrics(self) -> Dict[str, int]:
        return dict(self.metrics)
