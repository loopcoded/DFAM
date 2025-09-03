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
    Gossip/Epidemic propagation with TTL, adaptive √N fanout, hop counting,
    idempotent dedupe (content_hash), and basic metrics.
    """

    def __init__(self, agent_id: str, p2p: P2PNode):
        self.agent_id = agent_id
        self.p2p = p2p
        # key -> record; key = content_hash
        self.knowledge_base: Dict[str, Dict[str, Any]] = {}
        # key -> set of peer URLs already forwarded to (per-message history)
        self.gossip_history: Dict[str, Set[str]] = {}
        # small LRU-like list for expiry (content_hash -> received_at)
        self._received_times: Dict[str, float] = {}

        # lightweight observability
        self.metrics = {
            "received": 0,
            "deduped": 0,
            "forwarded": 0,
            "invalid": 0
        }

        # retention in seconds for dedupe/history (avoid unbounded growth)
        self.retention_seconds = 60 * 60  # 1 hour

        # background cleanup
        asyncio.create_task(self._cleanup_loop())

    # -------- internals --------
    @staticmethod
    def _content_core(msg: Dict[str, Any]) -> Dict[str, Any]:
        # Define the core used for idempotent hashing and semantic equality
        return {
            "performative": msg.get("performative", msg.get("type", "")),
            "query": msg.get("query", ""),
            "result": msg.get("result", {}),
            "schema_version": msg.get("schema_version", "v1")
        }

    @classmethod
    def _content_hash(cls, msg: Dict[str, Any]) -> str:
        core = cls._content_core(msg)
        # stable JSON sorting
        return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()

    async def _cleanup_loop(self):
        while True:
            try:
                now = time.time()
                to_remove = [h for h, t in self._received_times.items() if now - t > self.retention_seconds]
                for h in to_remove:
                    self._received_times.pop(h, None)
                    self.knowledge_base.pop(h, None)
                    self.gossip_history.pop(h, None)
                await asyncio.sleep(60)
            except Exception:
                await asyncio.sleep(60)

    # -------- public API --------
    async def receive_gossip(self, message: Dict[str, Any]):
        """
        Ingest a message, dedupe by content_hash, and forward with TTL-1 to √N random peers.
        Expects message fields: ttl (int), hops (int), sender (origin), ...
        """
        self.metrics["received"] += 1

        # Minimal validation
        if not isinstance(message, dict) or ("query" not in message and "result" not in message):
            self.metrics["invalid"] += 1
            return

        ttl = int(message.get("ttl", 3))
        if ttl <= 0:
            # no further forwarding and we don't store expired messages
            return

        sender = message.get("sender", message.get("agent_id", "unknown"))
        content_hash = self._content_hash(message)

        # Idempotent dedupe by content hash (prevent reprocessing same semantic content)
        if content_hash in self.knowledge_base:
            self.metrics["deduped"] += 1
            # If it's a repeat but comes with larger TTL/hops, optionally update stored record
            return

        # Store record (single entry per content_hash)
        now = time.time()
        self.knowledge_base[content_hash] = {
            "message": dict(message),
            "received_at": now,
            "first_sender": sender,
            "hops": int(message.get("hops", 0)),
        }
        self.gossip_history[content_hash] = set()
        self._received_times[content_hash] = now

        # Prepare forward copy: decrement TTL and increment hop count
        forward_msg = dict(message)
        forward_msg["ttl"] = ttl - 1
        forward_msg["hops"] = int(message.get("hops", 0)) + 1
        forward_msg["origin"] = forward_msg.get("origin", sender)

        # Fire-and-forget forwarding task
        asyncio.create_task(self._gossip_to_peers(content_hash, forward_msg))

    async def _gossip_to_peers(self, content_hash: str, message: Dict[str, Any]):
        """
        Forward to √N random peers not yet used for this content_hash.
        """
        # jitter
        await asyncio.sleep(random.uniform(0.01, 0.12))

        # TTL check
        if message.get("ttl", 0) <= 0:
            return

        peer_urls = list(self.p2p.peer_urls or [])
        peer_count = len(peer_urls)
        if peer_count == 0:
            return

        fanout = max(1, int(peer_count ** 0.5))  # √N

        already = self.gossip_history.get(content_hash, set())
        candidates = [p for p in peer_urls if p not in already]
        if not candidates:
            return

        targets = random.sample(candidates, k=min(fanout, len(candidates)))
        # update history so we don't forward to same peer for same content_hash again
        self.gossip_history.setdefault(content_hash, set()).update(targets)

        # Use P2P to send to chosen targets
        try:
            await self.p2p.broadcast(message, peers=targets, fanout=len(targets))
            self.metrics["forwarded"] += len(targets)
        except Exception:
            # don't fail hard on network errors
            return

    # -------- querying convenience --------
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
