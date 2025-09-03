# agents/sentiment_agent.py
import asyncio
import time
from collections import deque
from typing import Any, Dict, List, Tuple

from agents.autonomous_base_agent import AutonomousBaseAgent
from loguru import logger
import numpy as np
from sentence_transformers import SentenceTransformer

class SentimentAgent(AutonomousBaseAgent):
    """
    SentimentAgent: Self-supervised, real-time semantic sentiment for symbols.
    - Ingests mesh semantic_facts (anomalies, risk flags, trade rationales) as text.
    - Embeds texts with all-MiniLM-L6-v2 (384-d).
    - Learns online via SGD to predict short-horizon returns from embeddings.
    - Emits INFORM semantic_facts 'ai_sentiment_update SYMBOL' with score, confidence, reasoning.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["sentiment", "sentiment_query", "semantic_analysis", "online_learning"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        self.policy = None

        # Symbols tracked
        self.tracked_symbols = ["BTCUSDT", "ETHUSDT", "AAPL", "MSFT", "GOOGL", "TSLA", "MARKET"]

        # Embedding model and linear head (W)
        self.embed = SentenceTransformer("all-MiniLM-L6-v2")
        self.dim = 384
        self.W = np.zeros((self.dim,), dtype=np.float32)
        self.lr = 0.01  # SGD learning rate
        self.horizon_s = 300  # 5-min label horizon
        self.max_texts = 200  # per symbol

        # Buffers
        self._price_cache: Dict[str, deque] = {}  # symbol -> deque[(ts, price)]
        self._text_cache: Dict[str, deque] = {}   # symbol -> deque[(ts, text)]
        self._pred_history: Dict[str, deque] = {} # symbol -> deque[float]
        self._sentiment_cache: Dict[str, Dict[str, Any]] = {}

        # Rolling sizes
        self.max_prices = 2000
        self.max_preds = 200

        # Background tasks
        self._tasks: List[asyncio.Task] = []

    # --------------------- Lifecycle ---------------------
    async def start(self):
        await super().start()

        # Enhance handlers to tap live mesh facts for learning
        base_on_fact = self._on_fact
        base_on_sem = self._on_semantic_fact

        async def on_fact_plus(message: Dict[str, Any]):
            await base_on_fact(message)
            try:
                query = (message.get("query") or "").lower()
                result = message.get("result", {})
                if query.startswith("price_update"):
                    sym = result.get("symbol")
                    price = float(result.get("price", 0.0))
                    if sym and price > 0:
                        dq = self._price_cache.setdefault(sym, deque(maxlen=self.max_prices))
                        dq.append((time.time(), price))
            except Exception as e:
                logger.debug(f"{self.agent_id}: on_fact_plus error: {e}")

        async def on_sem_plus(message: Dict[str, Any]):
            await base_on_sem(message)
            try:
                q = (message.get("query") or "").lower()
                res = message.get("result", {}) or {}
                # Try to infer symbol from result or query
                sym = res.get("symbol")
                if not sym:
                    parts = q.split()
                    if len(parts) >= 2 and parts[-1].isalpha():
                        sym = parts[-1].upper()
                if not sym:
                    return
                # Collect short texts from reasoning, anomalies, rationales
                texts: List[str] = []
                if isinstance(message.get("reasoning"), list):
                    texts.extend([str(t) for t in message["reasoning"][:5]])
                if "anomalies" in res:
                    texts.append(f"anomalies:{str(res.get('anomalies'))}")
                if "rationale" in res:
                    texts.extend([f"rationale:{r}" for r in res.get("rationale", [])])
                if not texts:
                    # Fallback: brief sentence from query + sender
                    texts = [f"{message.get('sender','agent')} posted {q}"]
                cache = self._text_cache.setdefault(sym, deque(maxlen=self.max_texts))
                now = time.time()
                for t in texts:
                    cache.append((now, t))
            except Exception as e:
                logger.debug(f"{self.agent_id}: on_sem_plus error: {e}")

        # Monkey-patch enhanced handlers
        self._on_fact = on_fact_plus
        self._on_semantic_fact = on_sem_plus

        # Start background loops
        self._tasks.append(asyncio.create_task(self._online_training_loop()))
        self._tasks.append(asyncio.create_task(self._periodic_emit_loop()))
        logger.info(f"{self.agent_id}: SentimentAgent started with self-supervised learning")

    # --------------------- Online learning ---------------------
    def _predict(self, emb: np.ndarray) -> float:
        # Map to [-1,1] using tanh
        return float(np.tanh(float(emb.dot(self.W))))

    def _update(self, emb: np.ndarray, target: float) -> float:
        # SGD update for squared error: err = (pred - y)
        pred = self._predict(emb)
        err = pred - float(target)
        self.W = self.W - self.lr * err * emb.astype(np.float32)
        return float(err)

    def _future_return(self, sym: str, anchor_ts: float, horizon: float) -> float:
        dq = self._price_cache.get(sym)
        if not dq or len(dq) < 2:
            return 0.0
        p0 = None
        pH = None
        for ts, px in dq:
            if p0 is None and ts >= anchor_ts:
                p0 = px
            if pH is None and ts >= anchor_ts + horizon:
                pH = px
                break
        if p0 is None:
            p0 = dq[-1][1]
        if pH is None:
            pH = dq[-1][1]
        if p0 <= 0:
            return 0.0
        return float((pH - p0) / p0)

    async def _online_training_loop(self):
        # Every few seconds, label older texts and perform SGD steps
        while True:
            try:
                await asyncio.sleep(5.0)
                now = time.time()
                for sym, texts in list(self._text_cache.items()):
                    # Train on texts that are older than half-horizon (to let prices move)
                    to_train: List[Tuple[float, str]] = []
                    while texts and (now - texts >= self.horizon_s / 2):
                        to_train.append(texts.popleft())
                    if not to_train:
                        continue
                    for ts, txt in to_train:
                        emb = self.embed.encode(txt)
                        emb = np.asarray(emb, dtype=np.float32)
                        y = self._future_return(sym, ts, self.horizon_s)
                        self._update(emb, y)
            except Exception as e:
                logger.error(f"{self.agent_id}: training loop error: {e}")
                await asyncio.sleep(2.0)

    # --------------------- Emission ---------------------
    def _confidence_from_preds(self, sym: str) -> float:
        ph = self._pred_history.get(sym)
        if not ph or len(ph) < 5:
            return 0.5
        arr = np.array(ph, dtype=np.float32)[-20:]
        var = float(np.var(arr)) if arr.size > 1 else 0.0
        conf = max(0.55, 0.95 - min(var, 0.5))
        return float(conf)

    async def _periodic_emit_loop(self):
        # Periodically summarize recent texts, score, and broadcast
        while True:
            try:
                for sym in self.tracked_symbols:
                    texts = [t for _, t in list(self._text_cache.get(sym, []))[-5:]]
                    if not texts:
                        continue
                    doc = " | ".join(texts[:5])
                    emb = self.embed.encode(doc)
                    emb = np.asarray(emb, dtype=np.float32)
                    score = self._predict(emb)
                    # track prediction history
                    ph = self._pred_history.setdefault(sym, deque(maxlen=self.max_preds))
                    ph.append(score)
                    conf = self._confidence_from_preds(sym)
                    reasoning = []
                    if texts:
                        reasoning.append(f"recent_texts={min(len(texts),5)}")
                        reasoning.append("online_SGD_head=true")
                    result = {
                        "symbol": sym,
                        "sentiment_score": float(np.clip(score, -1.0, 1.0)),
                        "head_dim": self.dim,
                        "head_norm": float(np.linalg.norm(self.W)),
                        "timestamp": time.time(),
                    }
                    msg = self._wrap_semantic(
                        performative="INFORM",
                        query=f"ai_sentiment_update {sym}",
                        result=result,
                        ttl=3,
                        confidence=conf,
                        reasoning=reasoning,
                        mtype="semantic_fact",
                    )
                    await self._emit_semantic(msg)
                    # Cache for query responses
                    self._sentiment_cache[sym] = {
                        "sentiment_score": result["sentiment_score"],
                        "confidence": conf,
                        "reasoning_chain": reasoning,
                        "timestamp": time.time(),
                        "texts_used": len(texts),
                    }
                await asyncio.sleep(15.0)
            except Exception as e:
                logger.error(f"{self.agent_id}: emit loop error: {e}")
                await asyncio.sleep(5.0)

    # --------------------- Query API ---------------------
    async def process_query(self, query: str) -> Dict[str, Any]:
        start = time.time()
        tokens = query.upper().split()
        sym = "MARKET"
        for tok in tokens:
            if tok in self.tracked_symbols or (tok.isalpha() and 2 <= len(tok) <= 6):
                sym = tok
        data = self._sentiment_cache.get(sym)
        if not data:
            return {
                "symbol": sym,
                "sentiment_score": 0.0,
                "confidence": 0.5,
                "reasoning_chain": ["no data yet"],
                "latency": time.time() - start,
                "source": "cold_start",
            }
        return {
            "symbol": sym,
            "sentiment_score": data["sentiment_score"],
            "confidence": data["confidence"],
            "reasoning_chain": data["reasoning_chain"],
            "data_age_seconds": time.time() - data["timestamp"],
            "texts_used": data["texts_used"],
            "latency": time.time() - start,
            "source": "ai_cache",
        }
