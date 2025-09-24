# agents/sentiment_agent.py
import asyncio
import time
from collections import deque
from typing import Any, Dict, List, Tuple
import glob
import os
import pandas as pd
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer
from agents.autonomous_base_agent import AutonomousBaseAgent
from pathlib import Path

class SentimentAgent(AutonomousBaseAgent):
    """
    SentimentAgent: Self-supervised, real-time semantic sentiment for symbols.
    - Ingests mesh semantic_facts (anomalies, risk flags, trade rationales) as text.
    - Embeds texts with all-MiniLM-L6-v2 (384-d).
    - Learns online via SGD to predict short-horizon returns from embeddings.
    - Emits INFORM semantic_facts 'ai_sentiment_update SYMBOL' with score, confidence, reasoning.
    """

    def __init__(
        self,
        agent_id: str,
        listen_port: int,
        peer_urls: List[str],
        dataset_sources: Dict[str, str] = None,
    ):
        capabilities = ["sentiment", "sentiment_query", "semantic_analysis", "online_learning"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        
        self.policy = None
        
        # Symbols tracked
        self.tracked_symbols = ["BTCUSDT", "ETHUSDT", "AAPL", "MSFT", "GOOGL", "TSLA", "MARKET"]
        self.dataset_sources = dataset_sources or {"local": "data/sentiments/unified/"}
        
        # Embedding model and linear head
        self.embed = SentenceTransformer("all-MiniLM-L6-v2")
        self.dim = 384
        self.W = np.zeros((self.dim,), dtype=np.float32)
        self.lr = 0.01  # SGD learning rate
        self.horizon_s = 300  # 5-min horizon
        self.max_texts = 200
        
        # Buffers
        self._price_cache: Dict[str, deque] = {}
        self._text_cache: Dict[str, deque] = {}
        self._pred_history: Dict[str, deque] = {}
        self._sentiment_cache: Dict[str, Dict[str, Any]] = {}
        
        # Rolling sizes
        self.max_prices = 2000
        self.max_preds = 200
        
        # Background tasks
        self._tasks: List[asyncio.Task] = []
        
        # Status tracking
        self.is_loading_complete = False
        self.total_sentiment_records = 0

    # def load_local_sentiments(self):
        # """Load and train from local CSV sentiment datasets with improved error handling."""
        # path = self.dataset_sources.get("local", "data/sentiments/unified/")
        # logger.info(f"{self.agent_id}: Loading sentiment data from: {path}")
        
        # if not os.path.exists(path):
        #     logger.error(f"{self.agent_id}: ❌ Sentiment data directory does not exist: {path}")
        #     return
        
        # csv_files = glob.glob(os.path.join(path, "synthetic_sentiment_dataset_875.csv"))
        # logger.info(f"{self.agent_id}: Found {len(csv_files)} sentiment CSV files")
        
        # if not csv_files:
        #     logger.warning(f"{self.agent_id}: No CSV files found in {path}")
        #     return
        
        # total_rows = 0
        
        # for fname in csv_files:
        #     try:
        #         logger.info(f"{self.agent_id}: Processing sentiment file: {Path(fname).name}")
        #         df = pd.read_csv(fname)
                
        #         # Check required columns
        #         required_cols = ["text", "sentiment_score"]
        #         missing_cols = [col for col in required_cols if col not in df.columns]
                
        #         if missing_cols:
        #             logger.warning(f"{self.agent_id}: Missing columns {missing_cols} in {Path(fname).name}. Found: {df.columns.tolist()}")
        #             continue
                
        #         sents, labels = df["text"], df["sentiment_score"]
        #         file_rows = 0
                
        #         # Process records for each tracked symbol
        #         for sym in self.tracked_symbols:
        #             for s, l in zip(sents, labels):
        #                 try:
        #                     # Validate text and sentiment score
        #                     if pd.isna(s) or pd.isna(l) or not isinstance(s, str) or s.strip() == "":
        #                         continue
                                
        #                     emb = np.asarray(self.embed.encode(str(s), convert_to_numpy=True), dtype=np.float32)
        #                     self._update(emb, float(l))
        #                     file_rows += 1
        #                     total_rows += 1
                            
        #                 except Exception as e:
        #                     logger.debug(f"{self.agent_id}: Error processing text '{str(s)[:50]}...': {e}")
        #                     continue
                
        #         logger.info(f"{self.agent_id}: ✅ Processed {file_rows} rows from {Path(fname).name}")
                
        #     except Exception as e:
          #         logger.error(f"{self.agent_id}: ❌ Error loading {Path(fname).name}: {e}")
        #         continue

    def load_local_sentiments(self):
        """Load and aggregate sentiment CSV into local cache (non-blocking summary)."""
        path = self.dataset_sources.get("local", "data")
        # support full path or folder
        file_path = path if os.path.isfile(path) else os.path.join(path, "synthetic_sentiment_dataset_875.csv")
    
        logger.info(f"{self.agent_id}: Loading sentiment data from: {file_path}")
        if not os.path.exists(file_path):
            logger.error(f"{self.agent_id}: ❌ Sentiment dataset not found: {file_path}")
            return
    
        import pandas as pd
        try:
            df = pd.read_csv(file_path)
            required_cols = ["text", "sentiment_score"]
            for col in required_cols:
                if col not in df.columns:
                    logger.error(f"{self.agent_id}: Missing required column: {col}")
                    return
    
            # ensure matched_symbol exists
            if "matched_symbol" not in df.columns:
                df["matched_symbol"] = "MARKET"
            else:
                df["matched_symbol"] = df["matched_symbol"].fillna("MARKET")
    
            # aggregate per symbol to seed cache quickly
            grouped = df.groupby("matched_symbol")["sentiment_score"].agg(["mean", "count"]).reset_index()
            total = 0
            for _, r in grouped.iterrows():
                sym = str(r["matched_symbol"]).upper()
                avg = float(r["mean"])
                cnt = int(r["count"])
                total += cnt
                confidence = min(0.95, 0.5 + min(cnt / 1000.0, 0.45))
                self._sentiment_cache[sym] = {
                    "sentiment_score": float(np.clip(avg, -1.0, 1.0)),
                    "confidence": confidence,
                    "reasoning_chain": [f"loaded_from_csv {cnt} records"],
                    "timestamp": time.time(),
                    "texts_used": cnt
                }
    
            self.total_sentiment_records = int(total)
            logger.info(f"{self.agent_id}: ✅ Sentiment loading completed! Total records: {self.total_sentiment_records} from {len(grouped)} symbols")
            # mark loading complete; actual async emission will be scheduled in start()
            self.is_loading_complete = True
    
        except Exception as e:
            logger.error(f"{self.agent_id}: ❌ Error reading sentiment CSV: {e}")
            self.is_loading_complete = True
  

    
    def is_ready(self) -> bool:
        """Check if agent is ready for queries."""
        return self.is_loading_complete and self.total_sentiment_records > 0

    async def start(self):
        await super().start()
        
        # Preload offline sentiment datasets
        try:
            self.load_local_sentiments()
            asyncio.create_task(self._emit_initial_sentiments())
            self.is_loading_complete = True
        except Exception as e:
            logger.error(f"{self.agent_id}: Failed to load sentiment data: {e}")
            self.is_loading_complete = True
        
        # Rest of the start method remains the same...
        # (Enhanced handlers, background tasks, etc.)
        
        # Enhance handlers for live mesh facts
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
                sym = res.get("symbol") or (q.split()[-1].upper() if len(q.split()) >= 2 else None)
                if not sym:
                    return

                texts: List[str] = []
                if isinstance(message.get("reasoning"), list):
                    texts.extend([str(t) for t in message["reasoning"][:5]])
                if "anomalies" in res:
                    texts.append(f"anomalies:{str(res.get('anomalies'))}")
                if "rationale" in res:
                    texts.extend([f"rationale:{r}" for r in res.get("rationale", [])])
                if not texts:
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

        logger.info(f"{self.agent_id}: ✅ SentimentAgent started with self-supervised learning")

    async def start(self):
        await super().start()

        # Preload offline sentiment datasets
        self.load_local_sentiments()

        # Enhance handlers for live mesh facts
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
                sym = res.get("symbol") or (q.split()[-1].upper() if len(q.split()) >= 2 else None)
                if not sym:
                    return

                texts: List[str] = []
                if isinstance(message.get("reasoning"), list):
                    texts.extend([str(t) for t in message["reasoning"][:5]])
                if "anomalies" in res:
                    texts.append(f"anomalies:{str(res.get('anomalies'))}")
                if "rationale" in res:
                    texts.extend([f"rationale:{r}" for r in res.get("rationale", [])])
                if not texts:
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
        return float(np.tanh(emb.dot(self.W)))

    def _update(self, emb: np.ndarray, target: float) -> float:
        pred = self._predict(emb)
        err = pred - target
        self.W -= self.lr * err * emb
        return float(err)

    def _future_return(self, sym: str, anchor_ts: float, horizon: float) -> float:
        dq = self._price_cache.get(sym)
        if not dq or len(dq) < 2:
            return 0.0
        p0 = next((px for ts, px in dq if ts >= anchor_ts), dq[-1][1])
        pH = next((px for ts, px in dq if ts >= anchor_ts + horizon), dq[-1][1])
        if p0 <= 0:
            return 0.0
        return float((pH - p0) / p0)

    async def _online_training_loop(self):
        while True:
            try:
                await asyncio.sleep(5.0)
                now = time.time()
                for sym, texts in list(self._text_cache.items()):
                    to_train: List[Tuple[float, str]] = []
                    while texts and (now - texts[0][0] >= self.horizon_s / 2):
                        to_train.append(texts.popleft())
                    for ts, txt in to_train:
                        emb = np.asarray(self.embed.encode(txt, convert_to_numpy=True), dtype=np.float32)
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
        return max(0.55, 0.95 - min(var, 0.5))

    async def _periodic_emit_loop(self):
        while True:
            try:
                for sym in self.tracked_symbols:
                    texts = [t for _, t in list(self._text_cache.get(sym, []))[-5:]]
                    if not texts:
                        continue
                    doc = " | ".join(texts[:5])
                    emb = np.asarray(self.embed.encode(doc, convert_to_numpy=True), dtype=np.float32)
                    score = self._predict(emb)
                    ph = self._pred_history.setdefault(sym, deque(maxlen=self.max_preds))
                    ph.append(score)
                    conf = self._confidence_from_preds(sym)
                    reasoning = [f"recent_texts={min(len(texts),5)}", "online_SGD_head=true"] if texts else []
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
    
    async def _emit_initial_sentiments(self):
        """Emit semantic facts for the sentiment cache so peers can ingest."""
        try:
            for sym, data in list(self._sentiment_cache.items()):
                result = {
                    "symbol": sym,
                    "sentiment_score": data["sentiment_score"],
                    "timestamp": data["timestamp"],
                }
                msg = self._wrap_semantic(
                    performative="INFORM",
                    query=f"ai_sentiment_update {sym}",
                    result=result,
                    ttl=3,
                    confidence=data.get("confidence", 0.6),
                    reasoning=data.get("reasoning_chain", []),
                    mtype="semantic_fact",
                )
                await self._emit_semantic(msg)
                await asyncio.sleep(0.05)  # small spacing to avoid flood
        except Exception as e:
            logger.debug(f"{self.agent_id}: initial sentiment emission error: {e}")
   