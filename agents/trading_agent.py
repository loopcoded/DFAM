# agents/trading_agent.py

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional

from agents.autonomous_base_agent import AutonomousBaseAgent
from core.marl_integration import AgentPolicy
from loguru import logger
import numpy as np


class TradingAgent(AutonomousBaseAgent):
    """
    TradingAgent (AI):
    - Streams live ticks into a PPO policy (SB3) via a streaming env wrapper.
    - Fuses semantic mesh signals (sentiment, risk, anomalies) into state/rationale.
    - Issues PROPOSE trade messages, collects VOTE, runs weighted consensus, then executes.
    - Emits INFORM trade_signal semantic_facts with explanation and consensus confidence.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["trade", "trade_signal", "proposal", "consensus"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)

        # Initialize MARL policy
        try:
            self.policy = AgentPolicy()
        except Exception:
            self.policy = None
            logger.warning(f"{self.agent_id}: Failed to initialize policy")

        # Portfolio state
        self.cash_pct = 1.0
        self.position_pct = 0.0
        self.last_prices: Dict[str, float] = {}
        self.current_symbol: Optional[str] = None

        # Live data streaming
        self.price_feed_active = False
        self.price_buffer: Dict[str, List[Dict[str, float]]] = {}

        # Local vote cache keyed by proposal_id
        self._votes: Dict[str, List[Dict[str, Any]]] = {}

    # -------------------- Streaming integration --------------------
    async def start(self):
        await super().start()
        # Start consuming live price feeds via gossip
        await self.start_price_streaming()
        self.is_loading_complete = True
        self._ready = True

        # Wrap the base _on_vote to capture votes locally
        base_on_vote = self._on_vote

        async def on_vote_plus(message: Dict[str, Any]):
            await base_on_vote(message)
            try:
                res = message.get("result", {})
                decision = str(res.get("decision", "")).upper()
                prop = res.get("proposal", {})
                pid = prop.get("proposal_id")
                if pid:
                    lst = self._votes.setdefault(pid, [])
                    lst.append(
                        {
                            "agent_id": message.get("sender", "peer"),
                            "reputation": 1.0,
                            "decision": decision,
                        }
                    )
            except Exception as e:
                logger.debug(f"{self.agent_id}: vote capture error: {e}")

        self._on_vote = on_vote_plus

        # Periodic portfolio reports
        asyncio.create_task(self._portfolio_report_loop())

    def is_ready(self) -> bool:
        """Return readiness synchronously (not coroutine)."""
        return getattr(self, "_ready", False)

    async def start_price_streaming(self):
        """Subscribe to live price_update facts via gossip."""
        base_on_fact = self._on_fact

        async def on_fact_plus(message: Dict[str, Any]):
            await base_on_fact(message)
            result = message.get("result", {})
            query = message.get("query", "")

            # Be flexible: accept "price_update" OR "market_price_update"
            if ("price_update" in query or "market_price_update" in query) and isinstance(result, dict):
                symbol = result.get("symbol")
                price = result.get("price")
                if symbol and (price is not None):
                    # Store in local cache
                    self.last_prices[symbol] = float(price)
                    await self._feed_price_to_policy(symbol, float(price))

        self._on_fact = on_fact_plus
        self.price_feed_active = True
        logger.info(f"{self.agent_id}: Started live price streaming integration")

    async def start_price_streaming(self):
        """Subscribe to live price_update facts via gossip."""
        base_on_fact = self._on_fact

        async def on_fact_plus(message: Dict[str, Any]):
            await base_on_fact(message)
            # Process price updates for MARL feeding
            result = message.get("result", {})
            query = message.get("query", "")
            if "price_update" in query and isinstance(result, dict):
                symbol = result.get("symbol")
                price = result.get("price")
                if symbol and (price is not None):
                    await self._feed_price_to_policy(symbol, float(price))

        self._on_fact = on_fact_plus
        self.price_feed_active = True
        logger.info(f"{self.agent_id}: Started live price streaming integration")

    async def _feed_price_to_policy(self, symbol: str, price: float):
        """Feed live price tick to MARL policy environment."""
        try:
            if self.policy is not None:
                self.last_prices[symbol] = price
                if self.current_symbol == symbol or self.current_symbol is None:
                    self.policy.feed_market_tick(price)
            buf = self.price_buffer.setdefault(symbol, [])
            buf.append({"price": float(price), "timestamp": time.time()})
            if len(buf) > 100:
                self.price_buffer[symbol] = buf[-100:]
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error feeding price to policy: {e}")

    # -------------------- Semantic feature fusion --------------------
    async def _get_semantic_features(self, symbol: str) -> Dict[str, float]:
        """
        Pull latest mesh semantics to augment policy input and to explain decisions.
        """
        feat = {"sentiment": 0.0, "risk_sev": 0.0, "anom_z": 0.0}
        try:
            # Sentiment
            for m in self.gossip.search_knowledge("ai_sentiment_update"):
                r = m.get("result", {})
                if r.get("symbol") == symbol:
                    feat["sentiment"] = float(r.get("sentiment_score", 0.0))
            # Risk severity
            for m in self.gossip.search_knowledge("risk_flag"):
                r = m.get("result", {})
                sev = float(r.get("severity", 0.0))
                feat["risk_sev"] = max(feat["risk_sev"], sev)
            # Market anomaly
            for m in self.gossip.search_knowledge("market_anomaly"):
                r = m.get("result", {})
                if r.get("symbol") == symbol:
                    an = r.get("anomalies", {})
                    z = float(an.get("price_z", 0.0))
                    feat["anom_z"] = max(feat["anom_z"], abs(z)) * (1.0 if z >= 0 else -1.0)
        except Exception:
            pass
        return feat

    async def _build_enhanced_state(self, symbol: str, current_price: float) -> List[float]:
        """
        Base state: price normalization + portfolio, then add returns/vol features and semantic signals.
        """
        try:
            state: List[float] = [current_price / 1000.0, self.cash_pct, self.position_pct]
            if symbol in self.price_buffer and len(self.price_buffer[symbol]) > 1:
                prices = [tick["price"] for tick in self.price_buffer[symbol][-20:]]
                # short return
                if len(prices) >= 2:
                    ret_1 = (prices[-1] - prices[-2]) / prices[-2] if prices[-2] > 0 else 0.0
                    state.append(ret_1)
                else:
                    state.append(0.0)
                # volatility proxy
                if len(prices) >= 5:
                    returns = [
                        (prices[i] - prices[i - 1]) / prices[i - 1]
                        for i in range(1, len(prices))
                        if prices[i - 1] > 0
                    ]
                    vol = float(np.std(returns)) if returns else 0.0
                    state.append(vol)
                else:
                    state.append(0.0)
            else:
                state.extend([0.0, 0.0])

            # Semantic features
            sem = await self._get_semantic_features(symbol)
            state.append(sem["sentiment"])
            state.append(sem["risk_sev"])
            state.append(sem["anom_z"])

            # Final fixed size: 8 features
            while len(state) < 8:
                state.append(0.0)
            state = state[:8]
            return state
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error building enhanced state: {e}")
            return [current_price / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # -------------------- Trading flow --------------------
    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Query format: 'trade SYMBOL'
        1) Build enhanced state, get MARL action.
        2) Propose trade with rationale; collect votes; run consensus.
        3) If consensus, execute and emit trade_signal semantic_fact.
        """
        start = time.time()
        tokens = query.lower().split()
        if "trade" not in tokens or len(tokens) < 2:
            return {"error": "invalid trade query format"}

        symbol = tokens[-1].upper()
        self.current_symbol = symbol

        price = self.last_prices.get(symbol)
        if price is None:
            # Try REST/WS mesh fallback (crypto oracles may not return equities)
            dm_price = await self.data_mesh.get_price(symbol)
            if isinstance(dm_price, (int, float)):
                price = float(dm_price)
                await self._feed_price_to_policy(symbol, price)
            else:
                # Wait briefly for a live tick from MarketDataAgent simulated stocks
                deadline = time.time() + 2.0
                while price is None and time.time() < deadline:
                    await asyncio.sleep(0.05)
                    price = self.last_prices.get(symbol)
                if price is None:
                    logger.error(f"{self.agent_id}: price unavailable for {symbol} (waiting for live feed)")
                    return {"error": f"price unavailable for {symbol} (waiting for live feed)"}

        # Get policy action with enhanced state
        action = await self._get_policy_action(symbol, float(price))
        if action is None:
            action = 0  # HOLD

        # Build rationale and confidence
        sem = await self._get_semantic_features(symbol)
        rationale = [
            f"policy_action={action}",
            f"sentiment={sem['sentiment']:.2f}",
            f"risk_sev={sem['risk_sev']:.2f}",
            f"anom_z={sem['anom_z']:.2f}",
        ]
        base_conf = 0.6 + 0.2 * max(0.0, sem["sentiment"]) - 0.3 * sem["risk_sev"]
        confidence = float(np.clip(base_conf, 0.2, 0.9))

        # Propose -> collect -> consensus
        decision, cons_conf = await self._propose_and_consensus(symbol, int(action), rationale, confidence)

        # If no consensus, hold
        if not decision:
            result = {
                "signal": "HOLD",
                "trade_executed": False,
                "symbol": symbol,
                "price": float(price),
                "latency": time.time() - start,
                "consensus": {"reached": False},
            }
            logger.info(f"{self.agent_id}: HOLD {symbol} (no consensus)")
            return result

        # Execute trade per action with current sizing rule
        exec_res = await self._execute_trade_action(symbol, int(action), float(price))
        exec_res["latency"] = time.time() - start
        exec_res["consensus"] = {"reached": True, "confidence": cons_conf}
        exec_res["rationale"] = rationale

        # Emit final trade_signal as semantic_fact (INFORM)
        await self._emit_trade_signal(symbol, int(action), float(price), cons_conf, rationale)
        logger.info(f"{self.agent_id}: {exec_res['signal']} {symbol} @{price:.4f} action={action} cons={cons_conf:.2f}")
        return exec_res

    async def _get_policy_action(self, symbol: str, price: float) -> Optional[int]:
        """Enhanced MARL action with semantic-aware state."""
        if self.policy is None:
            return 0

        action = None
        # Try streaming prediction
        if hasattr(self.policy, "predict_from_latest_state"):
            deadline = time.time() + 0.3
            while time.time() < deadline:
                action = self.policy.predict_from_latest_state()
                if action is not None:
                    break
                await asyncio.sleep(0.01)

        # Fallback to direct model prediction with enriched state
        if action is None and hasattr(self.policy, "model"):
            try:
                state = await self._build_enhanced_state(symbol, price)
                if state is not None:
                    action, _ = self.policy.model.predict(state, deterministic=True)
            except Exception as e:
                logger.debug(f"{self.agent_id}: model prediction failed: {e}")

        return int(action) if action is not None else None

    # -------------------- Propose / Consensus / Execute --------------------
    async def _propose_and_consensus(self, symbol: str, action: int, rationale: List[str], confidence: float):
        """
        Broadcast PROPOSE, wait briefly for votes, tally via FinancialConsensus.
        """
        pid = str(uuid.uuid4())
        prop = {
            "proposal_id": pid,
            "symbol": symbol,
            "action": int(action),
            "confidence": float(confidence),
            "rationale": rationale,
        }

        msg = self._wrap_semantic(
            performative="PROPOSE",
            query="trade_proposal",
            result=prop,
            ttl=2,
            confidence=confidence,
            reasoning=["trade_proposal"],
            mtype="propose",
        )
        await self._emit_semantic(msg)

        # small window to collect votes
        await asyncio.sleep(0.6)

        # Gather votes for this proposal id
        raw_votes = self._votes.pop(pid, [])
        if not raw_votes:
            # Also scan knowledge for late votes (fallback)
            for m in self.gossip.search_knowledge("vote"):
                res = m.get("result", {})
                p = res.get("proposal", {})
                if p.get("proposal_id") == pid:
                    raw_votes.append(
                        {
                            "agent_id": m.get("sender", "peer"),
                            "reputation": 1.0,
                            "decision": str(res.get("decision", "")).upper(),
                        }
                    )

        # Convert to consensus format (only AGREE counted as buy-in vs REFUSE)
        votes = []
        for v in raw_votes:
            votes.append(
                {
                    "agent_id": v["agent_id"],
                    "reputation": float(v.get("reputation", 1.0)),
                    "decision": "AGREE" if str(v.get("decision", "")).upper() == "AGREE" else "REFUSE",
                }
            )

        decision = self.consensus.reach_consensus(votes)
        if decision:
            return True, float(decision.get("confidence", 0.67))
        return False, 0.0

    async def _emit_trade_signal(self, symbol: str, action: int, price: float, cons_conf: float, rationale: List[str]):
        """Emit the executed trade as a semantic_fact (INFORM)."""
        fact = {
            "symbol": symbol,
            "action": int(action),
            "price": float(price),
            "consensus_confidence": float(cons_conf),
            "rationale": rationale,
            "timestamp": time.time(),
        }

        msg = self._wrap_semantic(
            performative="INFORM",
            query="trade_signal",
            result=fact,
            ttl=2,
            confidence=min(0.95, cons_conf),
            reasoning=["trade_executed"],
            mtype="semantic_fact",
        )
        await self._emit_semantic(msg)

    async def _execute_trade_action(self, symbol: str, action: int, price: float) -> Dict[str, Any]:
        """
        Execute trading action and update portfolio state.
        Actions: 0=HOLD, 1=BUY, 2=SELL (fixed 10% sizing).
        """
        result = {"symbol": symbol, "price": price, "action_code": int(action)}
        position_size = 0.1

        if int(action) == 1 and self.cash_pct > position_size:
            result["signal"] = "BUY"
            self.position_pct += position_size
            self.cash_pct -= position_size
            result["trade_executed"] = True
        elif int(action) == 2 and self.position_pct > position_size:
            result["signal"] = "SELL"
            self.position_pct -= position_size
            self.cash_pct += position_size
            result["trade_executed"] = True
        else:
            result["signal"] = "HOLD"
            result["trade_executed"] = False

        result["cash_pct"] = round(self.cash_pct, 3)
        result["position_pct"] = round(self.position_pct, 3)
        result["portfolio_value"] = round(self.cash_pct + (self.position_pct * price / 100.0), 3)

        # Lightweight background learning
        asyncio.create_task(self._background_learning())
        return result

    async def _background_learning(self):
        """Small policy updates to adapt to streaming data."""
        try:
            if self.policy is not None:
                self.policy.learn(total_timesteps=50)
        except Exception as e:
            logger.debug(f"{self.agent_id}: background learning skipped: {e}")

    # -------------------- Reporting --------------------
    async def _portfolio_report_loop(self):
        while True:
            try:
                fact = {
                    "type": "fact",
                    "agent_id": self.agent_id,
                    "query": "portfolio_status",
                    "result": {
                        "cash_pct": self.cash_pct,
                        "position_pct": self.position_pct,
                        "active_symbols": list(self.last_prices.keys()),
                        "timestamp": time.time(),
                    },
                    "timestamp": time.time(),
                }
                await self.p2p.broadcast(fact)
                await self.gossip.receive_gossip(fact)
                await asyncio.sleep(30)
            except Exception as e:
                logger.error(f"{self.agent_id}: portfolio report error: {e}")
                await asyncio.sleep(10)
