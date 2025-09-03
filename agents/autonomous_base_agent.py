# agents/autonomous_base_agent.py

import asyncio
import time
from typing import Dict, Any, Optional, List, Sequence

from core.p2p_communication import P2PNode
from core.sparse_activation import CapabilityRegistry
from core.unlimited_data import UnlimitedDataMesh
from core.financial_consensus import FinancialConsensus
from core.gossip_protocol import GossipProtocol
from loguru import logger

# Note: we do NOT instantiate AgentPolicy here by default.
# Heavy policies should be created in specialized agents (e.g. TradingAgent)
# to avoid multiple large models per process.

class AutonomousBaseAgent:
    """
    Base class for all agents with semantic, ACL-like envelopes carried over gossip.
    Adds:
      - semantic_fact (INFORM) wrapper for results
      - handlers for semantic_fact / propose / vote
      - TTL-aware, hop-counted dissemination (from GossipProtocol)
    """

    def __init__(
        self,
        agent_id: str,
        listen_port: int,
        peer_urls: List[str],
        capabilities: List[str],
    ):
        self.agent_id = agent_id
        self.capabilities = capabilities
        self.current_load = 0.0
        self.reputation = 1.0

        # P2P node and handlers
        self.p2p = P2PNode(agent_id, listen_port, peer_urls)
        self.p2p.register_handler("query", self._on_query)
        self.p2p.register_handler("fact", self._on_fact)  # backward compatible
        # New semantic/ACL-style handlers
        self.p2p.register_handler("semantic_fact", self._on_semantic_fact)
        self.p2p.register_handler("propose", self._on_propose)
        self.p2p.register_handler("vote", self._on_vote)

        # Local registry (per-agent view)
        self.cap_registry = CapabilityRegistry()
        self.cap_registry.register(agent_id, capabilities, f"ws://localhost:{listen_port}")

        # Data, consensus, and gossip
        self.data_mesh = UnlimitedDataMesh()
        self.consensus = FinancialConsensus()
        self.gossip = GossipProtocol(agent_id, self.p2p)

        # Optional policy - do NOT create a heavy policy here by default.
        self.policy = None  # specialized agents may set this in their __init__

        # Semantic defaults
        self.schema_version = "v1"
        self.default_ttl = 3

    async def start(self):
        await self.p2p.start_server()
        logger.info(f"{self.agent_id} listening on ws://localhost:{self.p2p.listen_port}")

    # -------- helpers: semantic envelopes --------
    def _wrap_semantic(
        self,
        performative: str,
        query: str,
        result: Any,
        ttl: Optional[int] = None,
        confidence: Optional[float] = None,
        reasoning: Optional[List[str]] = None,
        mtype: str = "semantic_fact",
    ) -> Dict[str, Any]:
        """
        Create a lightweight ACL-style envelope suitable for gossip.
        Ensures minimal fields exist and is tolerant to different `result` shapes.
        """
        # Canonicalize result to dict/list for consistent gossip hashing/storage
        if isinstance(result, (dict, list)):
            out_result = result
        else:
            out_result = {"value": result}

        msg = {
            "type": mtype,                 # dispatch key for P2P
            "performative": performative,  # INFORM / PROPOSE / VOTE
            "sender": self.agent_id,
            "schema_version": self.schema_version,
            "ttl": int(self.default_ttl if ttl is None else ttl),
            "query": query or "",
            "result": out_result,
            "confidence": float(confidence) if confidence is not None else (
                float(out_result.get("confidence", 0.5)) if isinstance(out_result, dict) and "confidence" in out_result else 0.5
            ),
            "reasoning": reasoning if reasoning is not None else (
                out_result.get("reasoning_chain", []) if isinstance(out_result, dict) else []
            ),
            "timestamp": time.time(),
        }
        return msg

    async def _emit_semantic(self, msg: Dict[str, Any]):
        """
        Broadcast and integrate into gossip (idempotent, TTL, hops applied downstream).
        Ensure sender and timestamp fields are present.
        """
        # Guarantee sender/timestamp
        msg.setdefault("sender", self.agent_id)
        msg.setdefault("timestamp", time.time())
        await self.p2p.broadcast(msg)
        # Also feed it into local gossip protocol (dedupe + forwarding handled there)
        await self.gossip.receive_gossip(msg)

    # -------- inbound handlers --------
    async def _on_query(self, message: Dict[str, Any]):
        query = message.get("query", "")
        ts = message.get("timestamp", time.time())
        logger.debug(f"{self.agent_id} received query={query} ts={ts}")

        should, score = await self.evaluate_query(query)
        if not should:
            logger.debug(f"{self.agent_id} skipping query (score={score:.3f})")
            return

        # Process query using agent-specific logic
        try:
            result = await self.process_query(query)
        except Exception as e:
            logger.exception("error processing query: %s", e)
            result = {"error": str(e)}

        # Wrap as semantic INFORM and emit
        fact_msg = self._wrap_semantic(
            performative="INFORM",
            query=query,
            result=result,
            ttl=self.default_ttl,
        )
        await self._emit_semantic(fact_msg)

    async def _on_fact(self, message: Dict[str, Any]):
        """
        Backward-compatible 'fact' ingestion.
        """
        try:
            await self.gossip.receive_gossip(message)
            logger.debug(f"{self.agent_id} integrated legacy fact from {message.get('agent_id') or message.get('sender')}")
        except Exception:
            logger.exception("error integrating legacy fact")

    async def _on_semantic_fact(self, message: Dict[str, Any]):
        """
        Ingest semantic facts (INFORM) into local knowledge base via gossip.
        Ignore self-sourced facts to prevent echo loops.
        """
        try:
            sender = message.get("sender")
            if sender == self.agent_id:
                logger.debug(f"{self.agent_id} ignoring self-sourced semantic_fact")
                return
            await self.gossip.receive_gossip(message)
            logger.debug(f"{self.agent_id} integrated semantic_fact from {sender}")
        except Exception:
            logger.exception("error integrating semantic_fact")

    async def _on_propose(self, message: Dict[str, Any]):
        """
        Default proposal handler: simple heuristic to AGREE when confidence is decent
        and the agent has relevant capability; otherwise REFUSE.
        """
        try:
            await self.gossip.receive_gossip(message)  # index proposal for later consensus
            proposal = message.get("result", {}) or {}
            conf = float(proposal.get("confidence", message.get("confidence", 0.5)))
            query = message.get("query", "proposal")
            # Heuristic: agree if confidence >= 0.5 and at least one capability word appears
            relevant = any(cap in str(query).lower() for cap in self.capabilities)
            decision = "AGREE" if (conf >= 0.5 and relevant) else "REFUSE"

            vote = self._wrap_semantic(
                performative="VOTE",
                query="vote",
                result={"decision": decision, "proposal": proposal},
                ttl=2,
                confidence=conf,
                mtype="vote",
            )
            await self._emit_semantic(vote)
        except Exception:
            logger.exception("error processing proposal")

    async def _on_vote(self, message: Dict[str, Any]):
        """
        Ingest VOTE and let specialized agents optionally tally later.
        """
        try:
            await self.gossip.receive_gossip(message)
            logger.debug(f"{self.agent_id} integrated vote from {message.get('sender')}")
        except Exception:
            logger.exception("error integrating vote")

    # -------- scoring and default processing --------
    async def evaluate_query(self, query: str) -> tuple[bool, float]:
        relevance = sum(1 for cap in self.capabilities if cap in query.lower())
        load_factor = max(0.0, 1.0 - float(self.current_load))
        confidence = float(self.reputation)
        score = relevance * 0.5 + load_factor * 0.3 + confidence * 0.2
        # Demo-friendly threshold (lowered) but still filters completely irrelevant requests.
        return (score >= 0.3), score

    # ---------- helper: align state to model expectation ----------
    def _align_state_for_model(self, state: Sequence[float], model) -> Optional[object]:
        """
        Attempt to coerce/reshape `state` into the shape expected by a stable-baselines model.
        Returns a numpy array or None if impossible.
        """
        import numpy as _np

        try:
            arr = _np.asarray(state, dtype=_np.float32)
            # If model exposes observation_space, try to match its shape
            obs_space = getattr(getattr(model, "observation_space", None), "shape", None)
            if obs_space:
                expected_len = int(obs_space[0])
                if arr.ndim == 1 and arr.shape[0] == expected_len:
                    return arr
                # If model expects a single-dim vector but we have different len, try pad/trim
                if arr.ndim == 1:
                    if arr.shape[0] < expected_len:
                        pad = _np.zeros(expected_len - arr.shape[0], dtype=_np.float32)
                        return _np.concatenate([arr, pad], axis=0)
                    else:
                        return arr[:expected_len]
                # If 2D and first dim is batch, pass-through
                if arr.ndim == 2 and arr.shape[1] == expected_len:
                    return arr
            # If we don't know obs_space, pass 1D array
            if arr.ndim == 1:
                return arr
            # as last resort, try flatten
            return arr.flatten()
        except Exception:
            return None

    async def process_query(self, query: str) -> Any:
        """
        Default behavior (override in subclasses).
        If a policy exists, attempt inference and light online learning.
        """
        # Short-circuit: if no policy and query asks price, return price from data mesh
        if self.policy is None:
            if "price" in query.lower():
                symbol = query.split()[-1].upper()
                price = await self.data_mesh.get_price(symbol)
                if price is None:
                    return {"error": f"price unavailable for {symbol}"}
                return {"price": float(price)}
            return {"info": "no policy available to process query"}

        # When policy exists (specialized agents), build state
        state = await self.build_state_vector(query)
        try:
            # If state is e.g. [price] and we want to feed a tick
            if isinstance(state, (list, tuple)) and len(state) == 1 and isinstance(state[0], (int, float)):
                price_val = float(state[0])
                try:
                    # feed tick safely (some agents implement feed_market_tick)
                    if hasattr(self.policy, "feed_market_tick"):
                        self.policy.feed_market_tick(price_val)
                except Exception:
                    # non-fatal
                    logger.debug(f"{self.agent_id}: feed_market_tick failed or not supported")
            action = None

            # First try streaming policy hook
            if hasattr(self.policy, "predict_from_latest_state"):
                deadline = time.time() + 0.5
                while time.time() < deadline:
                    try:
                        action = self.policy.predict_from_latest_state()
                        if action is not None:
                            break
                    except Exception:
                        # avoid noisy logs per tick
                        break
                    await asyncio.sleep(0.01)

            # fallback to direct model.predict with state alignment
            if action is None and hasattr(self.policy, "model") and state is not None:
                try:
                    model = getattr(self.policy, "model")
                    arr = self._align_state_for_model(state, model)
                    if arr is None:
                        logger.debug(f"{self.agent_id}: could not align state for model prediction; state={state}")
                        action = None
                    else:
                        # stable-baselines accepts 1D arrays (single env) or 2D batch arrays
                        try:
                            action, _ = model.predict(arr, deterministic=True)
                        except Exception as e:
                            # try wrapping as batch (1, n)
                            try:
                                import numpy as _np
                                action, _ = model.predict(_np.expand_dims(arr, 0), deterministic=True)
                            except Exception as e2:
                                logger.debug(f"{self.agent_id}: model.predict failed after retries: {e} / {e2}")
                                action = None
                except Exception as e:
                    logger.debug(f"{self.agent_id}: model.predict error: {e}")
                    action = None

            if action is None:
                return {"error": "policy could not produce action"}

            result = await self.interpret_action(action, query)

            # lightweight learning call; swallow failures
            try:
                if hasattr(self.policy, "learn"):
                    # small number of timesteps for online adaptation
                    self.policy.learn(total_timesteps=50)
            except Exception:
                logger.debug("policy.learn failed or skipped")

            return result

        except Exception as e:
            logger.exception("process_query error: %s", e)
            return {"error": str(e)}

    async def build_state_vector(self, query: str):
        """
        Default state builder: if query references a symbol price, return [price];
        subclasses (TradingAgent) override with richer builders.
        """
        if "price" in query.lower():
            symbol = query.split()[-1].upper()
            price = await self.data_mesh.get_price(symbol)
            return [price]
        return [0.0]

    async def interpret_action(self, action, query):
        return {"action": int(action), "query": query}

    def update_reputation(self, feedback: float):
        self.reputation = max(0.1, min(1.0, float(self.reputation) * float(feedback)))

    async def broadcast_query(self, query: str):
        msg = {"type": "query", "query": query, "timestamp": time.time(), "sender": self.agent_id}
        await self.p2p.broadcast(msg)
