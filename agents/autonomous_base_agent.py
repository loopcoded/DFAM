# agents/autonomous_base_agent.py
import asyncio
import time
from typing import Dict, Any, Optional

from core.p2p_communication import P2PNode
from core.sparse_activation import CapabilityRegistry
from core.unlimited_data import UnlimitedDataMesh
from core.financial_consensus import FinancialConsensus
from core.gossip_protocol import GossipProtocol
from core.marl_integration import AgentPolicy
from loguru import logger


class AutonomousBaseAgent:
    def __init__(
        self,
        agent_id: str,
        listen_port: int,
        peer_urls: list[str],
        capabilities: list[str],
    ):
        self.agent_id = agent_id
        self.capabilities = capabilities
        self.current_load = 0.0
        self.reputation = 1.0

        # P2P node
        self.p2p = P2PNode(agent_id, listen_port, peer_urls)
        # register handlers (safe to register before start_server)
        self.p2p.register_handler("query", self._on_query)
        self.p2p.register_handler("fact", self._on_fact)

        # Local capability registry (per-agent view)
        self.cap_registry = CapabilityRegistry()
        self.cap_registry.register(agent_id, capabilities, f"ws://localhost:{listen_port}")

        # Data mesh
        self.data_mesh = UnlimitedDataMesh()

        # Consensus
        self.consensus = FinancialConsensus()

        # Gossip (uses the p2p node)
        self.gossip = GossipProtocol(agent_id, self.p2p)

        # Policy (may be overridden in subclasses). New AgentPolicy() signature expects no agent_id
        try:
            self.policy: Optional[AgentPolicy] = AgentPolicy()
        except Exception:
            # Policy might require heavy deps; subclasses may override
            self.policy = None

    async def start(self):
        # start server
        await self.p2p.start_server()
        logger.info(f"{self.agent_id} listening on ws://localhost:{self.p2p.listen_port}")

    async def _on_query(self, message: Dict[str, Any]):
        query = message.get("query", "")
        ts = message.get("timestamp", time.time())
        logger.debug(f"{self.agent_id} received query={query} ts={ts}")

        should, score = await self.evaluate_query(query)
        if not should:
            logger.debug(f"{self.agent_id} skipping query (score={score:.3f})")
            return

        # Process query
        try:
            result = await self.process_query(query)
        except Exception as e:
            logger.exception("error processing query: %s", e)
            result = {"error": str(e)}

        # Publish fact to peers and ingest locally
        fact_msg = {
            "type": "fact",
            "agent_id": self.agent_id,
            "query": query,
            "result": result,
            "timestamp": time.time()
        }
        # broadcast then locally integrate
        await self.p2p.broadcast(fact_msg)
        # locally integrate knowledge (so gossip protocol can track it)
        await self.gossip.receive_gossip(fact_msg)

    async def _on_fact(self, message: Dict[str, Any]):
        # integrate incoming fact into local gossip KG
        try:
            await self.gossip.receive_gossip(message)
            logger.debug(f"{self.agent_id} integrated fact from {message.get('agent_id')}")
        except Exception:
            logger.exception("error integrating fact")

    async def evaluate_query(self, query: str) -> tuple[bool, float]:
        relevance = sum(1 for cap in self.capabilities if cap in query.lower())
        load_factor = max(0.0, 1.0 - float(self.current_load))
        confidence = float(self.reputation)
        score = relevance * 0.5 + load_factor * 0.3 + confidence * 0.2
        return (score > 0.6), score

    async def process_query(self, query: str) -> Any:
        # Default: use policy if available
        if self.policy is None:
            # no policy: try simple built-in behaviors (e.g., price fetch)
            if "price" in query.lower():
                # best-effort price lookup
                symbol = query.split()[-1].upper()
                price = await self.data_mesh.get_price(symbol)
                return {"price": price}
            return {"info": "no policy available to process query"}

        # If policy exists, attempt to produce a result using streaming API
        state = await self.build_state_vector(query)
        # If state is provided and policy exposes direct predict, try that
        try:
            # If AgentPolicy exposes predict_from_latest_state, prefer streaming flow:
            # feed market ticks if the state contains price
            if isinstance(state, (list, tuple)) and len(state) > 0 and isinstance(state[0], (int, float)):
                # If this is a single price, feed it
                price = float(state[0])
                try:
                    self.policy.feed_market_tick(price)
                except Exception:
                    # Not all policies need feed_market_tick; ignore if absent
                    pass

            # Non-blocking attempt: try predict_from_latest_state (may return None until window ready)
            action = None
            if hasattr(self.policy, "predict_from_latest_state"):
                # poll briefly for prediction (avoid blocking indefinitely)
                deadline = time.time() + 0.5
                while time.time() < deadline:
                    action = self.policy.predict_from_latest_state()
                    if action is not None:
                        break
                    await asyncio.sleep(0.01)
            # fallback: direct model predict if available and state is present
            if action is None and hasattr(self.policy, "model") and state is not None:
                try:
                    action, _ = self.policy.model.predict(state, deterministic=True)
                except Exception:
                    action = None

            # final fallback
            if action is None:
                return {"error": "policy could not produce action"}

            # convert action via interpret_action
            result = await self.interpret_action(action, query)
            # online learning step (light)
            try:
                self.policy.learn(total_timesteps=100)
            except Exception:
                # Learning may be heavy; ignore learning errors at runtime
                logger.debug("policy.learn failed or skipped")
            return result
        except Exception as e:
            logger.exception("process_query error: %s", e)
            return {"error": str(e)}

    async def build_state_vector(self, query: str):
        # default state: try price if mentioned
        if "price" in query.lower():
            symbol = query.split()[-1].upper()
            price = await self.data_mesh.get_price(symbol)
            return [price]
        return [0.0]

    async def interpret_action(self, action, query):
        # default conversion: return action code
        return {"action": int(action), "query": query}

    def update_reputation(self, feedback: float):
        self.reputation = max(0.1, min(1.0, float(self.reputation) * float(feedback)))

    async def broadcast_query(self, query: str):
        msg = {"type": "query", "query": query, "timestamp": time.time()}
        await self.p2p.broadcast(msg)
