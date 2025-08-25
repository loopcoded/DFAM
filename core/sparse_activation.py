# core/sparse_activation.py

from typing import Dict, List

class CapabilityRegistry:
    """Keeps track of agent capabilities and load status."""
    def __init__(self):
        self.registry: Dict[str, Dict] = {}  
        # {agent_id: {"capabilities": [...], "load": 0.0, "peer_url": str}}

    def register(self, agent_id: str, capabilities: List[str], peer_url: str):
        self.registry[agent_id] = {
            "capabilities": capabilities,
            "load": 0.0,
            "peer_url": peer_url
        }

    def update_load(self, agent_id: str, load: float):
        if agent_id in self.registry:
            self.registry[agent_id]["load"] = load

    def select_agents(self, required_skills: List[str], max_agents: int = 3) -> List[str]:
        """Return top agents matching required_skills, low load first."""
        scored = []
        for aid, info in self.registry.items():
            match_score = sum(1 for skill in required_skills if skill in info["capabilities"])
            # lower load is better
            load_score = 1.0 - min(info["load"], 1.0)
            score = match_score * 0.6 + load_score * 0.4
            scored.append((aid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [aid for aid, _ in scored[:max_agents]]

# Example:
# registry = CapabilityRegistry()
# registry.register("AgentA", ["trading","market"], "ws://localhost:8001")
# selected = registry.select_agents(["trading"], max_agents=2)
