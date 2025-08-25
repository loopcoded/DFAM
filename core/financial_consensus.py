# core/financial_consensus.py

import numpy as np
from typing import List, Dict

class FinancialConsensus:
    """Consensus on critical decisions using weighted voting."""
    def __init__(self, threshold: float = 0.67):
        self.threshold = threshold  # e.g., 2/3 majority

    def reach_consensus(self, votes: List[Dict]) -> Dict:
        """
        votes: list of {"agent_id": str, "reputation": float, "decision": any}
        Returns decision if any option passes threshold, else {}
        """
        if not votes:
            return {}
        # Group by decision
        decision_groups: Dict[str, float] = {}
        for v in votes:
            key = str(v["decision"])
            decision_groups.setdefault(key, 0.0)
            decision_groups[key] += v["reputation"]
        total = sum(v["reputation"] for v in votes)
        for decision, weight in decision_groups.items():
            if weight / total >= self.threshold:
                return {"decision": decision, "confidence": weight / total}
        return {}

# Example:
# fc = FinancialConsensus()
# fc.reach_consensus([{"agent_id":"A","reputation":0.5,"decision":"buy"},
#                     {"agent_id":"B","reputation":0.6,"decision":"buy"},
#                     {"agent_id":"C","reputation":0.2,"decision":"sell"}])
