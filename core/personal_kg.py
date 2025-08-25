# personal_kg.py

import networkx as nx
from typing import Any, Dict, List, Tuple
from sentence_transformers import SentenceTransformer
import numpy as np


class PersonalKG:
    """
    Personal Knowledge Graph for an agent.
    Stores agent's private knowledge, reasoning traces, and historical experiences.
    """

    def __init__(self, agent_id: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self.agent_id = agent_id
        self.graph = nx.DiGraph()
        self.embedding_model = SentenceTransformer(embedding_model)

    def add_experience(self, observation: str, action: str, reward: float):
        """
        Add an agent experience node with embedding + link to action & reward.
        """
        embedding = self.embedding_model.encode(observation)
        node_id = f"exp_{len(self.graph)}"

        self.graph.add_node(node_id, 
                            type="experience",
                            observation=observation,
                            action=action,
                            reward=reward,
                            embedding=embedding)

        # link it temporally to previous experience
        if len(self.graph.nodes) > 1:
            last_node = list(self.graph.nodes)[-2]
            self.graph.add_edge(last_node, node_id, relation="next")

        return node_id

    def query_similar(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve most relevant past experiences using cosine similarity.
        """
        query_emb = self.embedding_model.encode(query)
        results = []

        for node, data in self.graph.nodes(data=True):
            if "embedding" in data:
                sim = np.dot(query_emb, data["embedding"]) / (
                    np.linalg.norm(query_emb) * np.linalg.norm(data["embedding"])
                )
                results.append((node, sim, data))

        results.sort(key=lambda x: x[1], reverse=True)
        return [{"node": n, "similarity": s, "data": d} for n, s, d in results[:top_k]]

    def summarize_knowledge(self) -> str:
        """
        Summarize the agent’s KG (useful to push into SharedKGManager).
        """
        exp_count = len([n for n, d in self.graph.nodes(data=True) if d["type"] == "experience"])
        avg_reward = np.mean([d["reward"] for _, d in self.graph.nodes(data=True) if "reward" in d]) if exp_count > 0 else 0.0

        return f"Agent {self.agent_id}: {exp_count} experiences, avg_reward={avg_reward:.2f}"
