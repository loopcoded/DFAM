# core/gossip_protocol.py
import asyncio
import random
import time
from typing import Dict, Any, List
from .p2p_communication import P2PNode


class GossipProtocol:
   """
   Epidemic/gossip protocol for knowledge propagation. Reuses a provided P2PNode.
   """
   def __init__(self, agent_id: str, p2p: P2PNode):
       self.agent_id = agent_id
       self.p2p = p2p
       self.knowledge_base: Dict[str, Dict[str, Any]] = {}
       self.gossip_history: Dict[str, List[str]] = {} # Track which knowledge items have been gossiped to which peers

   async def receive_gossip(self, message: Dict[str, Any]):
       # Handle incoming gossip message from a peer.
       # message: { 'type': 'fact', 'agent_id': str, 'query': str, 'result': Any, 'timestamp': float }
       key = f"{message['agent_id']}::{message.get('query','')}::{message.get('timestamp',0.0)}"
       if key in self.knowledge_base:
           return # idempotent
       self.knowledge_base[key] = {
       'message': message,
       'received_at': time.time(),
       'source': message.get('agent_id')
       }
       self.gossip_history[key] = []
       asyncio.create_task(self._gossip_to_peers(key, message))
   
   
   async def _gossip_to_peers(self, key: str, message: Dict[str, Any]):
       """
        Gossip a knowledge item to random subset of peers.
        """
       await asyncio.sleep(random.uniform(0.05, 0.2))
       num_peers = max(1, int(len(self.p2p.peer_urls) ** 0.5))
       # Avoid repeatedly sending to the same peers for this key
       already = set(self.gossip_history.get(key, []))
       candidates = [p for p in self.p2p.peer_urls if p not in already]
       targets = random.sample(candidates, k=min(num_peers, len(candidates))) if candidates else []
       self.gossip_history[key].extend(targets)
       if targets:
        await self.p2p.broadcast(message, peers=targets, fanout=len(targets))
   
   
   def get_all_knowledge(self) -> List[Dict[str, Any]]:
      return [item['message'] for item in self.knowledge_base.values()] #Return all known knowledge messages.
   
   
   def search_knowledge(self, query: str) -> List[Dict[str, Any]]:
      q = (query or "").lower()
      return [e['message'] for e in self.knowledge_base.values() if q in e['message'].get('query','').lower()]