# core/performance_optimizer.py

import asyncio
import mmap
import pickle

class IPCFastBroadcast:
    """Use shared memory and asyncio for sub-millisecond IPC."""
    def __init__(self, size: int = 2**20):
        self.shm = mmap.mmap(-1, size)

    def broadcast(self, message):
        data = pickle.dumps(message)
        self.shm.seek(0)
        self.shm.write(data)

    def receive(self):
        self.shm.seek(0)
        raw = self.shm.read()
        try:
            return pickle.loads(raw)
        except Exception:
            return None

# Async helper
async def wait_with_timeout(coro, timeout: float):
    try:
        return await asyncio.wait_for(coro, timeout)
    except asyncio.TimeoutError:
        return None
