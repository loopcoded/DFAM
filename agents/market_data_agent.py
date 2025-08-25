# agents/market_data_agent.py
import asyncio
import time
import json
import random
import re
from typing import Any, Dict, List
from agents.autonomous_base_agent import AutonomousBaseAgent
from loguru import logger
import websockets


class MarketDataAgent(AutonomousBaseAgent):
    """
    MarketDataAgent: Real-time market data aggregation with live feeds.
    Streams data from multiple WebSocket sources and broadcasts updates to the mesh.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["price_query", "volume_query", "market_trend", "price"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)

        self.policy = None  # No RL policy

        # Live cache for symbols
        self.live_prices: Dict[str, Dict[str, Any]] = {}
        self.tracked_symbols = ["BTCUSDT", "ETHUSDT", "AAPL", "MSFT", "GOOGL", "TSLA"]

        # Task management
        self.ws_tasks: List[asyncio.Task] = []

    async def start_live_feeds(self):
        """Start continuous live feeds for crypto and stock symbols."""

        binance_symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "DOTUSDT"]
        stock_symbols = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]

        # Start crypto feeds
        for symbol in binance_symbols:
            task = asyncio.create_task(self._binance_websocket_feed(symbol))
            self.ws_tasks.append(task)

        # Start simulated stock feeds
        for symbol in stock_symbols:
            task = asyncio.create_task(self._simulate_stock_feed(symbol))
            self.ws_tasks.append(task)

        logger.info(f"{self.agent_id}: Started live feeds for {len(binance_symbols + stock_symbols)} symbols")

    async def _binance_websocket_feed(self, symbol: str):
        """Connect to Binance WebSocket and stream live crypto prices."""
        url = f"wss://stream.binance.com:9443/ws/{symbol.lower()}@ticker"

        try:
            async with websockets.connect(url) as websocket:
                logger.info(f"{self.agent_id}: Connected to Binance stream for {symbol}")

                async for message in websocket:
                    data = json.loads(message)
                    price = float(data.get('c', 0))
                    volume = float(data.get('v', 0))

                    self.live_prices[symbol] = {
                        "price": price,
                        "volume": volume,
                        "timestamp": time.time(),
                        "symbol": symbol
                    }

                    await self._broadcast_price_update(symbol, price, volume)

        except asyncio.CancelledError:
            logger.info(f"{self.agent_id}: Binance feed task cancelled for {symbol}")
        except Exception as e:
            logger.warning(f"{self.agent_id}: Binance WebSocket error for {symbol}: {e}")
            await asyncio.sleep(5)
            # Retry connection
            if not any(task.cancelled() for task in self.ws_tasks):
                self.ws_tasks.append(asyncio.create_task(self._binance_websocket_feed(symbol)))

    async def _simulate_stock_feed(self, symbol: str):
        """Simulate realistic stock price movements."""
        base_prices = {"AAPL": 175.0, "MSFT": 340.0, "GOOGL": 2800.0, "TSLA": 250.0, "AMZN": 3200.0}
        base_price = base_prices.get(symbol, 100.0)
        current_price = base_price

        logger.info(f"{self.agent_id}: Started simulated feed for {symbol} at ${base_price}")

        try:
            while True:
                change_pct = random.gauss(0, 0.002)
                current_price *= (1 + change_pct)
                current_price = max(base_price * 0.5, min(base_price * 2.0, current_price))
                volume = random.randint(1000000, 50000000)

                self.live_prices[symbol] = {
                    "price": round(current_price, 2),
                    "volume": volume,
                    "timestamp": time.time(),
                    "symbol": symbol
                }

                await self._broadcast_price_update(symbol, current_price, volume)
                await asyncio.sleep(random.uniform(1.0, 5.0))

        except asyncio.CancelledError:
            logger.info(f"{self.agent_id}: Stock feed simulation cancelled for {symbol}")
        except Exception as e:
            logger.error(f"{self.agent_id}: Error in stock feed for {symbol}: {e}")
            await asyncio.sleep(1)

    async def _broadcast_price_update(self, symbol: str, price: float, volume: float):
        """Broadcast live price updates to the mesh."""
        fact = {
            "type": "fact",
            "agent_id": self.agent_id,
            "query": f"price_update {symbol}",
            "result": {
                "symbol": symbol,
                "price": price,
                "volume": volume,
                "timestamp": time.time(),
                "source": "live_feed"
            },
            "timestamp": time.time()
        }

        await self.p2p.broadcast(fact)
        await self.gossip.receive_gossip(fact)

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process price queries using live cache or UnlimitedDataMesh fallback."""
        start = time.time()

        # Extract symbol using regex
        match = re.search(r"\b[A-Z]{2,5}\b", query.upper())
        if not match:
            return {"error": "no symbol found in query"}
        symbol = match.group(0)

        if symbol in self.live_prices:
            data = self.live_prices[symbol]
            latency = time.time() - start
            return {
                "symbol": symbol,
                "price": data["price"],
                "volume": data["volume"],
                "data_age_seconds": time.time() - data["timestamp"],
                "latency": latency,
                "source": "live_cache"
            }

        # Fallback
        try:
            price = await self.data_mesh.get_price(symbol)
            latency = time.time() - start
            return {
                "symbol": symbol,
                "price": float(price),
                "volume": 0,
                "data_age_seconds": 0,
                "latency": latency,
                "source": "api_fallback"
            }
        except Exception as e:
            logger.error(f"{self.agent_id}: Failed to get price for {symbol}: {e}")
            return {"error": f"price unavailable for {symbol}"}

    async def start(self):
        await super().start()

        # Start live feeds
        await self.start_live_feeds()

        # Background status loop
        async def status_loop():
            try:
                while True:
                    active_feeds = len([s for s, data in self.live_prices.items()
                                        if time.time() - data["timestamp"] < 30])
                    fact = {
                        "type": "fact",
                        "agent_id": self.agent_id,
                        "query": "status_update",
                        "result": {
                            "status": "active",
                            "active_feeds": active_feeds,
                            "total_symbols": len(self.live_prices),
                            "timestamp": time.time()
                        },
                        "timestamp": time.time()
                    }
                    await self.p2p.broadcast(fact)
                    await self.gossip.receive_gossip(fact)
                    await asyncio.sleep(60)
            except asyncio.CancelledError:
                logger.info(f"{self.agent_id}: Status loop cancelled")
            except Exception as e:
                logger.error(f"{self.agent_id}: Status loop error: {e}")
                await asyncio.sleep(10)

        self.ws_tasks.append(asyncio.create_task(status_loop()))

    async def stop(self):
        """Cleanly cancel all live feed tasks."""
        logger.info(f"{self.agent_id}: Stopping live feeds...")
        for task in self.ws_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.ws_tasks.clear()

        if hasattr(super(), "stop"):
            await super().stop()
