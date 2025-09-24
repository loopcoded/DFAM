# agents/market_data_agent.py

import asyncio
import time
import json
import random
import re
import statistics
from typing import Any, Dict, List
import os
import glob, csv
from agents.autonomous_base_agent import AutonomousBaseAgent
from loguru import logger
import websockets

class MarketDataAgent(AutonomousBaseAgent):
    """
    MarketDataAgent: Live streams + AI anomaly detection (rolling z-score and volume spikes).
    Emits semantic_facts over gossip with confidence and short reasoning for real-time use.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str], dataset_sources: Dict[str, str]):
        capabilities = ["price_query", "volume_query", "market_trend", "price", "anomaly_detection"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        
        self.policy = None  # No MARL policy here
        self.dataset_sources = dataset_sources
        
        # Live cache for symbols
        self.live_prices: Dict[str, Dict[str, Any]] = {}
        self.tracked_symbols = ["BTCUSDT", "ETHUSDT", "AAPL", "MSFT", "GOOGL", "TSLA"]
        
        # Rolling buffers for anomaly detection
        self._buffers: Dict[str, Dict[str, List[float]]] = {}
        
        # Tasks
        self.ws_tasks: List[asyncio.Task] = []
        
        # Anomaly parameters (can be tuned live via queries if desired)
        self.window = 30  # ticks for mean/std
        self.max_buffer = 120  # max stored ticks per symbol
        self.z_threshold = 3.0  # anomaly when |z| >= threshold
        self.vol_spike_mult = 2.5  # anomaly when vol >= mult * recent median
        
        # Status tracking
        self.is_loading_complete = False
        self.total_files_processed = 0

    # ---------------- Live feeds ----------------

    async def _replay_csv(self, fname, symbol, sleep_time):
        """Process a single CSV file with improved error handling."""
        try:
            logger.debug(f"{self.agent_id}: Processing {fname} for {symbol}")
            row_count = 0

            if row_count % 1000 == 0:
                logger.info(f"{self.agent_id}: {symbol} - Processed {row_count} rows")
            
            if symbol in ["BTCUSDT", "ETHUSDT", "BNBUSDT"]:
                # Crypto CSVs without headers
                with open(fname) as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) < 6:
                            continue
                        try:
                            price = float(row[4])  # close price column
                            volume = float(row[5])  # volume column
                            await self._on_live_tick(symbol, price, volume)
                            row_count += 1
                            if sleep_time > 0:
                                await asyncio.sleep(sleep_time)
                        except (ValueError, IndexError) as e:
                            logger.debug(f"{self.agent_id}: Skipping malformed row in {fname}: {e}")
                            continue
            else:
                # Stock CSVs with headers
                with open(fname) as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        try:
                            price = float(row.get("close") or row.get("Close") or row.get("price"))
                            volume = float(row.get("volume") or row.get("Volume") or 0.0)
                            await self._on_live_tick(symbol, price, volume)
                            row_count += 1
                            if sleep_time > 0:
                                await asyncio.sleep(sleep_time)
                        except (ValueError, TypeError) as e:
                            logger.debug(f"{self.agent_id}: Skipping malformed row in {fname}: {e}")
                            continue
            
            logger.debug(f"{self.agent_id}: Completed {fname} - processed {row_count} rows")
            return row_count
            
        except Exception as e:
            logger.error(f"{self.agent_id}: Failed to process {fname}: {e}")
            return 0

    # async def start_dataset_feeds(self, sleep_time=0):  # REDUCED sleep time for faster demo
    #     """Replay local datasets for both crypto and stock symbols."""
    #     logger.info(f"{self.agent_id}: Starting dataset feeds...")
        
    #     self.total_files_processed = 0
    #     total_rows_processed = 0
        
    #     try:
    #         # 1️⃣ Crypto datasets
    #         crypto_path = self.dataset_sources.get("crypto", "data")
    #         logger.info(f"{self.agent_id}: Looking for crypto data in: {crypto_path}")
            
    #         if not os.path.exists(crypto_path):
    #             logger.warning(f"{self.agent_id}: Crypto data directory does not exist: {crypto_path}")
    #         else:
    #             for symbol in ["BTCUSDT", "ETHUSDT", "BNBUSDT"]:
    #                 symbol_dir = os.path.join(crypto_path, symbol)
    #                 if not os.path.exists(symbol_dir):
    #                     logger.warning(f"{self.agent_id}: Crypto symbol directory not found: {symbol_dir}")
    #                     continue
                        
    #                 logger.info(f"{self.agent_id}: Processing crypto symbol {symbol} from {symbol_dir}")
    #                 intervals = [d for d in os.listdir(symbol_dir) if os.path.isdir(os.path.join(symbol_dir, d))]
                    
    #                 if not intervals:
    #                     logger.warning(f"{self.agent_id}: No interval directories found for {symbol}")
    #                     continue
                    
    #                 for interval in intervals:
    #                     interval_path = os.path.join(symbol_dir, interval)
    #                     files = sorted(glob.glob(os.path.join(interval_path, "AggregatedMarketCapTop25_Sample.csv")))
    #                     logger.info(f"{self.agent_id}: Found {len(files)} CSV files for {symbol}/{interval}")
                        
    #                     for fname in files:
    #                         rows = await self._replay_csv(fname, symbol, sleep_time)
    #                         total_rows_processed += rows
    #                         self.total_files_processed += 1
                            
    #                         # Progress reporting
    #                         if self.total_files_processed % 5 == 0:
    #                             logger.info(f"{self.agent_id}: Progress - {self.total_files_processed} files, {total_rows_processed} rows processed")
    async def start_dataset_feeds(self, sleep_time=0):
        """Replay single wide-format CSV where each column = symbol."""
        logger.info(f"{self.agent_id}: Starting dataset feeds...")
    
        csv_path = self.dataset_sources.get("crypto", "data/AggregatedMarketCapTop25_Sample.csv")
        if os.path.isdir(csv_path):
            # allow user to pass folder or single-file; prefer explicit file
            csv_path = os.path.join(csv_path, "AggregatedMarketCapTop25_Sample.csv")
    
        if not os.path.exists(csv_path):
            logger.error(f"{self.agent_id}: ❌ Market dataset not found: {csv_path}")
            self.is_loading_complete = True
            return
    
        import pandas as pd
        try:
            df = pd.read_csv(csv_path)
            # infer symbols (columns except typical date column)
            symbols = [c for c in df.columns if c.lower() not in ("date", "timestamp")]
            self.tracked_symbols = symbols  # replace tracked list with CSV symbols
            logger.info(f"{self.agent_id}: Found {len(symbols)} symbols in CSV: {symbols}")
    
            # quick seed: put first row into the live cache so consumers can query immediately
            if len(df) > 0:
                first = df.iloc[0]
                for sym in symbols:
                    try:
                        price = float(first[sym])
                        volume = float(first.get(f"{sym}_volume", 0) or 0) if sym in first.index else 0.0
                        # call same handler used for live ticks
                        await self._on_live_tick(sym, price, volume)
                    except Exception:
                        continue
    
            # stream rows (non-blocking if start() calls create_task for this function)
            rows_processed = 0
            for idx, row in df.iterrows():
                for sym in symbols:
                    try:
                        price = float(row[sym])
                        volume = 1_000_000.0  # synthetic/fallback volume if not provided
                        await self._on_live_tick(sym, price, volume)
                    except Exception:
                        continue
                rows_processed += 1
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
    
            self.total_files_processed = 1
            self.is_loading_complete = True
            logger.info(f"{self.agent_id}: ✅ Loaded {rows_processed} rows for {len(symbols)} symbols")
    
        except Exception as e:
            logger.error(f"{self.agent_id}: ❌ Failed to load dataset: {e}")
            self.is_loading_complete = True
 
        
            # # 2️⃣ Stock datasets (qlib_us)
            # stock_path = self.dataset_sources.get("stocks", "data/qlib_us")
            # stock_features_dir = os.path.join(stock_path, "features")
            # logger.info(f"{self.agent_id}: Looking for stock data in: {stock_features_dir}")
            
            # if not os.path.exists(stock_features_dir):
            #     logger.warning(f"{self.agent_id}: Stock features directory does not exist: {stock_features_dir}")
            # else:
            #     stock_symbols = [d for d in os.listdir(stock_features_dir) if os.path.isdir(os.path.join(stock_features_dir, d))]
            #     logger.info(f"{self.agent_id}: Found {len(stock_symbols)} stock symbols in features directory")
                
            #     for symbol in stock_symbols[:2]:  # Limit to first 10 symbols for demo
            #         sym_dir = os.path.join(stock_features_dir, symbol)
            #         files = sorted(glob.glob(os.path.join(sym_dir, "*.csv")))
                    
            #         if files:
            #             logger.info(f"{self.agent_id}: Found {len(files)} CSV files for stock {symbol}")
                        
            #             for fname in files[:2]:  # Limit to first 2 files per symbol for demo
            #                 rows = await self._replay_csv(fname, symbol, sleep_time)
            #                 total_rows_processed += rows
            #                 self.total_files_processed += 1
                            
            #                 # Progress reporting
            #                 if self.total_files_processed % 5 == 0:
            #                     logger.info(f"{self.agent_id}: Progress - {self.total_files_processed} files, {total_rows_processed} rows processed")
            
            # Mark loading as complete
            self.is_loading_complete = True
            # logger.info(f"{self.agent_id}: ✅ Dataset feeds COMPLETED! Files: {self.total_files_processed}, Rows: {total_rows_processed}")
            logger.info(f"{self.agent_id}: Live prices cached for {len(self.live_prices)} symbols")
            
        except Exception as e:
            logger.error(f"{self.agent_id}: ❌ Fatal error in start_dataset_feeds: {e}")
            self.is_loading_complete = True  # Mark as complete to prevent hanging

    # Add readiness check method
    def is_ready(self) -> bool:
        """Check if agent is ready for queries."""
        has_prices = len(self.live_prices) >= len(self.tracked_symbols)
        return self.is_loading_complete and has_prices

    
    # async def _binance_websocket_feed(self, symbol: str):
    #     """Connect to Binance WebSocket and stream live crypto prices."""
    #     url = f"wss://stream.binance.com:9443/ws/{symbol.lower()}@ticker"
    #     try:
    #         async with websockets.connect(url) as websocket:
    #             logger.info(f"{self.agent_id}: Connected to Binance stream for {symbol}")
    #             async for message in websocket:
    #                 data = json.loads(message)
    #                 price = float(data.get('c', 0))
    #                 volume = float(data.get('v', 0))
    #                 await self._on_live_tick(symbol, price, volume)
    #     except asyncio.CancelledError:
    #         logger.info(f"{self.agent_id}: Binance feed task cancelled for {symbol}")
    #     except Exception as e:
    #         logger.warning(f"{self.agent_id}: Binance WebSocket error for {symbol}: {e}")
    #         await asyncio.sleep(5)
    #         if not any(task.cancelled() for task in self.ws_tasks):
    #             self.ws_tasks.append(asyncio.create_task(self._binance_websocket_feed(symbol)))

    # async def _simulate_stock_feed(self, symbol: str):
    #     """Simulate realistic stock price movements."""
    #     base_prices = {"AAPL": 175.0, "MSFT": 340.0, "GOOGL": 2800.0, "TSLA": 250.0, "AMZN": 3200.0}
    #     base_price = base_prices.get(symbol, 100.0)
    #     current_price = base_price
    #     logger.info(f"{self.agent_id}: Started simulated feed for {symbol} at ${base_price}")
    #     try:
    #         while True:
    #             change_pct = random.gauss(0, 0.002)
    #             current_price *= (1 + change_pct)
    #             current_price = max(base_price * 0.5, min(base_price * 2.0, current_price))
    #             volume = random.randint(1_000_000, 50_000_000)
    #             await self._on_live_tick(symbol, current_price, volume)
    #             await asyncio.sleep(random.uniform(1.0, 5.0))
    #     except asyncio.CancelledError:
    #         logger.info(f"{self.agent_id}: Stock feed simulation cancelled for {symbol}")
    #     except Exception as e:
    #         logger.error(f"{self.agent_id}: Error in stock feed for {symbol}: {e}")
    #         await asyncio.sleep(1)

    # ---------------- Core tick handling ----------------

    async def _on_live_tick(self, symbol: str, price: float, volume: float):
        # Update live cache
        self.live_prices[symbol] = {
            "price": float(price),
            "volume": float(volume),
            "timestamp": time.time(),
            "symbol": symbol
        }

        # Update rolling buffers
        buf = self._buffers.setdefault(symbol, {"prices": [], "volumes": []})
        buf["prices"].append(float(price))
        buf["volumes"].append(float(volume))
        if len(buf["prices"]) > self.max_buffer:
            buf["prices"] = buf["prices"][-self.max_buffer:]
            buf["volumes"] = buf["volumes"][-self.max_buffer:]

        # Emit the legacy price_update fact for compatibility
        await self._broadcast_price_update(symbol, price, volume)

        # Run anomaly detectors and emit semantic_facts if triggered
        await self._maybe_emit_anomaly(symbol, buf)

    async def _maybe_emit_anomaly(self, symbol: str, buf: Dict[str, List[float]]):
        prices = buf["prices"]
        vols = buf["volumes"]
        if len(prices) < max(5, self.window):
            return

        # Price z-score anomaly
        recent = prices[-self.window:]
        m = statistics.mean(recent)
        s = statistics.pstdev(recent) or 1e-6
        z = (prices[-1] - m) / s

        # Volume spike anomaly
        vmid = statistics.median(vols[-self.window:])
        vspike = vols[-1] >= self.vol_spike_mult * (vmid or 1.0)

        reasoning = []
        anomalies = {}
        conf = 0.0

        if abs(z) >= self.z_threshold:
            anomalies["price_z"] = float(z)
            reasoning.append(f"price z-score {z:.2f} vs mean {m:.4f}, std {s:.4f}")
            conf = max(conf, min(0.95, 0.6 + min(abs(z) / 5.0, 0.35)))

        if vspike:
            anomalies["volume_spike"] = float(vols[-1] / (vmid or 1.0))
            reasoning.append(f"volume spike {vols[-1]:.2f} vs median {vmid:.2f}")
            conf = max(conf, 0.7)

        if not anomalies:
            return

        # Compose semantic anomaly fact
        result = {
            "symbol": symbol,
            "anomalies": anomalies,
            "price": float(prices[-1]),
            "timestamp": time.time()
        }
        msg = self._wrap_semantic(
            performative="INFORM",
            query=f"market_anomaly {symbol}",
            result=result,
            ttl=2,
            confidence=conf,
            reasoning=reasoning,
            mtype="semantic_fact",
        )
        await self._emit_semantic(msg)

    # ---------------- Legacy APIs kept for compatibility ----------------

    async def _broadcast_price_update(self, symbol: str, price: float, volume: float):
        """Broadcast live price updates to the mesh (legacy fact for existing consumers)."""
        fact = {
            "type": "fact",
            "agent_id": self.agent_id,
            "query": f"price_update {symbol}",
            "result": {
                "symbol": symbol,
                "price": float(price),
                "volume": float(volume),
                "timestamp": time.time(),
                "source": "live_feed"
            },
            "timestamp": time.time()
        }
        await self.p2p.broadcast(fact)
        await self.gossip.receive_gossip(fact)

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Price query via live cache or UnlimitedDataMesh fallback."""
        start = time.time()
        # Accept letters and digits, 2-10 chars (covers tokens like BTCUSDT, AAPL, etc.)
        match = re.search(r"\b[A-Z0-9]{2,10}\b", query.upper())
        if not match:
            return {"error": "no symbol found in query"}
    
        symbol = match.group(0).upper()
    
        # prefer live cache if fresh
        data = self.live_prices.get(symbol)
        if data and (time.time() - data.get("timestamp", 0) < 30):
            return {
                "symbol": symbol,
                "price": data["price"],
                "volume": data["volume"],
                "data_age_seconds": time.time() - data["timestamp"],
                "latency": time.time() - start,
                "source": "live_cache"
            }
    
        # fallback to data mesh (may return None)
        try:
            price = await self.data_mesh.get_price(symbol)
            if price is None:
                return {"error": f"price unavailable for {symbol}"}
            return {
                "symbol": symbol,
                "price": float(price),
                "volume": 0,
                "data_age_seconds": 0,
                "latency": time.time() - start,
                "source": "api_fallback"
            }
        except Exception as e:
            logger.error(f"{self.agent_id}: Failed to get price for {symbol}: {e}")
            return {"error": f"price unavailable for {symbol}"}
 
 
    async def start(self):
        await super().start()
        asyncio.create_task(self.start_dataset_feeds())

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
