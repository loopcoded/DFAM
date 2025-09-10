# core/unlimited_data.py
import aiohttp
import asyncio
import statistics
import json
import time

class UnlimitedDataMesh:
    def __init__(self):
        # # Public endpoints; adjust as needed or inject via config.
        # self.ws_sources = [
        #     # Binance miniTicker stream (no auth) - kept for opportunistic streaming,
        #     # but note: we will not block waiting for WS forever in get_price()
        #     "wss://stream.binance.com:9443/ws/btcusdt@miniTicker",
        # ]
        # self.oracle_rest_urls = [
        #     "https://api.binance.com/api/v3/ticker/price?symbol={symbol}",
        #     "https://api.coinbase.com/v2/prices/{symbol}-USD/spot",
        # ]
        self._cache = {}
        self._cache_lock = asyncio.Lock()
        self.local_price_cache = {}

    async def set_local_price(self, symbol, price):
       async with self._cache_lock:
           self._cache[symbol] = (float(price), time.time())
        
    async def get_price(self, symbol, timeout_s: float = 1.5):
        symbol = symbol.upper()
        async with self._cache_lock:
            cached = self._cache.get(symbol)
            if cached and (time.time() - cached[1]) < 3600:
                return float(cached[0])
        # Never hit any API in dataset mode! 
        return None
    
    # async def _listen_ws_price_once(self, url: str, symbol: str, out: asyncio.Queue, timeout: float):
    #     """
    #     Try to get a single WS tick quickly; time-limited.
    #     """
    #     try:
    #         import websockets
    #         async with websockets.connect(url, ping_interval=None) as ws:
    #             # read until timeout or first matching message
    #             while True:
    #                 raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
    #                 data = json.loads(raw)
    #                 if str(data.get('s', '')).lower() == symbol.lower():
    #                     # Binance miniTicker payload has 'c' = close price
    #                     p = data.get('c') or data.get('c', None)
    #                     if p is not None:
    #                         price = float(p)
    #                         await out.put(price)
    #                         return
    #     except Exception:
    #         return

    # async def _fetch_http_oracle(self, session, url_template, symbol):
    #    url = url_template.format(symbol=symbol.upper())
    #    try:
    #       async with session.get(url, timeout=2) as resp:
    #         data = await resp.json()
    #         # Binance REST
    #         if isinstance(data, dict) and 'price' in data:
    #           return float(data['price'])
    #         # Coinbase REST
    #         if isinstance(data, dict) and 'data' in data and 'amount' in data['data']:
    #           return float(data['data']['amount'])
    #    except Exception:
    #       pass
    #    return None

       
    # async def get_price(self, symbol: str, timeout_s: float = 1.5) -> float | None:
    #    """
    #    Return a price or None. Strategy:
    #      1) Try a single WS tick from configured WS URLs (short timeout)
    #      2) Fallback to HTTP oracles (parallel requests)
    #      3) Update small in-memory cache if we got a price
    #    """
    #    symbol = symbol.upper()
    #    q: asyncio.Queue = asyncio.Queue(maxsize=1)

    #    # Try WS sources (attempts in parallel but bounded by timeout)
    #    ws_tasks = []
    #    for url in self.ws_sources:
    #        ws_tasks.append(asyncio.create_task(self._listen_ws_price_once(url, symbol, q, timeout_s)))

    #    try:
    #       price = await asyncio.wait_for(q.get(), timeout=timeout_s)
    #       # cancel ws tasks
    #       for t in ws_tasks:
    #          t.cancel()
    #       # store cache
    #       async with self._cache_lock:
    #          self._cache[symbol] = (float(price), time.time())
    #       return float(price)
    #    except Exception:
    #        # cancel web socket listeners; they may be long-running otherwise
    #        for t in ws_tasks:
    #            try:
    #                t.cancel()
    #            except Exception:
    #                pass

    #    # HTTP fallback
    #    try:
    #        async with aiohttp.ClientSession() as session:
    #            tasks = [self._fetch_http_oracle(session, u, symbol) for u in self.oracle_rest_urls]
    #            results = await asyncio.gather(*tasks, return_exceptions=True)
    #            prices = [r for r in results if isinstance(r, (int, float)) and r > 0]
    #            if prices:
    #                median = float(sorted(prices)[len(prices)//2])
    #                async with self._cache_lock:
    #                    self._cache[symbol] = (median, time.time())
    #                return median
    #    except Exception:
    #        pass

    #    # if we have cached recent price, return it (freshness window e.g., 300s)
    #    async with self._cache_lock:
    #        cached = self._cache.get(symbol)
    #        if cached and (time.time() - cached[1]) < 300:
    #            return float(cached[0])

    #    # no price available
    #    return None
