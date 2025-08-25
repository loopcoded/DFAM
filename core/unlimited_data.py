# core/unlimited_data.py
import aiohttp
import asyncio
import statistics
import json


class UnlimitedDataMesh:
    def __init__(self):
        # Public endpoints; adjust as needed or inject via config.
        self.ws_sources = [
        # Binance miniTicker stream (no auth)
        "wss://stream.binance.com:9443/ws/btcusdt@miniTicker",
        ]
        self.oracle_rest_urls = [
        "https://api.binance.com/api/v3/ticker/price?symbol={symbol}",
        "https://api.coinbase.com/v2/prices/{symbol}-USD/spot",
        ]
    
    async def _listen_ws_price(self, url: str, symbol: str, out: asyncio.Queue):
        try:
           import websockets
           async with websockets.connect(url) as ws:
             async for raw in ws:
                data = json.loads(raw)
                # Binance miniTicker payload has 'c' = close price; filter symbol
                if str(data.get('s','')).lower() == symbol.lower():
                  price = float(data.get('c'))
                  await out.put(price)
        except Exception:
           return
    
    
    async def _fetch_http_oracle(self, session, url_template, symbol):
       url = url_template.format(symbol=symbol.upper())
       try:
          async with session.get(url, timeout=2) as resp:
            data = await resp.json()
            # Binance REST
            if 'price' in data:
              return float(data['price'])
            # Coinbase REST
            if 'data' in data and 'amount' in data['data']:
              return float(data['data']['amount'])
       except Exception:
          pass
       return None
    
    
    async def get_price(self, symbol: str, timeout_s: float = 1.5) -> float:
       """Return median price from multiple sources (WS + HTTP) within timeout."""
       q: asyncio.Queue = asyncio.Queue()
       ws_tasks = [asyncio.create_task(self._listen_ws_price(url, symbol, q)) for url in self.ws_sources]
       try:
          # Try to get a WS tick quickly
          price = await asyncio.wait_for(q.get(), timeout=timeout_s)
          for t in ws_tasks:
            t.cancel()
          return float(price)
       except Exception:
           for t in ws_tasks:
               t.cancel()
       async with aiohttp.ClientSession() as session:
         tasks = [self._fetch_http_oracle(session, u, symbol) for u in self.oracle_rest_urls]
         results = await asyncio.gather(*tasks, return_exceptions=True)
         prices = [r for r in results if isinstance(r, (int, float)) and r > 0]