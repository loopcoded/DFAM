# agents/trading_agent.py

import asyncio
import time
from typing import Any, Dict, List
from agents.autonomous_base_agent import AutonomousBaseAgent
from core.marl_integration import AgentPolicy
from loguru import logger

class TradingAgent(AutonomousBaseAgent):
    """
    TradingAgent: Enhanced with continuous live data streaming into MARL policy.
    Receives live price feeds and makes real-time trading decisions.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["trade", "trade_signal"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        
        # Initialize MARL policy
        try:
            self.policy = AgentPolicy()
        except Exception:
            self.policy = None
            logger.warning(f"{self.agent_id}: Failed to initialize policy")
        
        # Portfolio state
        self.cash_pct = 1.0
        self.position_pct = 0.0
        self.last_prices = {}
        self.current_symbol = None
        
        # Live data streaming
        self.price_feed_active = False
        self.price_buffer = {}

    async def start_price_streaming(self):
        """Start consuming live price feeds from MarketDataAgent via gossip."""
        
        # Override the fact handler to capture live price feeds
        original_on_fact = self._on_fact
        
        async def enhanced_on_fact(message: Dict[str, Any]):
            # Call original handler first
            await original_on_fact(message)
            
            # Process price updates for MARL feeding
            result = message.get("result", {})
            query = message.get("query", "")
            
            if "price_update" in query and isinstance(result, dict):
                symbol = result.get("symbol")
                price = result.get("price")
                
                if symbol and price:
                    await self._feed_price_to_policy(symbol, float(price))
        
        # Replace the handler
        self._on_fact = enhanced_on_fact
        self.price_feed_active = True
        
        logger.info(f"{self.agent_id}: Started live price streaming integration")

    async def _feed_price_to_policy(self, symbol: str, price: float):
        """Feed live price tick to MARL policy environment."""
        try:
            if self.policy is not None:
                # Store latest price
                self.last_prices[symbol] = price
                
                # If this is our current trading symbol, feed to policy
                if self.current_symbol == symbol or self.current_symbol is None:
                    self.policy.feed_market_tick(price)
                    
                    # Update price buffer for state building
                    if symbol not in self.price_buffer:
                        self.price_buffer[symbol] = []
                    
                    self.price_buffer[symbol].append({
                        "price": price,
                        "timestamp": time.time()
                    })
                    
                    # Keep only recent prices (last 100 ticks)
                    if len(self.price_buffer[symbol]) > 100:
                        self.price_buffer[symbol] = self.price_buffer[symbol][-100:]
                        
        except Exception as e:
            logger.debug(f"{self.agent_id}: Error feeding price to policy: {e}")

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Enhanced trading query processing with live data integration."""
        start = time.time()
        tokens = query.lower().split()
        
        if "trade" not in tokens or len(tokens) < 2:
            return {"error": "invalid trade query format"}
        
        symbol = tokens[-1].upper()
        self.current_symbol = symbol
        
        # Get latest price from cache or fetch fresh
        price = self.last_prices.get(symbol)
        if not price:
            try:
                price = await self.data_mesh.get_price(symbol)
                await self._feed_price_to_policy(symbol, float(price))
            except Exception as e:
                logger.error(f"Failed to get price for {symbol}: {e}")
                return {"error": f"price unavailable for {symbol}"}
        
        # Wait for policy to have sufficient window if needed
        action = await self._get_policy_action(symbol, price)
        
        if action is None:
            action = 0  # Default HOLD
            
        # Execute trading logic
        result = await self._execute_trade_action(symbol, action, price)
        
        # Update latency
        result["latency"] = time.time() - start
        
        logger.info(f"{self.agent_id}: {result['signal']} {symbol} @${price:.2f} (action={action}) in {result['latency']:.3f}s")
        
        return result

    async def _get_policy_action(self, symbol: str, price: float) -> int:
        """Get action from MARL policy with enhanced state building."""
        if self.policy is None:
            return 0
        
        action = None
        
        # Try streaming prediction first
        if hasattr(self.policy, "predict_from_latest_state"):
            # Brief polling for policy readiness
            deadline = time.time() + 0.3
            while time.time() < deadline:
                action = self.policy.predict_from_latest_state()
                if action is not None:
                    break
                await asyncio.sleep(0.01)
        
        # Fallback to direct model prediction with enhanced state
        if action is None and hasattr(self.policy, "model"):
            try:
                state = await self._build_enhanced_state(symbol, price)
                if state is not None:
                    action, _ = self.policy.model.predict(state, deterministic=True)
            except Exception as e:
                logger.debug(f"Model prediction failed: {e}")
        
        return int(action) if action is not None else 0

    async def _build_enhanced_state(self, symbol: str, current_price: float) -> List[float]:
        """Build enhanced state vector using live price history and market context."""
        try:
            # Base state with current price
            state = [current_price / 1000.0, self.cash_pct, self.position_pct]
            
            # Add price history features if available
            if symbol in self.price_buffer and len(self.price_buffer[symbol]) > 1:
                prices = [tick["price"] for tick in self.price_buffer[symbol][-20:]]
                
                # Calculate technical indicators
                if len(prices) >= 2:
                    # Short-term return
                    ret_1 = (prices[-1] - prices[-2]) / prices[-2] if prices[-2] > 0 else 0
                    state.append(ret_1)
                    
                    # Volatility
                    if len(prices) >= 5:
                        returns = [(prices[i] - prices[i-1]) / prices[i-1] 
                                 for i in range(1, len(prices)) if prices[i-1] > 0]
                        vol = float(np.std(returns)) if returns else 0
                        state.append(vol)
                    else:
                        state.append(0.0)
                else:
                    state.extend([0.0, 0.0])
            else:
                state.extend([0.0, 0.0])
            
            # Add market sentiment from gossip knowledge
            sentiment_score = await self._get_market_sentiment(symbol)
            state.append(sentiment_score)
            
            # Pad or truncate to expected size (7 features for compatibility)
            while len(state) < 7:
                state.append(0.0)
            state = state[:7]
            
            return state
            
        except Exception as e:
            logger.debug(f"Error building enhanced state: {e}")
            return [current_price / 1000.0, 0.0, 0.0, self.cash_pct, self.position_pct, 0.0, 0.0]

    async def _get_market_sentiment(self, symbol: str) -> float:
        """Extract sentiment score from gossip knowledge."""
        try:
            facts = self.gossip.search_knowledge("sentiment")
            for fact in facts:
                result = fact.get("result", {})
                if result.get("symbol") == symbol:
                    return float(result.get("sentiment_score", 0.0))
            return 0.0
        except:
            return 0.0

    async def _execute_trade_action(self, symbol: str, action: int, price: float) -> Dict[str, Any]:
        """Execute trading action and update portfolio state."""
        result = {
            "symbol": symbol,
            "price": price,
            "action_code": action
        }
        
        position_size = 0.1  # 10% position sizing
        
        if int(action) == 1 and self.cash_pct > position_size:
            # BUY signal
            result["signal"] = "BUY"
            self.position_pct += position_size
            self.cash_pct -= position_size
            result["trade_executed"] = True
            
        elif int(action) == 2 and self.position_pct > position_size:
            # SELL signal
            result["signal"] = "SELL"
            self.position_pct -= position_size
            self.cash_pct += position_size
            result["trade_executed"] = True
            
        else:
            # HOLD signal
            result["signal"] = "HOLD"
            result["trade_executed"] = False
        
        # Update portfolio state
        result["cash_pct"] = round(self.cash_pct, 3)
        result["position_pct"] = round(self.position_pct, 3)
        result["portfolio_value"] = round(self.cash_pct + (self.position_pct * price / 100.0), 3)
        
        # Background learning with live data
        if self.policy is not None:
            asyncio.create_task(self._background_learning())
        
        return result

    async def _background_learning(self):
        """Lightweight background learning with live data."""
        try:
            if self.policy is not None:
                # Small learning steps to adapt to live market data
                self.policy.learn(total_timesteps=50)
        except Exception as e:
            logger.debug(f"Background learning skipped: {e}")

    async def start(self):
        """Start the trading agent with live data integration."""
        await super().start()
        
        # Start price streaming integration
        await self.start_price_streaming()
        
        # Start periodic portfolio reporting
        async def portfolio_report_loop():
            while True:
                try:
                    fact = {
                        "type": "fact",
                        "agent_id": self.agent_id,
                        "query": "portfolio_status",
                        "result": {
                            "cash_pct": self.cash_pct,
                            "position_pct": self.position_pct,
                            "active_symbols": list(self.last_prices.keys()),
                            "timestamp": time.time()
                        },
                        "timestamp": time.time()
                    }
                    
                    await self.p2p.broadcast(fact)
                    await self.gossip.receive_gossip(fact)
                    
                    await asyncio.sleep(30)  # Report every 30 seconds
                    
                except Exception as e:
                    logger.error(f"Error in portfolio report loop: {e}")
                    await asyncio.sleep(10)
        
        asyncio.create_task(portfolio_report_loop())

# Need numpy for calculations
import numpy as np