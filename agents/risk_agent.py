# agents/risk_agent.py

import asyncio
import time
from typing import Any, Dict, List
from agents.autonomous_base_agent import AutonomousBaseAgent
from loguru import logger

class RiskAgent(AutonomousBaseAgent):
    """
    RiskAgent: Advanced real-time risk monitoring with live portfolio tracking.
    Monitors exposures, correlations, and market risk factors continuously.
    """

    def __init__(self, agent_id: str, listen_port: int, peer_urls: List[str]):
        capabilities = ["risk", "risk_query", "compliance_check", "exposure"]
        super().__init__(agent_id, listen_port, peer_urls, capabilities)
        
        self.policy = None
        
        # Risk monitoring parameters
        self.max_position_exposure = 0.25  # 25% max per position
        self.max_sector_exposure = 0.40    # 40% max per sector
        self.max_daily_var = 0.05         # 5% daily VaR limit
        self.max_drawdown = 0.15          # 15% max drawdown
        
        # Live risk tracking
        self.portfolio_positions = {}      # {symbol: {size, value, timestamp}}
        self.price_history = {}           # {symbol: [price_data]}
        self.risk_alerts = []             # Active risk alerts
        self.portfolio_metrics = {}       # Computed risk metrics

    async def start_risk_monitoring(self):
        """Start continuous risk monitoring of live portfolio data."""
        
        # Enhanced fact handler for live portfolio tracking
        original_on_fact = self._on_fact
        
        async def enhanced_on_fact(message: Dict[str, Any]):
            # Call original handler
            await original_on_fact(message)
            
            # Process portfolio updates and price feeds
            await self._process_risk_relevant_fact(message)
        
        self._on_fact = enhanced_on_fact
        
        # Start risk calculation loop
        asyncio.create_task(self._continuous_risk_calculation())
        
        logger.info(f"{self.agent_id}: Started continuous risk monitoring")

    async def _process_risk_relevant_fact(self, message: Dict[str, Any]):
        """Process facts relevant to risk monitoring."""
        try:
            query = message.get("query", "")
            result = message.get("result", {})
            source_agent = message.get("agent_id", "")
            
            # Track portfolio updates from TradingAgent
            if "portfolio_status" in query and source_agent == "TradingAgent":
                await self._update_portfolio_positions(result)
            
            # Track price updates for VaR calculations
            elif "price_update" in query and isinstance(result, dict):
                await self._update_price_history(result)
            
            # Track trading activities
            elif "trade" in query and "signal" in result:
                await self._track_trade_execution(result)
                
        except Exception as e:
            logger.debug(f"Error processing risk fact: {e}")

    async def _update_portfolio_positions(self, portfolio_data: Dict[str, Any]):
        """Update portfolio positions from trading agent reports."""
        try:
            self.portfolio_positions["CASH"] = {
                "size": portfolio_data.get("cash_pct", 0),
                "value": portfolio_data.get("cash_pct", 0),
                "timestamp": time.time(),
                "type": "cash"
            }
            
            position_pct = portfolio_data.get("position_pct", 0)
            if position_pct > 0:
                # Assume position is distributed across active symbols
                active_symbols = portfolio_data.get("active_symbols", [])
                if active_symbols:
                    per_symbol = position_pct / len(active_symbols)
                    for symbol in active_symbols:
                        self.portfolio_positions[symbol] = {
                            "size": per_symbol,
                            "value": per_symbol,  # Approximate
                            "timestamp": time.time(),
                            "type": "equity"
                        }
                        
        except Exception as e:
            logger.error(f"Error updating portfolio positions: {e}")

    async def _update_price_history(self, price_data: Dict[str, Any]):
        """Update price history for VaR and correlation calculations."""
        try:
            symbol = price_data.get("symbol")
            price = price_data.get("price")
            
            if symbol and price:
                if symbol not in self.price_history:
                    self.price_history[symbol] = []
                
                self.price_history[symbol].append({
                    "price": float(price),
                    "timestamp": time.time()
                })
                
                # Keep only last 100 price points per symbol
                if len(self.price_history[symbol]) > 100:
                    self.price_history[symbol] = self.price_history[symbol][-100:]
                    
        except Exception as e:
            logger.debug(f"Error updating price history: {e}")

    async def _track_trade_execution(self, trade_data: Dict[str, Any]):
        """Track individual trade executions for risk assessment."""
        try:
            symbol = trade_data.get("symbol")
            signal = trade_data.get("signal")
            position_pct = trade_data.get("position_pct", 0)
            
            if symbol and signal and signal != "HOLD":
                # Log significant position changes
                if position_pct > self.max_position_exposure:
                    alert = {
                        "type": "PositionSizeAlert",
                        "symbol": symbol,
                        "current_exposure": position_pct,
                        "limit": self.max_position_exposure,
                        "severity": "HIGH",
                        "timestamp": time.time()
                    }
                    await self._add_risk_alert(alert)
                    
        except Exception as e:
            logger.debug(f"Error tracking trade execution: {e}")

    async def _continuous_risk_calculation(self):
        """Continuously calculate and monitor portfolio risk metrics."""
        while True:
            try:
                # Calculate portfolio risk metrics
                await self._calculate_portfolio_metrics()
                
                # Check risk limits and generate alerts
                await self._check_risk_limits()
                
                # Broadcast risk status if significant changes
                await self._broadcast_risk_status()
                
                # Risk calculations every 30 seconds
                await asyncio.sleep(30)
                
            except Exception as e:
                logger.error(f"Error in continuous risk calculation: {e}")
                await asyncio.sleep(60)

    async def _calculate_portfolio_metrics(self):
        """Calculate comprehensive portfolio risk metrics."""
        try:
            metrics = {
                "total_exposure": 0.0,
                "position_concentration": 0.0,
                "estimated_var": 0.0,
                "correlation_risk": 0.0,
                "liquidity_score": 1.0,
                "timestamp": time.time()
            }
            
            # Calculate total exposure
            total_equity_exposure = 0.0
            max_position = 0.0
            
            for symbol, position in self.portfolio_positions.items():
                if position["type"] == "equity":
                    exposure = position["size"]
                    total_equity_exposure += exposure
                    max_position = max(max_position, exposure)
            
            metrics["total_exposure"] = total_equity_exposure
            metrics["position_concentration"] = max_position
            
            # Estimate VaR based on price volatility
            if self.price_history:
                var_estimate = await self._calculate_var_estimate()
                metrics["estimated_var"] = var_estimate
            
            # Calculate correlation risk (simplified)
            metrics["correlation_risk"] = await self._estimate_correlation_risk()
            
            # Liquidity assessment
            metrics["liquidity_score"] = await self._assess_liquidity()
            
            self.portfolio_metrics = metrics
            
        except Exception as e:
            logger.error(f"Error calculating portfolio metrics: {e}")
            self.portfolio_metrics = {"error": str(e), "timestamp": time.time()}

    async def _calculate_var_estimate(self) -> float:
        """Estimate Value at Risk based on historical price movements."""
        try:
            total_var = 0.0
            
            for symbol, position in self.portfolio_positions.items():
                if position["type"] == "equity" and symbol in self.price_history:
                    prices = [p["price"] for p in self.price_history[symbol]]
                    
                    if len(prices) >= 10:
                        # Calculate returns
                        returns = []
                        for i in range(1, len(prices)):
                            ret = (prices[i] - prices[i-1]) / prices[i-1]
                            returns.append(ret)
                        
                        # Estimate volatility
                        import statistics
                        if returns:
                            volatility = statistics.stdev(returns)
                            position_var = position["size"] * volatility * 2.33  # 99% VaR
                            total_var += position_var ** 2  # Assume some correlation
            
            return (total_var ** 0.5) if total_var > 0 else 0.0
            
        except Exception as e:
            logger.debug(f"Error calculating VaR: {e}")
            return 0.0

    async def _estimate_correlation_risk(self) -> float:
        """Estimate portfolio correlation risk."""
        try:
            # Simplified correlation risk based on sector concentration
            equity_positions = {k: v for k, v in self.portfolio_positions.items() 
                              if v["type"] == "equity"}
            
            if len(equity_positions) <= 1:
                return 0.0  # No correlation risk with single position
            
            # Assume some correlation between positions
            total_exposure = sum(p["size"] for p in equity_positions.values())
            if total_exposure == 0:
                return 0.0
                
            # Higher correlation risk with higher concentration
            concentration_risk = max(p["size"] for p in equity_positions.values()) / total_exposure
            return min(1.0, concentration_risk * 1.5)
            
        except Exception as e:
            logger.debug(f"Error estimating correlation risk: {e}")
            return 0.0

    async def _assess_liquidity(self) -> float:
        """Assess portfolio liquidity score (1.0 = highly liquid)."""
        try:
            # Simplified liquidity assessment
            equity_exposure = sum(p["size"] for p in self.portfolio_positions.values() 
                                if p["type"] == "equity")
            
            # Lower liquidity score for higher equity exposure
            liquidity_score = max(0.1, 1.0 - (equity_exposure * 0.8))
            return round(liquidity_score, 3)
            
        except Exception as e:
            logger.debug(f"Error assessing liquidity: {e}")
            return 1.0

    async def _check_risk_limits(self):
        """Check portfolio against risk limits and generate alerts."""
        try:
            current_alerts = []
            
            # Check position concentration
            if self.portfolio_metrics.get("position_concentration", 0) > self.max_position_exposure:
                current_alerts.append({
                    "type": "PositionConcentration",
                    "description": f"Max position {self.portfolio_metrics['position_concentration']:.2%} > limit {self.max_position_exposure:.2%}",
                    "severity": "HIGH",
                    "metric": self.portfolio_metrics["position_concentration"],
                    "limit": self.max_position_exposure
                })
            
            # Check VaR limit
            estimated_var = self.portfolio_metrics.get("estimated_var", 0)
            if estimated_var > self.max_daily_var:
                current_alerts.append({
                    "type": "VaR_Breach",
                    "description": f"Estimated VaR {estimated_var:.2%} > limit {self.max_daily_var:.2%}",
                    "severity": "MEDIUM",
                    "metric": estimated_var,
                    "limit": self.max_daily_var
                })
            
            # Check correlation risk
            correlation_risk = self.portfolio_metrics.get("correlation_risk", 0)
            if correlation_risk > 0.7:
                current_alerts.append({
                    "type": "CorrelationRisk",
                    "description": f"High correlation risk {correlation_risk:.2f}",
                    "severity": "MEDIUM",
                    "metric": correlation_risk,
                    "limit": 0.7
                })
            
            # Update alerts list
            self.risk_alerts = current_alerts
            
        except Exception as e:
            logger.error(f"Error checking risk limits: {e}")

    async def _add_risk_alert(self, alert: Dict[str, Any]):
        """Add a new risk alert."""
        alert["id"] = f"alert_{int(time.time() * 1000)}"
        self.risk_alerts.append(alert)
        
        # Keep only recent alerts (last 50)
        if len(self.risk_alerts) > 50:
            self.risk_alerts = self.risk_alerts[-50:]
        
        # Immediately broadcast high-severity alerts
        if alert.get("severity") == "HIGH":
            await self._broadcast_immediate_alert(alert)

    async def _broadcast_immediate_alert(self, alert: Dict[str, Any]):
        """Broadcast immediate high-severity risk alert."""
        fact = {
            "type": "fact",
            "agent_id": self.agent_id,
            "query": "immediate_risk_alert",
            "result": alert,
            "timestamp": time.time()
        }
        
        await self.p2p.broadcast(fact)
        await self.gossip.receive_gossip(fact)
        
        logger.warning(f"{self.agent_id}: IMMEDIATE RISK ALERT - {alert['description']}")

    async def _broadcast_risk_status(self):
        """Broadcast current risk status to the mesh."""
        try:
            status = {
                "portfolio_metrics": self.portfolio_metrics,
                "active_alerts": len(self.risk_alerts),
                "high_severity_alerts": len([a for a in self.risk_alerts if a.get("severity") == "HIGH"]),
                "positions_tracked": len(self.portfolio_positions),
                "symbols_monitored": len(self.price_history),
                "timestamp": time.time()
            }
            
            fact = {
                "type": "fact",
                "agent_id": self.agent_id,
                "query": "risk_status_update",
                "result": status,
                "timestamp": time.time()
            }
            
            await self.p2p.broadcast(fact)
            await self.gossip.receive_gossip(fact)
            
        except Exception as e:
            logger.error(f"Error broadcasting risk status: {e}")

    async def process_query(self, query: str) -> Dict[str, Any]:
        """Process risk assessment queries with live portfolio data."""
        start = time.time()
        
        try:
            # Refresh risk calculations
            await self._calculate_portfolio_metrics()
            await self._check_risk_limits()
            
            # Prepare comprehensive risk report
            result = {
                "portfolio_metrics": self.portfolio_metrics,
                "risk_alerts": self.risk_alerts,
                "position_summary": {
                    "total_positions": len(self.portfolio_positions),
                    "equity_exposure": sum(p["size"] for p in self.portfolio_positions.values() 
                                         if p["type"] == "equity"),
                    "cash_position": self.portfolio_positions.get("CASH", {}).get("size", 0)
                },
                "risk_limits": {
                    "max_position_exposure": self.max_position_exposure,
                    "max_daily_var": self.max_daily_var,
                    "max_drawdown": self.max_drawdown
                },
                "monitoring_status": {
                    "symbols_tracked": len(self.price_history),
                    "data_freshness": "real_time"
                }
            }
            
            result["latency"] = time.time() - start
            
            # Log risk summary
            alert_count = len(self.risk_alerts)
            high_severity = len([a for a in self.risk_alerts if a.get("severity") == "HIGH"])
            
            if high_severity > 0:
                logger.warning(f"{self.agent_id}: {high_severity} HIGH severity alerts in {result['latency']:.3f}s")
            elif alert_count > 0:
                logger.info(f"{self.agent_id}: {alert_count} risk alerts in {result['latency']:.3f}s") 
            else:
                logger.info(f"{self.agent_id}: No risk alerts in {result['latency']:.3f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing risk query: {e}")
            return {
                "error": str(e),
                "latency": time.time() - start,
                "timestamp": time.time()
            }

    async def start(self):
        """Start the risk agent with live monitoring."""
        await super().start()
        
        # Start continuous risk monitoring
        await self.start_risk_monitoring()
        
        logger.info(f"{self.agent_id}: Risk monitoring active with limits - Position: {self.max_position_exposure:.1%}, VaR: {self.max_daily_var:.1%}")

# Import statistics for calculations
import statistics