# examples/run_live_demo.py
import time
import asyncio
from agents.market_data_agent import MarketDataAgent
from agents.trading_agent import TradingAgent
from agents.risk_agent import RiskAgent
from agents.sentiment_agent import SentimentAgent
from loguru import logger
# Remove default logger config
logger.remove()
# Add file logger with detailed debug level
logger.add("dfam.log", rotation="10 MB", retention="7 days", level="DEBUG", encoding="utf-8")
# Add simple console logger at INFO level with only essential info
logger.add(lambda msg: print(msg, end=''), level="INFO", format="{message}")

# Configuration: ports and peer URLs for each agent node
AGENT_CONFIG = {
    "MarketDataAgent": {"port": 8001},
    "TradingAgent": {"port": 8002}, 
    "RiskAgent": {"port": 8003},
    "SentimentAgent": {"port": 8004},
}

# Build peer URLs list
peer_urls = [f"ws://localhost:{cfg['port']}" for cfg in AGENT_CONFIG.values()]

async def start_live_agents():
    """Start all agents with enhanced live data capabilities."""
    
    # Instantiate agents with live data capabilities
    market_agent = MarketDataAgent("MarketDataAgent", 8001, [u for u in peer_urls if "8001" not in u])
    trading_agent = TradingAgent("TradingAgent", 8002, [u for u in peer_urls if "8002" not in u])
    risk_agent = RiskAgent("RiskAgent", 8003, [u for u in peer_urls if "8003" not in u])
    sentiment_agent = SentimentAgent("SentimentAgent", 8004, [u for u in peer_urls if "8004" not in u])

    logger.info("🚀 Starting DFAM with Live Data Integration...")
    
    # Start all P2P servers and live data feeds concurrently
    await asyncio.gather(
        market_agent.start(),
        trading_agent.start(),
        risk_agent.start(),
        sentiment_agent.start()
    )

    # Schedule periodic queries to avoid idle downtime
    asyncio.create_task(periodic_query_broadcast(
        market_agent,
        ["price_query BTCUSDT", "trade BTCUSDT", "sentiment BTCUSDT", "risk_query"],
        interval_s=20
    ))

    # Wait for agents to initialize and start data feeds
    logger.info("⏳ Allowing agents to initialize live feeds...")
    await asyncio.sleep(10)
    
    # Demonstrate live system with real queries
    await demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent)

async def demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent):
    """Demonstrate the live DFAM system with real-time data flows."""
    
    logger.info("\n🔥 === LIVE DFAM DEMONSTRATION ===\n")
    
    # Phase 1: Market Data Verification
    logger.info("📈 Phase 1: Verifying Live Market Data Feeds")
    await asyncio.sleep(2)
    
    symbols_to_test = ["BTCUSDT", "ETHUSDT", "AAPL", "TSLA"]
    for symbol in symbols_to_test:
        query = f"price_query {symbol}"
        logger.info(f"🔍 Querying live price for {symbol}")
        await market_agent.broadcast_query(query)
        await asyncio.sleep(1)
    
    await asyncio.sleep(5)
    
    # Phase 2: Sentiment Analysis
    logger.info("\n💭 Phase 2: Live Sentiment Analysis")
    sentiment_queries = ["sentiment BTCUSDT", "sentiment MARKET", "sentiment AAPL"]
    
    for query in sentiment_queries:
        logger.info(f"🔍 Broadcasting: '{query}'")
        await market_agent.broadcast_query(query)
        await asyncio.sleep(2)
    
    await asyncio.sleep(5)
    
    # Phase 3: Live Trading Decisions
    logger.info("\n💰 Phase 3: Live Trading with MARL Integration")
    trading_queries = ["trade BTCUSDT", "trade AAPL", "trade ETHUSDT"]
    
    for query in trading_queries:
        logger.info(f"🔍 Broadcasting: '{query}'")
        await market_agent.broadcast_query(query)
        await asyncio.sleep(8)  # Allow time for MARL processing
    
    await asyncio.sleep(5)
    
    # Phase 4: Risk Assessment
    logger.info("\n⚠️ Phase 4: Live Risk Monitoring")
    await market_agent.broadcast_query("risk_query")
    await asyncio.sleep(3)
    
    # Phase 5: System Status Check
    logger.info("\n📊 Phase 5: System Status and Health Check")
    await market_agent.broadcast_query("status_check")
    await asyncio.sleep(3)
    
    # Phase 6: Continuous Operation Demonstration
    logger.info("\n🔄 Phase 6: Continuous Live Operation (60 seconds)")
    logger.info("📝 Watch real-time data flow and agent interactions...")
    
    # Let the system run for 1 minute to show continuous operation
    for i in range(12):  # 12 * 5 seconds = 60 seconds
        await asyncio.sleep(5)
        if i % 4 == 0:  # Every 20 seconds, trigger a trading query
            symbol = ["BTCUSDT", "AAPL", "ETHUSDT"][i % 3]
            await market_agent.broadcast_query(f"trade {symbol}")
            logger.info(f"⚡ Auto-triggered trade query for {symbol}")
    
    logger.info("\n✅ === LIVE DFAM DEMONSTRATION COMPLETE ===")
    logger.info("🔥 System continues running with live data feeds...")
    logger.info("📈 Market data: Real-time WebSocket + simulated feeds")
    logger.info("🤖 Trading: MARL-based decisions with live price feeds")  
    logger.info("⚠️ Risk: Continuous portfolio monitoring")
    logger.info("💭 Sentiment: Live news analysis and scoring")
    logger.info("\n🚀 Press Ctrl+C to stop the system")
    
    # Keep the system running indefinitely
    try:
        while True:
            await asyncio.sleep(30)
            # Periodic system health check
            current_time = time.strftime("%H:%M:%S")
            logger.info(f"🔄 {current_time} - DFAM Live System Operational")
    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down DFAM Live System...")
        return

async def quick_demo():
    """Quick 2-minute demo of core functionality."""
    
    logger.info("⚡ Starting DFAM Quick Demo (2 minutes)...")
    
    # Use simpler configuration for quick demo
    market_agent = MarketDataAgent("MarketDataAgent", 8001, ["ws://localhost:8002"])
    trading_agent = TradingAgent("TradingAgent", 8002, ["ws://localhost:8001"])
    
    await asyncio.gather(
        market_agent.start(),
        trading_agent.start()
    )
    
    await asyncio.sleep(5)
    
    # Quick test sequence
    test_queries = [
        "price_query BTCUSDT",
        "trade BTCUSDT", 
        "sentiment BTCUSDT"
    ]
    
    for query in test_queries:
        logger.info(f"🔍 Testing: {query}")
        await market_agent.broadcast_query(query)
        await asyncio.sleep(10)
    
    logger.info("✅ Quick demo complete!")

async def periodic_query_broadcast(agent, queries, interval_s=30):
    """
    Periodically broadcast queries from the given list to the agent every interval_s seconds.
    Cycles over queries indefinitely.
    """
    while True:
        for query in queries:
            logger.info(f"Broadcasting periodic query: {query}")
            await agent.broadcast_query(query)
            await asyncio.sleep(interval_s)


if __name__ == "__main__":
    import sys
    import time
    
    logger.info("🌟 DFAM - Decentralized Financial Agent Mesh")
    logger.info("🔥 Live Data Integration Demo")
    logger.info("=" * 50)
    
    # Check for quick demo flag
    if "--quick" in sys.argv:
        try:
            asyncio.run(quick_demo())
        except KeyboardInterrupt:
            logger.info("Demo interrupted by user")
    else:
        try:
            asyncio.run(start_live_agents())
        except KeyboardInterrupt:
            logger.info("System shutdown by user")
        except Exception as e:
            logger.error(f"System error: {e}")
            
    logger.info("🔚 DFAM Live Demo Ended")