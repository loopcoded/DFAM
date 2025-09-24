# # examples/run_live_demo.py 
import glob
import gym
import os, glob, time, asyncio
from agents.market_data_agent import MarketDataAgent
from agents.trading_agent import TradingAgent
from agents.risk_agent import RiskAgent
from agents.sentiment_agent import SentimentAgent
from loguru import logger

# Logger configuration
logger.remove()
logger.add("dfam.log", rotation="10 MB", retention="7 days", level="DEBUG", encoding="utf-8")
logger.add(lambda msg: print(msg, end=""), level="INFO", format="{message}")

# Dataset sources (flat CSVs inside "data/")
dataset_sources = {
    "crypto": "data/AggregatedMarketCapTop25_Sample.csv",
    "sentiment": "data/synthetic_sentiment_dataset_875.csv",
}

async def wait_for_agents_ready(agents, timeout=60):
    """Wait for all agents to complete initialization with timeout."""
    logger.info("⏳ Waiting for agents to complete data loading...")

    start_time = time.time()
    while time.time() - start_time < timeout:
        ready_count = 0
        status_msgs = []

        for agent_name, agent in agents.items():
            if hasattr(agent, "is_ready") and agent.is_ready():
                ready_count += 1
                if hasattr(agent, "total_files_processed"):
                    status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_files_processed} files)")
                elif hasattr(agent, "total_sentiment_records"):
                    status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_sentiment_records} records)")
                else:
                    status_msgs.append(f"{agent_name}: ✅ Ready")
            else:
                if hasattr(agent, "is_loading_complete") and agent.is_loading_complete:
                    status_msgs.append(f"{agent_name}: ⚠️ Complete but not ready")
                else:
                    status_msgs.append(f"{agent_name}: 🔄 Loading...")

        logger.info(f"Agent readiness check ({ready_count}/{len(agents)} ready):")
        for msg in status_msgs:
            logger.info(f"   {msg}")

        if ready_count == len(agents):
            logger.info(f"🎉 All {len(agents)} agents ready after {time.time() - start_time:.1f} seconds!")
            return True

        await asyncio.sleep(2)

    logger.warning(f"⚠️ Timeout waiting for agents after {timeout}s")
    return False


async def start_live_agents():
    """Start all agents with flat-CSV dataset sources."""

    # Validate dataset files
    logger.info("🔍 Validating dataset files...")
    for name, path in dataset_sources.items():
        if os.path.exists(path):
            logger.info(f"   ✅ {name}: {path} ({os.path.getsize(path)/1024:.1f} KB)")
        else:
            logger.error(f"   ❌ {name} missing: {path}")

    # Instantiate agents (no WebSocket peer URLs, just local refs)
    logger.info("\n🤖 Instantiating agents...")
    market_agent = MarketDataAgent("MarketDataAgent", 8001, [], dataset_sources={"local": dataset_sources["crypto"]})
    trading_agent = TradingAgent("TradingAgent", 8002, [])
    risk_agent = RiskAgent("RiskAgent", 8003, [])
    sentiment_agent = SentimentAgent("SentimentAgent", 8004, [], dataset_sources={"local": "data"})

    agents = {
        "MarketDataAgent": market_agent,
        "TradingAgent": trading_agent,
        "RiskAgent": risk_agent,
        "SentimentAgent": sentiment_agent,
    }

    logger.info("🚀 Starting DFAM with Live Data Integration...")

    # Start all agents concurrently
    await asyncio.gather(
        market_agent.start(),
        trading_agent.start(),
        risk_agent.start(),
        sentiment_agent.start(),
    )

    await wait_for_agents_ready(agents, timeout=90)

    # Kick off demo phases
    await demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent)


async def demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent):
    logger.info("\n🔥 === LIVE DFAM DEMONSTRATION ===\n")

    # Phase 1: Market Data Verification
    logger.info("📊 Phase 1: Market Data Verification")
    for symbol in ["BTCUSDT", "ETHUSDT", "ADAUSDT"]:
        try:
            result = await market_agent.process_query(f"price_query {symbol}")
            logger.info(f"   🔍 {symbol} -> {result}")
        except Exception as e:
            logger.error(f"   ❌ {symbol} query failed: {e}")
        await asyncio.sleep(1)

    # Phase 2: Sentiment Analysis
    logger.info("\n💭 Phase 2: Sentiment Analysis")
    for query in ["sentiment BTCUSDT", "sentiment MARKET"]:
        try:
            result = await sentiment_agent.process_query(query)
            logger.info(f"   🔍 {query} -> {result}")
        except Exception as e:
            logger.error(f"   ❌ {query} failed: {e}")
        await asyncio.sleep(1)

    # Phase 3: Trading
    logger.info("\n💰 Phase 3: Trading Simulation")
    for query in ["trade BTCUSDT", "trade ETHUSDT"]:
        try:
            result = await trading_agent.process_query(query)
            logger.info(f"   🔍 {query} -> {result}")
        except Exception as e:
            logger.error(f"   ❌ {query} failed: {e}")
        await asyncio.sleep(1)

    # Phase 4: Risk
    logger.info("\n⚠️ Phase 4: Risk Assessment")
    try:
        result = await risk_agent.process_query("risk_query")
        logger.info(f"   🔍 Risk -> {result}")
    except Exception as e:
        logger.error(f"   ❌ Risk query failed: {e}")


if __name__ == "__main__":
    logger.info("🌟 DFAM - Decentralized Financial Agent Mesh")
    logger.info("=" * 50)
    try:
        asyncio.run(start_live_agents())
    except KeyboardInterrupt:
        logger.info("🛑 Shutdown by user")
    except Exception as e:
        import traceback
        logger.error(f"💥 Fatal system error: {e}")
        logger.error(traceback.format_exc())

# import os,glob
# import time
# import asyncio
# from agents.market_data_agent import MarketDataAgent
# from agents.trading_agent import TradingAgent
# from agents.risk_agent import RiskAgent
# from agents.sentiment_agent import SentimentAgent
# from loguru import logger

# # Logger configuration
# logger.remove()
# logger.add("dfam.log", rotation="10 MB", retention="7 days", level="DEBUG", encoding="utf-8")
# logger.add(lambda msg: print(msg, end=''), level="INFO", format="{message}")

# # Agent configuration: ports
# AGENT_CONFIG = {
#     "MarketDataAgent": 8001,
#     "TradingAgent": 8002,
#     "RiskAgent": 8003,
#     "SentimentAgent": 8004,
# }

# # Build peer URLs
# peer_urls = [f"ws://localhost:{port}" for port in AGENT_CONFIG.values()]

# # Dataset sources
# dataset_sources = {
#     "crypto": "data",  # BTCUSDT, ETHUSDT, BNBUSDT
#     # "stocks": "data/qlib_us",  # calendars/, instruments/, features/
#     # "sentiment": "data/sentiments/unified"
#     "sentiment": "data"
# }

# async def wait_for_agents_ready(agents, timeout=60):
#     """Wait for all agents to complete initialization with timeout."""
#     logger.info("⏳ Waiting for agents to complete data loading...")
    
#     start_time = time.time()
#     check_interval = 2
    
#     while time.time() - start_time < timeout:
#         ready_count = 0
#         status_msgs = []
        
#         for agent_name, agent in agents.items():
#             if hasattr(agent, 'is_ready') and agent.is_ready():
#                 ready_count += 1
#                 if hasattr(agent, 'total_files_processed'):
#                     status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_files_processed} files)")
#                 elif hasattr(agent, 'total_sentiment_records'):
#                     status_msgs.append(f"{agent_name}: ✅ Ready ({agent.total_sentiment_records} records)")
#                 else:
#                     status_msgs.append(f"{agent_name}: ✅ Ready")
#             else:
#                 if hasattr(agent, 'is_loading_complete'):
#                     if agent.is_loading_complete:
#                         status_msgs.append(f"{agent_name}: ⚠️ Complete but not ready")
#                     else:
#                         if hasattr(agent, 'total_files_processed'):
#                             status_msgs.append(f"{agent_name}: 🔄 Loading... ({agent.total_files_processed} files)")
#                         else:
#                             status_msgs.append(f"{agent_name}: 🔄 Loading...")
#                 else:
#                     status_msgs.append(f"{agent_name}: ❓ Unknown status")
        
#         # Log status every few checks
#         if int(time.time() - start_time) % (check_interval * 2) == 0:
#             logger.info(f"Agent readiness check ({ready_count}/{len(agents)} ready):")
#             for msg in status_msgs:
#                 logger.info(f"   {msg}")
        
#         if ready_count == len(agents):
#             logger.info(f"🎉 All {len(agents)} agents ready after {time.time() - start_time:.1f} seconds!")
#             return True
            
#         await asyncio.sleep(check_interval)
    
#     logger.warning(f"⚠️ Timeout waiting for agents ({ready_count}/{len(agents)} ready after {timeout}s)")
#     for msg in status_msgs:
#         logger.info(f"   Final status: {msg}")
    
#     return False

# async def start_live_agents():
#     """Start all agents with live data capabilities."""
    
#     # Validate dataset directories first
#     logger.info("🔍 Validating dataset directories...")
    
#     validation_results = {}
#     for ds_name, ds_path in dataset_sources.items():
#         exists = os.path.exists(ds_path)
#         validation_results[ds_name] = exists
#         status = "✅" if exists else "❌"
#         logger.info(f"   {status} {ds_name}: {ds_path}")
        
#         if exists and ds_name == "crypto":
#             # Check for symbol directories
#             symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
#             for sym in symbols:
#                 sym_path = os.path.join(ds_path, sym)
#                 sym_exists = os.path.exists(sym_path)
#                 status = "✅" if sym_exists else "❌"
#                 logger.info(f"     {status} {sym}: {sym_path}")
        
#         elif exists and ds_name == "stocks":
#             # Check for features directory
#             features_path = os.path.join(ds_path, "features")
#             feat_exists = os.path.exists(features_path)
#             status = "✅" if feat_exists else "❌"
#             logger.info(f"     {status} features: {features_path}")
        
#         elif exists and ds_name == "sentiment":
#             # Check for CSV files
#             csv_files = glob.glob(os.path.join(ds_path, "*.csv"))
#             logger.info(f"     📊 Found {len(csv_files)} CSV files")

#     # Instantiate agents
#     logger.info("\n🤖 Instantiating agents...")
    
#     market_agent = MarketDataAgent(
#         "MarketDataAgent", AGENT_CONFIG["MarketDataAgent"],
#         [u for u in peer_urls if "8001" not in u],
#         dataset_sources=dataset_sources
#     )

#     trading_agent = TradingAgent(
#         "TradingAgent", AGENT_CONFIG["TradingAgent"],
#         [u for u in peer_urls if "8002" not in u]
#     )

#     risk_agent = RiskAgent(
#         "RiskAgent", AGENT_CONFIG["RiskAgent"],
#         [u for u in peer_urls if "8003" not in u]
#     )

#     sentiment_agent = SentimentAgent(
#         "SentimentAgent", AGENT_CONFIG["SentimentAgent"],
#         [u for u in peer_urls if "8004" not in u],
#         dataset_sources={"local": dataset_sources["sentiment"]}
#     )

#     agents = {
#         "MarketDataAgent": market_agent,
#         "TradingAgent": trading_agent,
#         "RiskAgent": risk_agent,
#         "SentimentAgent": sentiment_agent
#     }

#     logger.info("🚀 Starting DFAM with Live Data Integration...")

#     # Start all agents concurrently
#     await asyncio.gather(
#         market_agent.start(),
#         trading_agent.start(),
#         risk_agent.start(),
#         sentiment_agent.start()
#     )

#     # Wait for agents to complete initialization
#     agents_ready = await wait_for_agents_ready(agents, timeout=120)  # Increased timeout
    
#     if not agents_ready:
#         logger.warning("⚠️ Proceeding with demo despite some agents not being fully ready...")

#     # Start periodic tasks
#     logger.info("📡 Starting periodic query tasks...")
    
#     asyncio.create_task(periodic_query_broadcast(
#         market_agent,
#         ["price_query BTCUSDT", "trade BTCUSDT", "risk_query"],
#         interval_s=20
#     ))

#     asyncio.create_task(periodic_query_broadcast(
#         sentiment_agent,
#         ["sentiment BTCUSDT", "sentiment MARKET", "sentiment AAPL"],
#         interval_s=25
#     ))

#     # Demonstration
#     await demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent)

# async def demonstrate_live_system(market_agent, trading_agent, risk_agent, sentiment_agent):
#     logger.info("\n🔥 === LIVE DFAM DEMONSTRATION ===\n")

#     # Phase 1: Market Data Verification
#     logger.info("📊 Phase 1: Market Data Verification")
#     symbols_to_test = ["BTCUSDT", "ETHUSDT", "AAPL", "TSLA"]
#     for symbol in symbols_to_test:
#         try:
#             result = await market_agent.process_query(f"price_query {symbol}")
#             logger.info(f"🔍 Price query result for {symbol}: {result}")
#         except Exception as e:
#             logger.error(f"❌ Price query failed for {symbol}: {e}")
#         await asyncio.sleep(1)

#     await asyncio.sleep(3)

#     # Phase 2: Sentiment Analysis  
#     logger.info("💭 Phase 2: Sentiment Analysis")
#     sentiment_queries = ["sentiment BTCUSDT", "sentiment MARKET", "sentiment AAPL"]
#     for query in sentiment_queries:
#         try:
#             result = await sentiment_agent.process_query(query)
#             logger.info(f"🔍 Sentiment result: {query} -> {result}")
#         except Exception as e:
#             logger.error(f"❌ Sentiment query failed for {query}: {e}")
#         await asyncio.sleep(2)

#     await asyncio.sleep(3)

#     # Phase 3: Live Trading
#     logger.info("💰 Phase 3: Trading Simulation")
#     trading_queries = ["trade BTCUSDT", "trade AAPL", "trade ETHUSDT"]
#     for query in trading_queries:
#         try:
#             result = await trading_agent.process_query(query)
#             logger.info(f"🔍 Trading result: {query} -> {result}")
#         except Exception as e:
#             logger.error(f"❌ Trading query failed for {query}: {e}")
#         await asyncio.sleep(10)

#     # Phase 4: Risk Assessment
#     logger.info("⚠️ Phase 4: Risk Assessment")
#     try:
#         result = await risk_agent.process_query("risk_query")
#         logger.info(f"🔍 Risk assessment result: {result}")
#     except Exception as e:
#         logger.error(f"❌ Risk query failed: {e}")
#     await asyncio.sleep(3)

#     # Continuous operation
#     logger.info("\n🔄 Continuous operation demonstration for 30 seconds...")
#     for i in range(6):  # Reduced from 12 to 6 for faster demo
#         await asyncio.sleep(5)
#         if i % 2 == 0:
#             symbol = ["BTCUSDT", "AAPL", "ETHUSDT"][i % 3]
#             try:
#                 result = await trading_agent.process_query(f"trade {symbol}")
#                 logger.info(f"⚡ Auto-trade result for {symbol}: {result.get('signal', 'UNKNOWN')}")
#             except Exception as e:
#                 logger.error(f"❌ Auto-trade failed for {symbol}: {e}")

#     logger.info("\n✅ LIVE DFAM DEMONSTRATION COMPLETE\nSystem continues running...")

# async def periodic_query_broadcast(agent, queries, interval_s=30):
#     """Broadcast queries periodically with error handling."""
#     while True:
#         try:
#             for query in queries:
#                 await agent.broadcast_query(query)
#                 logger.info(f"📡 Periodic query: {query}")
#                 await asyncio.sleep(2)  # Small delay between queries
#             await asyncio.sleep(interval_s)
#         except Exception as e:
#             logger.error(f"❌ Periodic query broadcast error: {e}")
#             await asyncio.sleep(interval_s)

# if __name__ == "__main__":
#     import sys
    
#     logger.info("🌟 DFAM - Decentralized Financial Agent Mesh")
#     logger.info("=" * 50)
    
#     try:
#         asyncio.run(start_live_agents())
#     except KeyboardInterrupt:
#         logger.info("🛑 DFAM Live System shutdown by user")
#     except Exception as e:
#         logger.error(f"💥 System error: {e}")
#         import traceback
#         logger.error(traceback.format_exc())