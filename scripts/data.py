import pandas as pd

# Load the news dataset
df = pd.read_csv("data/cryptonews.csv")  # change filename as needed

# Crypto symbol to keyword mapping
symbol_keywords = {
    "BTCUSDT": ["BTC", "Bitcoin"],
    "ETHUSDT": ["ETH", "Ethereum"],
    "BNBUSDT": ["BNB"],
    "XRPUSDT": ["XRP", "Ripple"],
    "DOGEUSDT": ["DOGE", "Dogecoin"],
    "ADAUSDT": ["ADA"],
    "MATICUSDT": ["MATIC"],
    "LTCUSDT": ["LTC", "Litecoin"],
    "TRXUSDT": ["TRX", "Tron"],
    "DOTUSDT": ["DOT", "Polkadot"],
    "SOLUSDT": ["SOL", "Solana"],
    "AVAXUSDT": ["AVAX"],
    "XMRUSDT": ["XMR", "Monero"],
    "ATOMUSDT": ["ATOM", "Cosmos"],
    "ETCUSDT": ["ETC", "Ethereum Classic"],
    "BCHUSDT": ["BCH", "Bitcoin Cash"],
    "XLMUSDT": ["XLM", "Stellar"],
    "ALGOUSDT": ["ALGO", "Algorand"],
    "VETUSDT": ["VET", "VeChain"],
    "FILUSDT": ["FIL", "Filecoin"],
    "NEARUSDT": ["NEAR"],
    "EOSUSDT": ["EOS"],
    "HBARUSDT": ["HBAR", "Hedera"],
    "THETAUSDT": ["THETA"]
}

# Columns to search: adjust as needed
search_cols = ["title", "text"]

# Build filters and combined result
filtered_df = pd.DataFrame()
for symbol, keywords in symbol_keywords.items():
    pattern = '|'.join([fr'\b{k}\b' for k in keywords])
    mask = df[search_cols].apply(lambda row: row.str.contains(pattern, case=False, na=False)).any(axis=1)
    temp = df[mask].copy()
    temp["matched_symbol"] = symbol
    filtered_df = pd.concat([filtered_df, temp])

# Export for your SentimentAgent training
filtered_df.to_csv("crypto_news_filtered.csv", index=False)
