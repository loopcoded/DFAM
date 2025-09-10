# Quick Test Script to Validate Your Setup

import os
import glob
import pandas as pd
from pathlib import Path

def validate_datasets():
    """Quick validation script to check your dataset structure."""
    
    print("🔍 DATASET VALIDATION REPORT")
    print("=" * 50)
    
    # Check crypto data
    crypto_path = "data"
    print(f"\n📈 CRYPTO DATA ({crypto_path}):")
    
    if not os.path.exists(crypto_path):
        print(f"   ❌ Directory not found: {crypto_path}")
    else:
        symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
        for symbol in symbols:
            symbol_path = os.path.join(crypto_path, symbol)
            if os.path.exists(symbol_path):
                intervals = [d for d in os.listdir(symbol_path) if os.path.isdir(os.path.join(symbol_path, d))]
                print(f"   ✅ {symbol}: {len(intervals)} intervals {intervals}")
                
                for interval in intervals:
                    csv_files = glob.glob(os.path.join(symbol_path, interval, "*.csv"))
                    if csv_files:
                        # Check first file structure
                        try:
                            with open(csv_files[0]) as f:
                                first_line = f.readline().strip()
                                print(f"     📊 {interval}: {len(csv_files)} files, sample: {first_line[:100]}...")
                        except Exception as e:
                            print(f"     ❌ Error reading {csv_files[0]}: {e}")
            else:
                print(f"   ❌ {symbol}: Directory not found")

    # Check stock data
    stock_path = "data/qlib_us/features"
    print(f"\n📊 STOCK DATA ({stock_path}):")
    
    if not os.path.exists(stock_path):
        print(f"   ❌ Directory not found: {stock_path}")
    else:
        stock_symbols = [d for d in os.listdir(stock_path) if os.path.isdir(os.path.join(stock_path, d))][:5]  # First 5 symbols
        print(f"   ✅ Found {len(os.listdir(stock_path))} stock symbols (showing first 5)")
        
        for symbol in stock_symbols:
            symbol_path = os.path.join(stock_path, symbol)
            csv_files = glob.glob(os.path.join(symbol_path, "*.csv"))
            if csv_files:
                print(f"   📈 {symbol}: {len(csv_files)} CSV files")
                # Check first file structure
                try:
                    df_sample = pd.read_csv(csv_files[0], nrows=3)
                    print(f"     📋 Columns: {df_sample.columns.tolist()}")
                except Exception as e:
                    print(f"     ❌ Error reading {csv_files[0]}: {e}")

    # Check sentiment data
    sentiment_path = "data/sentiments/unified"
    print(f"\n💭 SENTIMENT DATA ({sentiment_path}):")
    
    if not os.path.exists(sentiment_path):
        print(f"   ❌ Directory not found: {sentiment_path}")
    else:
        csv_files = glob.glob(os.path.join(sentiment_path, "*.csv"))
        print(f"   ✅ Found {len(csv_files)} sentiment CSV files")
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path, nrows=3)
                print(f"   📊 {Path(file_path).name}: {len(df)} sample rows")
                print(f"     📋 Columns: {df.columns.tolist()}")
                
                # Check required columns
                required = ["text", "sentiment_score"]
                has_required = all(col in df.columns for col in required)
                status = "✅" if has_required else "❌"
                print(f"     {status} Required columns check: {required}")
                
            except Exception as e:
                print(f"   ❌ Error reading {Path(file_path).name}: {e}")

    print(f"\n🎯 RECOMMENDATIONS:")
    recommendations = [
        "1. Run this validation first to ensure data structure is correct",
        "2. If datasets are large, start with smaller subset for testing",
        "3. Use the fixed versions of the agent files provided above", 
        "4. Monitor the detailed logs to see actual progress",
        "5. Consider adding CTRL+C handling to gracefully stop long operations"
    ]
    
    for rec in recommendations:
        print(f"   {rec}")

if __name__ == "__main__":
    validate_datasets()