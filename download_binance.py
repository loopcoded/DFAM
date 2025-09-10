import os
import requests
import zipfile
from io import BytesIO
from pathlib import Path

# Config
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
INTERVALS = ["1m", "1d"]   # can add "5m" later if needed
YEARS = [2023, 2024]       # choose the years you want
MONTHS = [f"{m:02d}" for m in range(1, 13)]  # Jan–Dec

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"


def download_and_extract(symbol, interval, year, month, out_dir="data"):
    filename = f"{symbol}-{interval}-{year}-{month}.zip"
    url = f"{BASE_URL}/{symbol}/{interval}/{filename}"

    # Create directories
    save_path = Path(out_dir) / symbol / interval
    save_path.mkdir(parents=True, exist_ok=True)

    local_zip = save_path / filename

    if local_zip.exists():
        print(f"✅ Already downloaded: {local_zip}")
        return

    print(f"⬇️ Downloading {url}")
    resp = requests.get(url, stream=True)
    if resp.status_code != 200:
        print(f"❌ Not found: {url}")
        return

    # Save + unzip
    with open(local_zip, "wb") as f:
        f.write(resp.content)

    with zipfile.ZipFile(local_zip, "r") as z:
        z.extractall(save_path)

    print(f"📂 Extracted to {save_path}")


if __name__ == "__main__":
    for sym in SYMBOLS:
        for interval in INTERVALS:
            for year in YEARS:
                # Binance only gives monthly files for intraday (1m, 5m)
                # For 1d data, it’s still monthly zipped but each file is daily candles
                for month in MONTHS:
                    download_and_extract(sym, interval, year, month)
