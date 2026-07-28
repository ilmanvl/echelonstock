import yfinance as yf
import pandas as pd
import os
from tensorflow.keras.models import load_model
import feedparser
from urllib.parse import quote_plus
from datetime import datetime
import time

def load_price(ticker, period="6mo", interval="1d"):
    """
    Download data harga saham.
    """
    try:
        # Download data
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        if 'Close' in df.columns:
            df = df[['Close']].dropna()
        else:
            return pd.DataFrame()
            
        return df
    except Exception as e:
        print(f"Error download data {ticker}: {e}")
        return pd.DataFrame()

def load_lstm_model(stock_code, mode='daily'):
    suffix = "_jam" if mode == 'hourly' else ""
    filename = f"model_lstm_{stock_code.lower()}{suffix}.keras"
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', filename)
    
    if not os.path.exists(model_path):
        print(f"CRITICAL: Model {filename} tidak ditemukan di {model_path}")
        raise FileNotFoundError(f"Model {filename} missing!")
        
    return load_model(model_path)

def get_news(search_term):
    """
    Mengambil berita terbaru (7 hari terakhir) dari Google News RSS.
    """
    if "JKSE" in search_term or "IHSG" in search_term:
        # Jika request IHSG, cari berita pasar umum
        clean_query = "IHSG Indeks Saham Gabungan"
    else:
        # Jika saham spesifik (misal BBCA.JK -> Saham BBCA)
        clean_ticker = search_term.replace(".JK", "").replace("^", "")
        clean_query = f"Saham {clean_ticker} Indonesia"

    # FILTER WAKTU (when:7d)
    final_query = f"{clean_query} when:7d"
    
    print(f"Mengambil berita RSS untuk: {final_query}...")
    
    query_encoded = quote_plus(final_query)
    # URL RSS Google News untuk Indonesia (id-ID)
    RSS_URL = f"https://news.google.com/rss/search?q={query_encoded}&hl=id&gl=ID&ceid=ID:id"
    
    all_news = []
    
    try:
        feed = feedparser.parse(RSS_URL, agent='Mozilla/5.0')
        
        if not feed.entries:
            print("-> Tidak ada berita RSS ditemukan.")
            return []

        for item in feed.entries:
            # Parsing waktu publish
            publish_time_obj = item.get('published_parsed')
            
            # Format tanggal tampilan
            try:
                publish_date_str = time.strftime('%d %b %Y', publish_time_obj)
            except:
                publish_date_str = "Baru saja"

            # Tanggal untuk sorting
            try:
                sortable_date = datetime.fromtimestamp(time.mktime(publish_time_obj))
            except:
                sortable_date = datetime.min

            news_item = {
                "title": item.get('title'),
                "url": item.get('link', '#'),
                "publisher": item.get('source', {}).get('title', 'News'),
                "date": publish_date_str, 
                "_sort_date": sortable_date 
            }
            all_news.append(news_item)
            
        # Sortir dari yang paling baru
        sorted_news = sorted(all_news, key=lambda x: x['_sort_date'], reverse=True)
        
        return sorted_news[:12]

    except Exception as e:
        print(f"Error fatal saat mengambil berita RSS: {e}")
        return []