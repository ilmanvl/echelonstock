import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

def get_realtime_chart(ticker, period="1mo", interval="1h"):
    """
    Mengambil data dari yfinance dan membuat grafik candlestick ala TradingView
    yang rapat (tanpa gap akhir pekan/libur).
    """
    try:
        # 1. Ambil Data
        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        
        if df.empty:
            return "<div style='color:red; padding:20px; text-align:center;'>Data tidak tersedia untuk saat ini.</div>"

        # Ratakan Header Kolom (Fix MultiIndex)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        df = df.dropna()

        # Bersihkan Timezone
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        # ==============================================================================
        # FIX PENTING: Rapatkan Candle (Hapus Gap Akhir Pekan/Libur)
        # ==============================================================================
        # Kita ubah format tanggal di index menjadi STRING.
        # Ini memaksa Plotly menganggapnya sebagai urutan kategori, bukan garis waktu kalender.
        # Hasilnya: candle akan berjejer rapat tanpa celah untuk waktu pasar tutup.
        date_format = "%Y-%m-%d %H:%M" if interval.endswith('h') or interval.endswith('m') else "%Y-%m-%d"
        df.index = df.index.strftime(date_format)
        # ==============================================================================

        # Hitung EMA 20
        df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()

        # Konfigurasi Warna TradingView (Dark Theme)
        COLOR_BG = '#131722'
        COLOR_GRID = '#2A2E39'
        COLOR_TEXT = '#B2B5BE'
        COLOR_UP = '#089981'
        COLOR_DOWN = '#F23645'
        COLOR_EMA = '#FFD700'

        fig = go.Figure()

        # 2. Trace Candlestick
        fig.add_trace(go.Candlestick(
            x=df.index, # Index kini adalah string
            open=df['Open'], high=df['High'],
            low=df['Low'], close=df['Close'],
            name='Harga',
            increasing_line_color=COLOR_UP, increasing_fillcolor=COLOR_UP,
            decreasing_line_color=COLOR_DOWN, decreasing_fillcolor=COLOR_DOWN,
            line_width=1,
            showlegend=False
        ))

        # 3. Trace Garis EMA
        fig.add_trace(go.Scatter(
            x=df.index, # Index kini adalah string
            y=df['EMA_20'],
            mode='lines',
            line=dict(color=COLOR_EMA, width=1.5),
            name='EMA 20',
            hoverinfo='y'
        ))

        # 4. Pengaturan Layout
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor=COLOR_BG,
            plot_bgcolor=COLOR_BG,
            font=dict(family="Sans-serif, Arial", color=COLOR_TEXT, size=11),
            
            title=dict(
                text=f"<b>{ticker}</b> · {interval} · IDX",
                x=0.01, y=0.98, xanchor='left', yanchor='top',
                font=dict(size=14, color='white')
            ),
            
            height=500,
            margin=dict(l=0, r=60, t=30, b=0),
            
            hovermode='x unified',
            hoverdistance=100,
            spikedistance=1000,
            
            # --- Perubahan pada Sumbu X ---
            xaxis=dict(
                type='category', # <-- KUNCI: Paksa jadi axis kategori
                showgrid=True, gridwidth=1, gridcolor=COLOR_GRID,
                showline=False, zeroline=False,
                showspikes=True, spikethickness=1, spikecolor='#FFFFFF', spikemode='across',
                nticks=10, # Batasi jumlah label agar tidak terlalu ramai
                tickangle=-45 # Miringkan label agar mudah dibaca
            ),
            
            yaxis=dict(
                side='right',
                showgrid=True, gridwidth=1, gridcolor=COLOR_GRID,
                showline=False, zeroline=False,
                showspikes=True, spikethickness=1, spikecolor='#FFFFFF', spikemode='across',
                tickprefix="Rp "
            ),
            
            legend=dict(
                orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                bgcolor='rgba(0,0,0,0)', font=dict(size=10)
            )
        )

        config = {'displayModeBar': False, 'scrollZoom': True, 'showTips': False}
        chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn', config=config)
        return chart_html

    except Exception as e:
        print(f"Error membuat chart: {e}")
        return f"<div style='color:red; padding:20px; text-align:center;'>Error: {e}</div>"