import os
from datetime import datetime, timezone
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crypto Intelligence", page_icon="₿", layout="wide")
st.title("₿ Crypto Intelligence")
st.caption("Painel de análise Spot • BTC, SOL, AAVE e NEAR")
st.info("Ferramenta de análise educacional. Não executa ordens nem prevê preços com certeza.")

SYMBOLS = {"BTC": "BTCUSDT", "SOL": "SOLUSDT", "AAVE": "AAVEUSDT", "NEAR": "NEARUSDT"}
BASE = "https://data-api.binance.vision/api/v3/klines"

@st.cache_data(ttl=300)
def get_price(symbol):
    r=requests.get(f"{BASE}/api/v3/ticker/price", params={"symbol":symbol}, timeout=15)
    r.raise_for_status()
    return float(r.json()["price"])

@st.cache_data(ttl=300)
def get_klines(symbol, interval="4h", limit=250):
    r=requests.get(f"{BASE}/api/v3/klines", params={"symbol":symbol,"interval":interval,"limit":limit}, timeout=20)
    r.raise_for_status()
    cols=["time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
    df=pd.DataFrame(r.json(), columns=cols)
    for c in ["open","high","low","close","volume"]:
        df[c]=pd.to_numeric(df[c], errors="coerce")
    df["time"]=pd.to_datetime(df["time"], unit="ms", utc=True)
    return df

def add_indicators(df):
    d=df.copy()
    d["EMA50"]=d.close.ewm(span=50, adjust=False).mean()
    d["EMA200"]=d.close.ewm(span=200, adjust=False).mean()
    delta=d.close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs=gain/loss.replace(0, pd.NA)
    d["RSI14"]=100-(100/(1+rs))
    d["VOL20"]=d.volume.rolling(20).mean()
    tr=pd.concat([(d.high-d.low),(d.high-d.close.shift()).abs(),(d.low-d.close.shift()).abs()],axis=1).max(axis=1)
    d["ATR14"]=tr.rolling(14).mean()
    return d

def trend_signal(d):
    last=d.iloc[-1]
    points=0
    points += 1 if last.close>last.EMA200 else -1
    points += 1 if last.EMA50>last.EMA200 else -1
    points += 1 if last.RSI14>52 else (-1 if last.RSI14<48 else 0)
    points += 1 if last.volume>last.VOL20 else 0
    if points>=3: return "CENÁRIO COMPRADOR", "success", points
    if points<=-2: return "CENÁRIO VENDEDOR", "error", points
    return "NEUTRO / AGUARDAR", "warning", points

with st.sidebar:
    st.header("Configuração")
    timeframe=st.selectbox("Período principal", ["4h","1d"], index=0)
    st.caption("Dados de mercado públicos da Binance. Preços podem diferir da cotação executada no Nubank.")
    st.button("Atualizar dados", on_click=st.cache_data.clear)

cards=st.columns(4)
for card,(asset,symbol) in zip(cards,SYMBOLS.items()):
    try:
        price=get_price(symbol)
        card.metric(asset, f"${price:,.4f}" if price<10 else f"${price:,.2f}")
    except Exception:
        card.metric(asset, "Dados indisponíveis")

st.divider()
asset=st.selectbox("Ativo para análise", list(SYMBOLS.keys()))
symbol=SYMBOLS[asset]
try:
    data=add_indicators(get_klines(symbol, timeframe))
    last=data.iloc[-1]
    signal,color,score=trend_signal(data)
    left,right=st.columns([2,1])
    with left:
        st.subheader(f"{asset} • {timeframe}")
        chart=data.set_index("time")[["close","EMA50","EMA200"]].tail(150)
        st.line_chart(chart)
        st.subheader("Volume")
        st.bar_chart(data.set_index("time")[["volume"]].tail(80))
    with right:
        st.subheader("Leitura do mercado")
        getattr(st, color)(signal)
        st.metric("RSI (14)", f"{last.RSI14:.1f}")
        st.metric("EMA 50", f"${last.EMA50:,.4f}")
        st.metric("EMA 200", f"${last.EMA200:,.4f}")
        st.metric("ATR (14)", f"${last.ATR14:,.4f}")
        st.metric("Volume vs média 20", "Acima" if last.volume>last.VOL20 else "Abaixo")
        st.caption(f"Pontuação interna: {score} • candle atual pode ainda estar em formação.")
    st.subheader("Últimos candles")
    st.dataframe(data[["time","open","high","low","close","volume","RSI14"]].tail(10), use_container_width=True, hide_index=True)
except Exception as e:
    st.error(f"Não foi possível obter dados agora: {e}")

st.divider()
st.subheader("Monitoramento de baleias")
st.warning("O monitoramento on-chain ainda não está conectado nesta versão inicial. Grandes transferências não comprovam compra ou venda. Vamos habilitar fontes de blockchain e alertas após publicar o painel.")
st.markdown("**Próxima etapa:** integrar uma fonte on-chain/API com chave guardada em `Streamlit Secrets`, sem publicar credenciais no repositório.")

st.caption("Atualização de dados sob demanda; cache de 5 minutos. Este painel não é recomendação financeira.")
