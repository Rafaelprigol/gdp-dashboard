import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Crypto Risk Dashboard", page_icon="₿", layout="wide")
st.title("₿ Crypto Intelligence")
st.caption("Spot • BTC, SOL, AAVE e NEAR • Índice técnico de risco 0–100")
st.info("Painel de análise, não executa ordens. O índice é experimental e não prevê preços.")

SYMBOLS = {"BTC": "BTCUSDT", "SOL": "SOLUSDT", "AAVE": "AAVEUSDT", "NEAR": "NEARUSDT"}
# Endpoint público alternativo da Binance para dados de mercado
BASE = "https://data-api.binance.vision"

@st.cache_data(ttl=300)
def get_price(symbol):
    response = requests.get(f"{BASE}/api/v3/ticker/price", params={"symbol": symbol}, timeout=15)
    response.raise_for_status()
    return float(response.json()["price"])

@st.cache_data(ttl=300)
def get_klines(symbol, interval="4h", limit=250):
    response = requests.get(
        f"{BASE}/api/v3/klines",
        params={"symbol": symbol, "interval": interval, "limit": limit},
        timeout=20,
    )
    response.raise_for_status()
    cols = ["time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    df = pd.DataFrame(response.json(), columns=cols)
    for column in ["open", "high", "low", "close", "volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df.dropna(subset=["close", "high", "low", "volume"]).reset_index(drop=True)

def add_indicators(df):
    d = df.copy()
    d["EMA50"] = d["close"].ewm(span=50, adjust=False).mean()
    d["EMA200"] = d["close"].ewm(span=200, adjust=False).mean()

    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI14"] = 100 - (100 / (1 + rs))
    d["RSI14"] = d["RSI14"].fillna(50)

    d["VOL20"] = d["volume"].rolling(20, min_periods=1).mean()
    true_range = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift()).abs(),
        (d["low"] - d["close"].shift()).abs()
    ], axis=1).max(axis=1)
    d["ATR14"] = true_range.rolling(14, min_periods=1).mean()
    d["ATR_PCT"] = (d["ATR14"] / d["close"].replace(0, np.nan) * 100).fillna(0)
    d["MAX90"] = d["close"].rolling(90, min_periods=1).max()
    d["DRAWDOWN_PCT"] = ((d["MAX90"] - d["close"]) / d["MAX90"].replace(0, np.nan) * 100).clip(lower=0).fillna(0)
    d["EMA50_DISTANCE_PCT"] = ((d["close"] / d["EMA50"].replace(0, np.nan) - 1).abs() * 100).fillna(0)

    # Componente de volatilidade: percentil da volatilidade recente no histórico disponível.
    def rolling_percentile(values):
        current = values[-1]
        return float(np.mean(values <= current) * 100)

    d["RISK_VOL"] = d["ATR_PCT"].rolling(100, min_periods=20).apply(rolling_percentile, raw=True)
    d["RISK_VOL"] = d["RISK_VOL"].fillna(50).clip(0, 100)

    # Componentes adicionais, cada um convertido para escala 0–100.
    d["RISK_RSI"] = ((d["RSI14"] - 50).abs() * 2).clip(0, 100)
    d["RISK_EMA50"] = (d["EMA50_DISTANCE_PCT"] / 10 * 100).clip(0, 100)
    d["RISK_EMA200"] = np.where(d["close"] < d["EMA200"], 100, 20)
    d["RISK_DRAWDOWN"] = (d["DRAWDOWN_PCT"] / 30 * 100).clip(0, 100)

    # Pesos do índice: volatilidade 30%, RSI 15%, afastamento EMA50 15%,
    # posição abaixo da EMA200 15%, drawdown 25%.
    d["RISK_SCORE"] = (
        d["RISK_VOL"] * 0.30
        + d["RISK_RSI"] * 0.15
        + d["RISK_EMA50"] * 0.15
        + d["RISK_EMA200"] * 0.15
        + d["RISK_DRAWDOWN"] * 0.25
    ).clip(0, 100)
    return d

@st.cache_data(ttl=900)
def get_daily_history(symbol, limit=1000):
    """Daily candles for the historical Drawdown Risk view (up to API limit)."""
    response = requests.get(
        f"{BASE}/api/v3/klines",
        params={"symbol": symbol, "interval": "1d", "limit": limit},
        timeout=25,
    )
    response.raise_for_status()
    cols = ["time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]
    d = pd.DataFrame(response.json(), columns=cols)
    for column in ["open", "high", "low", "close", "volume"]:
        d[column] = pd.to_numeric(d[column], errors="coerce")
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True)
    d = d.dropna(subset=["close", "high", "low"]).reset_index(drop=True)
    return d


def add_drawdown_risk(df):
    """Transparent prototype: 0-100 risk of downside acceleration, not proprietary."""
    d = df.copy()
    close = d["close"]
    d["DD_HIGH_365"] = close.rolling(365, min_periods=30).max()
    d["DD_PCT_365"] = ((d["DD_HIGH_365"] - close) / d["DD_HIGH_365"] * 100).clip(0, 100)
    d["RET_7D"] = close.pct_change(7) * 100
    d["RET_PREV_7D"] = close.shift(7).pct_change(7) * 100
    d["RET_30D"] = close.pct_change(30) * 100
    d["EMA200_DAILY"] = close.ewm(span=200, adjust=False).mean()
    d["DAILY_VOL"] = close.pct_change().rolling(30, min_periods=15).std() * np.sqrt(365) * 100

    # Component scores: 0 means little current downside pressure; 100 means severe.
    d["DD_COMPONENT"] = (d["DD_PCT_365"] / 45 * 100).clip(0, 100)
    d["MOMENTUM_COMPONENT"] = ((-d["RET_30D"]) / 30 * 100).clip(0, 100)
    acceleration = (d["RET_PREV_7D"] - d["RET_7D"]).clip(lower=0)
    d["ACCEL_COMPONENT"] = (acceleration / 15 * 100).clip(0, 100)
    # Percentile of 30-day realized volatility against recent available history.
    def percentile_last(values):
        return float(np.mean(values <= values[-1]) * 100)
    d["VOL_COMPONENT"] = d["DAILY_VOL"].rolling(365, min_periods=60).apply(percentile_last, raw=True)
    d["VOL_COMPONENT"] = d["VOL_COMPONENT"].fillna(50).clip(0, 100)
    below_ema = ((d["EMA200_DAILY"] - close) / d["EMA200_DAILY"] * 100).clip(0, 20)
    d["TREND_COMPONENT"] = (below_ema / 20 * 100).clip(0, 100)
    d["DRAWDOWN_RISK"] = (
        d["DD_COMPONENT"] * 0.25
        + d["MOMENTUM_COMPONENT"] * 0.25
        + d["ACCEL_COMPONENT"] * 0.20
        + d["VOL_COMPONENT"] * 0.15
        + d["TREND_COMPONENT"] * 0.15
    ).clip(0, 100)
    return d


def drawdown_risk_label(score):
    if score < 35:
        return "Risco baixo", "success"
    if score < 65:
        return "Risco elevado", "warning"
    return "Alto risco", "error"


def risk_label(score):
    if score < 25:
        return "Risco baixo", "success"
    if score < 50:
        return "Risco moderado", "info"
    if score < 75:
        return "Risco elevado", "warning"
    return "Risco muito elevado", "error"

def trend_signal(data):
    last = data.iloc[-1]
    points = 0
    points += 1 if last["close"] > last["EMA200"] else -1
    points += 1 if last["EMA50"] > last["EMA200"] else -1
    points += 1 if last["RSI14"] > 52 else (-1 if last["RSI14"] < 48 else 0)
    points += 1 if last["volume"] > last["VOL20"] else 0
    if points >= 3:
        return "CENÁRIO COMPRADOR", "success", points
    if points <= -2:
        return "CENÁRIO VENDEDOR", "error", points
    return "NEUTRO / AGUARDAR", "warning", points

with st.sidebar:
    st.header("Configuração")
    timeframe = st.selectbox("Período principal", ["4h", "1d"], index=0)
    st.caption("Dados públicos de mercado da Binance. A cotação pode diferir da execução no Nubank.")
    st.button("Atualizar dados", on_click=st.cache_data.clear)

# Visão geral de preço
cards = st.columns(4)
for card, (asset, symbol) in zip(cards, SYMBOLS.items()):
    try:
        price = get_price(symbol)
        card.metric(asset, f"${price:,.4f}" if price < 10 else f"${price:,.2f}")
    except Exception:
        card.metric(asset, "Dados indisponíveis")

st.divider()
st.subheader("Velocímetros de risco por ativo")
st.caption("Cada velocímetro mostra o índice técnico de risco atual, de 0 a 100.")

risk_results = {}
for asset_name, asset_symbol in SYMBOLS.items():
    try:
        asset_data = add_indicators(get_klines(asset_symbol, timeframe))
        risk_results[asset_name] = float(asset_data.iloc[-1]["RISK_SCORE"])
    except Exception as error:
        risk_results[asset_name] = None
        st.caption(f"{asset_name}: não foi possível calcular o índice neste momento.")

gauge_cols = st.columns(4)
for gauge_col, (asset_name, risk_value) in zip(gauge_cols, risk_results.items()):
    with gauge_col:
        if risk_value is None:
            st.metric(asset_name, "Indisponível")
        else:
            gauge_color = "#2EAD67" if risk_value < 25 else ("#D9B333" if risk_value < 50 else ("#E58A2B" if risk_value < 75 else "#D94A4A"))
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_value,
                number={"suffix": "/100", "font": {"size": 27}},
                title={"text": asset_name, "font": {"size": 17}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickfont": {"size": 10}},
                    "bar": {"color": gauge_color, "thickness": 0.28},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 25], "color": "rgba(46,173,103,0.20)"},
                        {"range": [25, 50], "color": "rgba(217,179,51,0.20)"},
                        {"range": [50, 75], "color": "rgba(229,138,43,0.20)"},
                        {"range": [75, 100], "color": "rgba(217,74,74,0.20)"}
                    ],
                    "threshold": {"line": {"color": gauge_color, "width": 4}, "thickness": 0.8, "value": risk_value}
                }
            ))
            gauge.update_layout(height=190, margin=dict(l=12, r=12, t=38, b=8), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
            st.caption(risk_label(risk_value)[0])

asset = st.selectbox("Ativo para análise", list(SYMBOLS.keys()))
symbol = SYMBOLS[asset]

try:
    data = add_indicators(get_klines(symbol, timeframe))
    last = data.iloc[-1]
    signal, signal_color, trend_score = trend_signal(data)
    score = float(last["RISK_SCORE"])
    label, label_color = risk_label(score)

    st.subheader(f"Índice de risco • {asset}")
    gauge_col, details_col = st.columns([1, 2])
    with gauge_col:
        st.metric("Risco técnico (0–100)", f"{score:.0f}/100", label)
        st.progress(int(round(score)))
        st.caption("0 = menor risco técnico relativo • 100 = maior risco técnico")
    with details_col:
        st.markdown("**Faixas de interpretação**")
        st.markdown("🟢 0–24 baixo　🟡 25–49 moderado")
        st.markdown("🟠 50–74 elevado　🔴 75–100 muito elevado")
        st.caption("Faixas e pesos são uma metodologia experimental deste painel.")

    st.subheader("Histórico do índice de risco")
    risk_chart = data.set_index("time")[["RISK_SCORE"]].tail(150).rename(columns={"RISK_SCORE": "Risco 0–100"})
    st.line_chart(risk_chart, y="Risco 0–100")

    st.subheader("Fatores que compõem o risco")
    factors = pd.DataFrame({
        "Fator": ["Volatilidade (ATR relativo)", "RSI afastado de 50", "Distância da EMA 50",
                  "Preço abaixo da EMA 200", "Drawdown da máxima recente"],
        "Contribuição (0–100)": [
            last["RISK_VOL"], last["RISK_RSI"], last["RISK_EMA50"],
            last["RISK_EMA200"], last["RISK_DRAWDOWN"]
        ],
        "Peso": ["30%", "15%", "15%", "15%", "25%"]
    })
    st.dataframe(factors.style.format({"Contribuição (0–100)": "{:.1f}"}), use_container_width=True, hide_index=True)

    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"Preço e médias • {asset} • {timeframe}")
        price_chart = data.set_index("time")[["close", "EMA50", "EMA200"]].tail(150)
        st.line_chart(price_chart)
        st.subheader("Volume")
        st.bar_chart(data.set_index("time")[["volume"]].tail(80))
    with right:
        st.subheader("Leitura técnica")
        getattr(st, signal_color)(signal)
        st.metric("RSI (14)", f"{last['RSI14']:.1f}")
        st.metric("EMA 50", f"${last['EMA50']:,.4f}")
        st.metric("EMA 200", f"${last['EMA200']:,.4f}")
        st.metric("ATR (14)", f"${last['ATR14']:,.4f}")
        st.metric("Volume vs média 20", "Acima" if last["volume"] > last["VOL20"] else "Abaixo")
        st.caption(f"Pontuação de tendência: {trend_score} • Candle atual pode estar em formação.")

    st.divider()
    st.subheader(f"Drawdown Risk • {asset}")
    st.caption("Protótipo próprio inspirado no conceito do vídeo; não é a fórmula proprietária do VantageNode. Histórico diário disponível pela API pública (até 1.000 candles).")
    try:
        dd_data = add_drawdown_risk(get_daily_history(symbol))
        dd_last = dd_data.iloc[-1]
        dd_score = float(dd_last["DRAWDOWN_RISK"])
        dd_text, dd_color = drawdown_risk_label(dd_score)
        risk_col, info_col = st.columns([1, 2])
        with risk_col:
            st.metric("Risco de aceleração da queda", f"{dd_score:.0f}/100", dd_text)
            st.progress(int(round(dd_score)))
        with info_col:
            st.markdown("🟢 **0–34:** risco baixo　🟡 **35–64:** risco elevado　🔴 **65–100:** alto risco")
            st.caption("Mede pressão técnica de queda; não prevê o preço e não é sinal automático de compra ou venda.")

        fig = go.Figure()
        # Risk bands on the primary (left) axis.
        fig.add_hrect(y0=0, y1=35, fillcolor="rgba(46,173,103,0.10)", line_width=0, layer="below")
        fig.add_hrect(y0=35, y1=65, fillcolor="rgba(217,179,51,0.10)", line_width=0, layer="below")
        fig.add_hrect(y0=65, y1=100, fillcolor="rgba(217,74,74,0.10)", line_width=0, layer="below")
        fig.add_trace(go.Scatter(
            x=dd_data["time"], y=dd_data["close"], name="Preço (BTC/ativo)",
            line=dict(color="rgba(150,150,160,0.55)", width=1.2), yaxis="y2"
        ))
        risk_series = dd_data["DRAWDOWN_RISK"]
        for label, low, high, color in [
            ("Risco baixo", 0, 35, "#2EAD67"),
            ("Risco elevado", 35, 65, "#D9B333"),
            ("Alto risco", 65, 100.01, "#D94A4A"),
        ]:
            mask = (risk_series >= low) & (risk_series < high)
            fig.add_trace(go.Scatter(
                x=dd_data["time"].where(mask), y=risk_series.where(mask),
                name=label, mode="lines", connectgaps=False,
                line=dict(color=color, width=2.2),
                hovertemplate="%{x|%Y-%m-%d}<br>Risco: %{y:.1f}/100<extra>" + label + "</extra>"
            ))
        fig.update_layout(
            height=420, margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis=dict(title="Data"),
            yaxis=dict(title="Risco 0–100", range=[0, 100], side="left"),
            yaxis2=dict(title="Preço", overlaying="y", side="right", showgrid=False),
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "displaylogo": False})
        with st.expander("Como o protótipo calcula o risco"):
            st.markdown("""
            - Drawdown em relação à máxima móvel de 365 dias: **25%**
            - Momentum negativo de 30 dias: **25%**
            - Piora do retorno dos últimos 7 dias versus os 7 dias anteriores: **20%**
            - Percentil da volatilidade realizada de 30 dias: **15%**
            - Distância abaixo da EMA diária de 200 dias: **15%**

            Cada componente é convertido para 0–100 e combinado por média ponderada. Os pesos e limites são escolhas iniciais para teste, não uma metodologia validada nem a fórmula exata do indicador do vídeo.
            """)
    except Exception as dd_error:
        st.warning(f"Não foi possível carregar o histórico Drawdown Risk: {dd_error}")

    st.subheader("Últimos candles")
    st.dataframe(data[["time", "open", "high", "low", "close", "volume", "RSI14", "RISK_SCORE"]].tail(10),
                 use_container_width=True, hide_index=True)

except Exception as error:
    st.error(f"Não foi possível obter dados agora: {error}")

st.divider()
st.subheader("Monitoramento de baleias")
st.warning("O monitoramento on-chain ainda não está conectado. Grandes transferências não comprovam compra ou venda.")
st.caption("Próxima etapa: integrar uma fonte on-chain e alertas. Nunca publique chaves ou credenciais no repositório.")

st.caption("Dados sob demanda com cache de 5 minutos. Índice de risco experimental; não é recomendação financeira.")
