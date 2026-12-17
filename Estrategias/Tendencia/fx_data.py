"""
fx_data.py - Datos de divisas G10 compartidos por carry, momentum FX y value FX.
Todo se expresa como "USD por 1 unidad de moneda" -> el retorno es el de ir largo esa moneda vs USD.
"""
import numpy as np
import pandas as pd

from common import ANN, demo_prices, download

FX = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "AUD": "AUDUSD=X", "NZD": "NZDUSD=X",
      "JPY": "USDJPY=X", "CHF": "USDCHF=X", "CAD": "USDCAD=X",
      "NOK": "USDNOK=X", "SEK": "USDSEK=X"}
INVERT = {"JPY", "CHF", "CAD", "NOK", "SEK"}  # cotizan USD/XXX -> se invierten

# Tasas interbancarias 3M (OCDE) en FRED. Se descargan como CSV público, sin API key.
FRED_RATES = {"USD": "IR3TIB01USM156N", "EUR": "IR3TIB01EZM156N", "GBP": "IR3TIB01GBM156N",
              "AUD": "IR3TIB01AUM156N", "NZD": "IR3TIB01NZM156N", "JPY": "IR3TIB01JPM156N",
              "CHF": "IR3TIB01CHM156N", "CAD": "IR3TIB01CAM156N", "NOK": "IR3TIB01NOM156N",
              "SEK": "IR3TIB01SEM156N"}
# Series de respaldo: la OCDE dejó de actualizar EUR y GBP en ene-2026.
# EUR: Euribor 3M publicado vía Alemania (idéntico a la serie Eurozona, dif. máx 0.01 pp).
# GBP: tasa interbancaria a la vista (~SONIA); solo rellena los meses que faltan al final.
FRED_BACKUP = {"EUR": "IR3TIB01DEM156N", "GBP": "IRSTCI01GBM156N"}


def fred_series(sid: str, retries: int = 4) -> pd.Series:
    """Serie de FRED como CSV público (sin API key), con reintentos ante cortes de red."""
    import time
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
    for i in range(retries):
        try:
            s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
            return pd.to_numeric(s, errors="coerce").dropna()
        except Exception as e:  # noqa: BLE001 - red/DNS intermitente
            if i == retries - 1:
                raise SystemExit(f"No se pudo descargar {sid} de FRED: {e}")
            time.sleep(3 * (i + 1))


def fred_rates_monthly() -> pd.DataFrame:
    """Tasas 3M mensuales en % anual (fecha = primer día del mes), sin rezago."""
    cols = {}
    for ccy, sid in FRED_RATES.items():
        s = fred_series(sid)
        if ccy in FRED_BACKUP:
            b = fred_series(FRED_BACKUP[ccy])
            s = pd.concat([s, b[b.index > s.index[-1]]])  # empalma solo la cola faltante
        cols[ccy] = s
    return pd.DataFrame(cols).sort_index()


def usd_per_ccy(demo=False, start="2008-01-01", end=None) -> pd.DataFrame:
    """Precio de cada moneda en USD (columnas = EUR, GBP, ...)."""
    if demo:
        return demo_prices(list(FX), years=17, vol=0.08, drift=0.0, corr=0.35, seed=11)
    px = download(list(FX.values()), start=start, end=end)
    out = pd.DataFrame(index=px.index)
    for ccy, tk in FX.items():
        if tk not in px:
            continue
        out[ccy] = 1.0 / px[tk] if ccy in INVERT else px[tk]
    return out.dropna(how="all").ffill()


def load_rates(index: pd.DatetimeIndex, demo=False) -> pd.DataFrame:
    """Tasas 3M en % anual, alineadas diariamente con rezago de 1 mes (evita look-ahead)."""
    if demo:
        rng = np.random.default_rng(5)
        m = pd.date_range(index[0] - pd.offsets.MonthBegin(2), index[-1], freq="MS")
        base = rng.uniform(0.2, 4.5, len(FRED_RATES))
        steps = rng.normal(0, 0.12, (len(m), len(FRED_RATES))).cumsum(axis=0)
        rates = pd.DataFrame(np.clip(base + steps, 0, 12), index=m, columns=list(FRED_RATES))
    else:
        rates = fred_rates_monthly()
    rates = rates.shift(1)  # solo usamos el dato del mes anterior
    return rates.reindex(index, method="ffill")
