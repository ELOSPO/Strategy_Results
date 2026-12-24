"""
common.py - Núcleo compartido de las 9 estrategias institucionales
@thequant_trader

Contiene: descarga de datos, datos sintéticos para modo --demo, motor de backtest
vectorizado (con costos y rezago de 1 día para evitar look-ahead), métricas y gráfica.

Convención clave: los pesos se calculan con información hasta el cierre de t
y se aplican a los retornos de t+1 (shift(1) dentro de `backtest`).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#0B1F3A"
GOLD = "#C9A227"
GREY = "#8A94A6"
PALETTE = [GOLD, NAVY, GREY, "#2E7D6B", "#B5483A"]
ANN = 252


# ----------------------------------------------------------------------------
# CLI común
# ----------------------------------------------------------------------------
def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--demo", action="store_true",
                   help="Usa datos sintéticos (sin internet) para probar el código")
    p.add_argument("--start", default="2010-01-01", help="Fecha inicial de datos")
    p.add_argument("--end", default=None, help="Fecha final (opcional)")
    p.add_argument("--cost-bps", type=float, default=2.0,
                   help="Costo por unidad de turnover, en puntos básicos (default 2)")
    p.add_argument("--outdir", default="salidas", help="Carpeta de salidas")
    return p


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def download(tickers, start="2010-01-01", end=None) -> pd.DataFrame:
    """Precios de cierre ajustados desde Yahoo Finance (yfinance)."""
    try:
        import yfinance as yf
    except ImportError:
        raise SystemExit("Falta yfinance:  pip install yfinance")
    tickers = list(tickers)
    px = yf.download(tickers, start=start, end=end, auto_adjust=True,
                     progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px.reindex(columns=tickers).dropna(how="all").ffill()
    faltan = [t for t in tickers if px[t].isna().all()]
    if faltan:
        print(f"[aviso] sin datos para: {faltan}")
        px = px.drop(columns=faltan)
    return px


def demo_prices(tickers, years=14, seed=7, vol=0.18, drift=0.06, corr=0.5) -> pd.DataFrame:
    """Precios sintéticos con un factor común (solo para probar que el código corre)."""
    rng = np.random.default_rng(seed)
    n = int(years * ANN)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    k = len(tickers)
    common = rng.standard_normal(n)
    eps = rng.standard_normal((n, k))
    z = np.sqrt(corr) * common[:, None] + np.sqrt(1 - corr) * eps
    vols = rng.uniform(0.6, 1.5, k) * vol
    mu = rng.uniform(0.0, 2 * drift, k)
    r = mu / ANN + z * vols / np.sqrt(ANN)
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list(tickers))


# ----------------------------------------------------------------------------
# Construcción de pesos
# ----------------------------------------------------------------------------
def rebalance_monthly(w: pd.DataFrame) -> pd.DataFrame:
    """Congela los pesos del último día hábil de cada mes hasta el siguiente cierre de mes."""
    s = w.index.to_series()
    is_me = s.groupby(w.index.to_period("M")).transform("max") == s
    w2 = w.copy()
    w2.loc[~is_me.values, :] = np.nan
    return w2.ffill().fillna(0.0)


def long_short_weights(score: pd.DataFrame, n_long: int, n_short: int,
                       gross_each_side: float = 0.5) -> pd.DataFrame:
    """Top n_long (score alto) en largo y bottom n_short en corto, pesos iguales.
    Cada pata suma `gross_each_side` (0.5 -> exposición bruta 1.0, neto 0)."""
    rk = score.rank(axis=1, method="first")
    nvalid = score.notna().sum(axis=1)
    long_m = rk.gt((nvalid - n_long).values[:, None])
    short_m = rk.le(n_short)
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    w = w.mask(long_m & score.notna(), gross_each_side / n_long)
    if n_short > 0:
        w = w.mask(short_m & score.notna(), -gross_each_side / n_short)
    return w


def vol_target(w: pd.DataFrame, rets: pd.DataFrame, target=0.10, lookback=60,
               cap=3.0) -> pd.DataFrame:
    """Escala los pesos para que la volatilidad realizada de la estrategia ~ target."""
    strat = (w.shift(1) * rets).sum(axis=1)
    rv = strat.rolling(lookback).std() * np.sqrt(ANN)
    scale = (target / rv).clip(upper=cap).fillna(0.0)
    return w.mul(scale, axis=0)


# ----------------------------------------------------------------------------
# Backtest y métricas
# ----------------------------------------------------------------------------
def backtest(w: pd.DataFrame, rets: pd.DataFrame, cost_bps: float = 2.0) -> pd.Series:
    """Retornos netos diarios. Pesos de t se aplican a retornos de t+1."""
    w = w.reindex(rets.index).fillna(0.0)
    wl = w.shift(1).fillna(0.0)
    gross = (wl * rets.fillna(0.0)).sum(axis=1)
    turnover = wl.diff().abs().sum(axis=1).fillna(0.0)
    return gross - turnover * cost_bps / 1e4


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    r = r.loc[r.ne(0).idxmax():] if r.ne(0).any() else r  # arranca en el primer retorno != 0
    if len(r) < 30:
        return {k: np.nan for k in ["CAGR", "Vol", "Sharpe", "MaxDD", "Calmar", "Hit"]}
    eq = (1 + r).cumprod()
    years = len(r) / ANN
    cagr = eq.iloc[-1] ** (1 / years) - 1
    vol = r.std() * np.sqrt(ANN)
    sharpe = r.mean() / r.std() * np.sqrt(ANN) if r.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MaxDD": mdd,
            "Calmar": calmar, "Hit": (r > 0).mean()}


def report(name: str, series: dict, outdir: str = "salidas", title: str | None = None) -> pd.DataFrame:
    """series: {'Estrategia': r1, 'Benchmark': r2, ...} con retornos diarios.
    El primero es la estrategia principal. Guarda PNG + CSV y imprime la tabla."""
    os.makedirs(outdir, exist_ok=True)
    start = max(s.loc[s.ne(0).idxmax():].index[0] if s.ne(0).any() else s.index[0]
                for s in series.values())
    ser = {k: v.loc[start:] for k, v in series.items()}
    tabla = pd.DataFrame({k: metrics(v) for k, v in ser.items()}).T
    fmt = tabla.copy()
    for c in ["CAGR", "Vol", "MaxDD", "Hit"]:
        fmt[c] = (tabla[c] * 100).map("{:.1f}%".format)
    for c in ["Sharpe", "Calmar"]:
        fmt[c] = tabla[c].map("{:.2f}".format)
    print(f"\n=== {title or name} ===  ({start.date()} -> {list(ser.values())[0].index[-1].date()})")
    print(fmt.to_string())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    fig.patch.set_facecolor("white")
    for i, (k, v) in enumerate(ser.items()):
        eq = (1 + v).cumprod()
        a1.plot(eq.index, eq.values, label=k, color=PALETTE[i % len(PALETTE)],
                lw=2.2 if i == 0 else 1.3)
    a1.set_yscale("log")
    fmt_x = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}x")
    a1.yaxis.set_major_formatter(fmt_x)
    a1.yaxis.set_minor_formatter(fmt_x)
    a1.set_title(title or name, color=NAVY, fontweight="bold", loc="left")
    a1.legend(frameon=False)
    a1.grid(alpha=0.25)
    first = list(ser.values())[0]
    eq0 = (1 + first).cumprod()
    dd = eq0 / eq0.cummax() - 1
    a2.fill_between(dd.index, dd.values * 100, 0, color=NAVY, alpha=0.5)
    a2.set_ylabel("Drawdown %")
    a2.grid(alpha=0.25)
    fig.text(0.99, 0.005, "@thequant_trader · educativo, no es recomendación",
             ha="right", va="bottom", fontsize=7, color=GREY)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{name}_equity.png"), dpi=150)
    plt.close(fig)

    pd.DataFrame(ser).to_csv(os.path.join(outdir, f"{name}_retornos.csv"))
    return tabla


def save_signal(name: str, w: pd.DataFrame, outdir: str = "salidas") -> pd.Series:
    """Guarda los pesos objetivo más recientes (para operar la señal de hoy)."""
    os.makedirs(outdir, exist_ok=True)
    last = w.iloc[-1]
    last = last[last.abs() > 1e-9].sort_values(ascending=False)
    last.rename("peso").to_csv(os.path.join(outdir, f"{name}_senal_actual.csv"),
                               index_label="ticker")
    print(f"\nSeñal actual ({w.index[-1].date()}):")
    print(last.round(3).to_string() if len(last) else "  (sin posiciones)")
    return last
