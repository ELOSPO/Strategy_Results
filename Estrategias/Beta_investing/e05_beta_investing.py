"""
Reel 20 dic - BETA INVESTING (Betting Against Beta, Frazzini & Pedersen)
Beta rodante de 252d vs SPY con shrinkage (Vasicek: 0.6*beta + 0.4*1).
 --mode lowbeta : (POR DEFECTO) solo largo el tercio de beta más bajo, pesos iguales
                  (versión que puedes comprar).
 --mode bab     : AVANZADO. Largo tercio de beta bajo apalancado a beta=1, corto tercio de beta alto
                  desapalancado a beta=1. No incluye costo de financiación. OJO: con esta lista de
                  large caps de hoy queda corto en las ganadoras tecnológicas (NVDA, AMD, AVGO...) y
                  en 2011-2026 perdió dinero con caídas muy grandes; su beta real no queda en cero.
"""
import pandas as pd

from common import backtest, base_parser, demo_prices, download, rebalance_monthly, report, save_signal
from e03_momentum_acciones import UNIVERSO


def shrunk_beta(rets: pd.DataFrame, mkt: pd.Series, window=252) -> pd.DataFrame:
    """Beta rodante vs el mercado, con información hasta t: Cov(r_i, r_m) / Var(r_m),
    encogida hacia 1 (Vasicek): 0.6 * beta + 0.4."""
    beta_raw = rets.rolling(window).cov(mkt).div(mkt.rolling(window).var(), axis=0)
    return 0.6 * beta_raw + 0.4 * 1.0


def main():
    p = base_parser(__doc__)
    p.add_argument("--mode", choices=["lowbeta", "bab"], default="lowbeta")
    p.add_argument("--window", type=int, default=252)
    a = p.parse_args()

    tk = UNIVERSO + ["SPY"]
    px = demo_prices(tk, vol=0.25, drift=0.07, corr=0.45) if a.demo else download(tk, a.start, a.end)
    mkt = px["SPY"].pct_change()
    rets = px.drop(columns="SPY").pct_change()

    beta = shrunk_beta(rets, mkt, a.window)

    rk = beta.rank(axis=1, method="first")
    n = beta.notna().sum(axis=1)
    k = (n / 3).round().clip(lower=1)
    low = rk.le(k, axis=0) & beta.notna()
    high = rk.gt((n - k), axis=0) & beta.notna()

    if a.mode == "bab":
        beta_l = beta.where(low).mean(axis=1)
        beta_h = beta.where(high).mean(axis=1)
        wl = low.astype(float).div(k, axis=0).div(beta_l, axis=0)
        wh = high.astype(float).div(k, axis=0).div(beta_h, axis=0)
        w = (wl - wh).fillna(0.0)
        titulo = "Betting Against Beta (neutral al mercado)"
        nombre = "Estrategia BAB"
    else:
        w = low.astype(float).div(k, axis=0).fillna(0.0)
        titulo = "Low beta long-only"
        nombre = "Low beta (tercio inferior)"

    w = rebalance_monthly(w)
    r = backtest(w, rets, a.cost_bps)
    spy = px["SPY"].pct_change().fillna(0.0)
    series = {nombre: r, "Buy & hold SPY": spy}
    report("05_beta_investing", series, a.outdir, titulo)

    realized = (rets * w.shift(1)).sum(axis=1)
    beta_real = realized.cov(mkt) / mkt.var()
    print(f"\nBeta realizada de la estrategia vs SPY: {beta_real:.2f}")
    save_signal("05_beta_investing", w, a.outdir)


if __name__ == "__main__":
    main()
