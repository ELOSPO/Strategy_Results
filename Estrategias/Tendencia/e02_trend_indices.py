"""
Reel 17 dic - TREND FOLLOWING (Time-Series Momentum) en índices
Cada índice: largo si el retorno de 12 meses > 0 Y precio > media 200d; corto si ambas fallan
(nunca corto con --long-only); si las señales no coinciden, fuera.
Pesos por inverso de volatilidad (risk parity simple) + vol target 10%.
"""
import numpy as np
import pandas as pd

from common import (ANN, backtest, base_parser, demo_prices, download, rebalance_monthly,
                    report, save_signal, vol_target)

INDICES = ["^GSPC", "^NDX", "^GDAXI", "^N225", "^FTSE", "^HSI"]


def trend_weights(px: pd.DataFrame, lookback=252, ma=200, long_only=False,
                  target_vol=0.10) -> pd.DataFrame:
    """Pesos de la estrategia con información hasta el cierre de t (backtest los aplica en t+1)."""
    rets = px.pct_change()
    mom = px.pct_change(lookback)
    above = px > px.rolling(ma).mean()
    sig = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    sig = sig.mask((mom > 0) & above, 1.0)
    if not long_only:
        sig = sig.mask((mom <= 0) & ~above, -1.0)     # corto solo con ambas señales en contra
    sig = sig.where(mom.notna())

    vol = rets.rolling(60).std() * np.sqrt(ANN)
    invvol = (1 / vol)
    w = sig * invvol
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)  # bruto = 1
    w = rebalance_monthly(w)
    return vol_target(w, rets, target=target_vol, cap=2.0)


def main():
    p = base_parser(__doc__)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--ma", type=int, default=200)
    p.add_argument("--long-only", action="store_true")
    p.add_argument("--target-vol", type=float, default=0.10)
    a = p.parse_args()

    px = demo_prices(INDICES, vol=0.17, drift=0.06) if a.demo else \
        download(INDICES, a.start, a.end)
    rets = px.pct_change()
    w = trend_weights(px, a.lookback, a.ma, a.long_only, a.target_vol)

    r = backtest(w, rets, a.cost_bps)
    bh = backtest(pd.DataFrame(1 / px.shape[1], index=px.index, columns=px.columns), rets, 0)
    report("02_trend_indices", {"Trend following": r, "Buy & hold 6 índices": bh},
           a.outdir, "Time-series momentum en índices")
    save_signal("02_trend_indices", w, a.outdir)


if __name__ == "__main__":
    main()
