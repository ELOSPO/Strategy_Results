"""
Reel 19 dic - DUAL MOMENTUM (Gary Antonacci, GEM)
Cada mes: (1) momentum RELATIVO entre renta variable EE.UU. / desarrollados ex-EE.UU. / emergentes,
(2) momentum ABSOLUTO: el ganador debe superar al efectivo (T-Bills) en 12 meses; si no -> bonos.
Un solo activo en cartera a la vez. Usa ETFs (SPY, EFA, EEM, AGG, BIL).
"""
import numpy as np
import pandas as pd

from common import backtest, base_parser, demo_prices, download, rebalance_monthly, report, save_signal

RIESGO = ["SPY", "EFA", "EEM"]
BONOS = "AGG"
CASH = "BIL"


def gem_weights(px: pd.DataFrame, lookback=252) -> pd.DataFrame:
    """Pesos con información hasta el cierre de t (backtest los aplica en t+1). Un activo a la vez."""
    mom = px.pct_change(lookback)
    best = mom[RIESGO].fillna(-np.inf).idxmax(axis=1)    # momentum relativo
    best_mom = mom[RIESGO].max(axis=1)
    risk_on = best_mom > mom[CASH]                       # momentum absoluto vs efectivo

    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    for t in RIESGO:
        w[t] = ((best == t) & risk_on).astype(float)
    w[BONOS] = (~risk_on).astype(float)
    w = w.where(mom[RIESGO].notna().all(axis=1) & mom[CASH].notna(), 0.0)
    return rebalance_monthly(w)


def main():
    p = base_parser(__doc__)
    p.add_argument("--lookback", type=int, default=252)
    a = p.parse_args()

    tk = RIESGO + [BONOS, CASH]
    if a.demo:
        px = demo_prices(tk, vol=0.14, drift=0.05, corr=0.3)
        px[CASH] = 100 * (1.02 ** (pd.Series(range(len(px)), index=px.index) / 252))
    else:
        px = download(tk, a.start, a.end)
    rets = px.pct_change()
    w = gem_weights(px, a.lookback)

    r = backtest(w, rets, a.cost_bps)
    spy = rets["SPY"].fillna(0.0)
    report("04_dual_momentum", {"Dual momentum (GEM)": r, "Buy & hold SPY": spy},
           a.outdir, "Dual momentum global")
    save_signal("04_dual_momentum", w, a.outdir)


if __name__ == "__main__":
    main()
