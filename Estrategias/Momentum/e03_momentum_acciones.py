"""
Reel 18 dic - MOMENTUM 12-1 en acciones (Jegadeesh & Titman)
Ranking por retorno de 12 meses excluyendo el último mes; largo el top quintil (pesos iguales),
rebalanceo mensual. Opcional --long-short para versión neutral al mercado.
OJO: el universo es una lista fija de large caps de hoy -> sesgo de supervivencia (úsala para
aprender la mecánica; para investigar en serio usa constituyentes históricos).
"""
import pandas as pd

from common import (backtest, base_parser, demo_prices, download, long_short_weights,
                    rebalance_monthly, report, save_signal)

UNIVERSO = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "V", "MA", "UNH",
            "JNJ", "PG", "XOM", "CVX", "HD", "KO", "PEP", "WMT", "COST", "MRK", "ABBV", "LLY",
            "AVGO", "ORCL", "CSCO", "ADBE", "CRM", "NFLX", "AMD", "INTC", "QCOM", "TXN", "HON",
            "CAT", "BA", "GE", "MMM", "DIS", "NKE", "MCD", "SBUX", "BAC", "WFC", "GS", "T",
            "VZ", "PFE", "ABT", "TMO", "LOW"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--top", type=float, default=0.2, help="Fracción del universo en cada pata")
    p.add_argument("--long-short", action="store_true")
    a = p.parse_args()

    px = demo_prices(UNIVERSO, vol=0.28, drift=0.08, corr=0.35) if a.demo else \
        download(UNIVERSO, a.start, a.end)
    rets = px.pct_change()

    score = px.shift(21) / px.shift(252) - 1            # 12-1
    n = max(int(round(px.shape[1] * a.top)), 1)
    if a.long_short:
        w = long_short_weights(score, n, n)
    else:
        w = long_short_weights(score, n, 0, gross_each_side=1.0)
    w = rebalance_monthly(w)

    r = backtest(w, rets, a.cost_bps)
    ew = backtest(pd.DataFrame(1 / px.shape[1], index=px.index, columns=px.columns), rets, 0)
    report("03_momentum_acciones", {"Momentum 12-1": r, "Equal-weight universo": ew},
           a.outdir, f"Momentum 12-1 (top {n} de {px.shape[1]})")
    save_signal("03_momentum_acciones", w, a.outdir)


if __name__ == "__main__":
    main()
