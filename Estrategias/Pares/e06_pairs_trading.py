"""
Reel 21 dic - PAIRS TRADING (cointegración, walk-forward)
Cada 126 días: con los 252 días previos se prueban todos los pares dentro de cada sector
(Engle-Granger). Se eligen los K con menor p-valor (<0.05), hedge ratio por OLS en logs.
Spread z-score (ventana 60d): entra |z|>2, sale |z|<0.5, stop |z|>4, cierra al fin del bloque.
Filtro: solo pares con hedge ratio entre 0.3 y 3 (--bmin/--bmax).
Neutral en dólares. Los pares se re-seleccionan fuera de muestra -> sin look-ahead en la selección.
"""
import itertools

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from common import ANN, backtest, base_parser, download, report, save_signal

SECTORES = {
    "bebidas": ["KO", "PEP", "KDP"],
    "energia": ["XOM", "CVX", "COP", "EOG", "OXY"],
    "pagos": ["V", "MA"],
    "retail": ["HD", "LOW"],
    "bancos": ["JPM", "BAC", "WFC", "C"],
    "inv_banks": ["GS", "MS"],
    "logistica": ["UPS", "FDX"],
    "restaurantes": ["MCD", "YUM"],
    "telecom": ["T", "VZ"],
    "pharma": ["PFE", "MRK", "BMY"],
}
FORMACION, TRADING, ZWIN = 252, 126, 60


def demo_universe(years=14, seed=3) -> pd.DataFrame:
    """Sintético: dentro de cada sector las acciones comparten tendencia + spread OU."""
    rng = np.random.default_rng(seed)
    n = int(years * ANN)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    cols = {}
    for tks in SECTORES.values():
        trend = np.cumsum(rng.normal(0.0002, 0.012, n))
        for t in tks:
            ou, x = np.zeros(n), 0.0
            for i in range(n):
                x += -0.04 * x + rng.normal(0, 0.012)
                ou[i] = x
            cols[t] = 100 * np.exp(trend + ou)
    return pd.DataFrame(cols, index=idx)


def hedge_ratio(ly: pd.Series, lx: pd.Series) -> float:
    return float(np.cov(ly, lx)[0, 1] / np.var(lx, ddof=1))


def positions_from_z(z: np.ndarray, entry=2.0, exit_=0.5, stop=4.0, close_end=True) -> np.ndarray:
    pos = np.zeros(len(z))
    s = 0
    for i, zi in enumerate(z):
        if np.isnan(zi):
            pos[i] = s
            continue
        if s == 0:
            if zi > entry:
                s = -1          # spread caro: corto y, largo x
            elif zi < -entry:
                s = 1           # spread barato: largo y, corto x
        else:
            if abs(zi) < exit_ or abs(zi) > stop:
                s = 0
        pos[i] = s
    if close_end:
        pos[-1] = 0             # cierra al fin del bloque (salvo el bloque en curso)
    return pos


def pairs_weights(px: pd.DataFrame, k=5, pval=0.05, bmin=0.3, bmax=3.0):
    """Pesos diarios del pairs trading walk-forward y lista de pares elegidos por bloque.
    Filtro de hedge ratio: solo pares con bmin <= beta <= bmax. Un beta cercano a 0 (o negativo)
    no es un par: la operación queda como una sola acción sin cobertura."""
    lp = np.log(px)
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    candidatos = [c for g in SECTORES.values() for c in itertools.combinations(g, 2)
                  if c[0] in px and c[1] in px]
    historial = []
    for t0 in range(FORMACION, len(px) - 1, TRADING):
        form = lp.iloc[t0 - FORMACION:t0]
        elegidos = []
        for y, x in candidatos:
            ok = form[[y, x]].dropna()
            if len(ok) < FORMACION * 0.9:
                continue
            beta = hedge_ratio(ok[y], ok[x])
            if not (bmin <= beta <= bmax):
                continue
            pv = coint(ok[y], ok[x])[1]
            if pv < pval:
                elegidos.append((pv, y, x, beta))
        elegidos = sorted(elegidos)[:k]
        historial.append((px.index[t0].date(), [(y, x, round(b, 2)) for _, y, x, b in elegidos]))

        t1 = min(t0 + TRADING, len(px))
        ventana = slice(t0 - ZWIN, t1)
        for _, y, x, beta in elegidos:
            spread = lp[y] - beta * lp[x]
            z = ((spread - spread.rolling(ZWIN).mean()) / spread.rolling(ZWIN).std()).iloc[ventana]
            z = z.iloc[ZWIN:]                    # solo días del bloque de trading
            pos = positions_from_z(z.values, close_end=(t1 < len(px)))
            cap = 1.0 / k / (1 + abs(beta))
            w.loc[z.index, y] += pos * cap
            w.loc[z.index, x] += -pos * beta * cap
    return w, historial


def main():
    p = base_parser(__doc__)
    p.add_argument("--k", type=int, default=5, help="Máximo de pares simultáneos")
    p.add_argument("--pval", type=float, default=0.05)
    p.add_argument("--bmin", type=float, default=0.3, help="Hedge ratio mínimo aceptado")
    p.add_argument("--bmax", type=float, default=3.0, help="Hedge ratio máximo aceptado")
    a = p.parse_args()

    tks = sorted({t for g in SECTORES.values() for t in g})
    px = demo_universe() if a.demo else download(tks, a.start, a.end)
    w, historial = pairs_weights(px, a.k, a.pval, a.bmin, a.bmax)

    r = backtest(w, px.pct_change(), a.cost_bps)
    ew = px.pct_change().mean(axis=1).fillna(0.0)
    report("06_pairs_trading", {"Pairs trading": r, "Equal-weight acciones": ew}, a.outdir,
           "Pairs trading por cointegración (walk-forward)")
    print("\nPares seleccionados por bloque (últimos 3), con su hedge ratio:")
    for d, prs in historial[-3:]:
        print(f"  {d}: {prs}")
    save_signal("06_pairs_trading", w, a.outdir)


if __name__ == "__main__":
    main()
