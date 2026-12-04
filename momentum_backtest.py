import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# establish files
membership_file = "dow_bloomberg_sheet1_Membership.csv"
prices_file = "dow_bloomberg_sheet3_Prices.csv"
bench_file = "dow_bloomberg_sheet4_Benchmarks.csv"
FF_FILE = "F-F_Research_Data_Factors.csv"
MOM_FILE = "F-F_Momentum_Factor.csv"

# project configurations
WEIGHTING = "equal"   # "equal" = 1/10 each, "price" = Dow-style (bigger share price = bigger weight)
TOP_N = 10            # stocks to hold
LOOKBACK, SKIP = 12, 1  # momentum = return from t-12 to t-1 (skips the most recent month)
COST = 0.00045        # 4.5 bps per $1 traded (two-sided turnover = sum of |weight changes|)
RISK_ADJUSTED = True  # rank by momentum / volatility (divide, not multiply)
TREND_FILTER = False  # hold cash when the Dow is below its 10-month average
SPLIT = "2020-01"     # results are also shown before / after this month
MARKET = "DJITR"      # benchmark column used as "the market" for alpha and beta
MTUM = "MTUM"         # MTUM column in the benchmarks sheet (None to skip)
RISK_FREE = 0.02      # yearly cash return, used only if the French RF column is missing
MC_YEARS, MC_SIMS, MC_BLOCK, MC_SEED = 10, 10000, 6, 42      # Monte Carlo forward test
FACTORS = ["Mkt-RF", "SMB", "HML", "UMD"]

# approximate sectors (hand-entered: check against Bloomberg); anything missing shows up as "Other"
SECTORS = {t: s for s, ts in {
    "Materials": "AA DD DOW SHW 1715651D", "Financials": "AIG AXP BAC C GS JPM TRV V",
    "Industrials": "BA CAT GE HON MMM RTX UTX", "Energy": "CVX XOM 9666655D", "Comm Services": "DIS T VZ GOOGL",
    "Cons Discretionary": "GM MTLQQ HD MCD NKE AMZN", "Cons Staples": "KO KFT MDLZ MO PG WMT WBA",
    "Health Care": "JNJ MRK PFE UNH AMGN", "Info Tech": "AAPL CRM CSCO HPQ IBM INTC MSFT NVDA"}.items()
    for t in ts.split()}
W = f"Top10 {WEIGHTING}-wt"
LABELS = {"net": f"{W} (net)", "gross": f"{W} (gross)", "dow_ew": "Dow 30 equal-wt", "dow": "Dow (DJITR)"}


def show(title, df, nd=3):
    print(f"\n{title}\n{df.round(nd).to_string()}")


# fixes ticker issues
def root(ticker):
    """same company can appear under different exchange codes: keep just the base ticker"""
    return str(ticker).replace(" Equity", "").replace(" Index", "").split()[0]

# processes level data
def read_levels(path, header_row, first_row):
    """Bloomberg sheet export: pairs of columns (date, level) under a ticker name -> month x ticker table"""
    raw = pd.read_csv(path, header=None, dtype=str)
    out = {}
    for c in range(1, raw.shape[1] - 1, 2):
        name = raw.iat[header_row, c]
        if pd.isna(name):
            continue
        dates = pd.to_datetime(raw.iloc[first_row:, c], format="%m/%d/%y", errors="coerce")
        levels = pd.to_numeric(raw.iloc[first_row:, c + 1], errors="coerce")
        ok = dates.notna() & levels.notna()
        s = pd.Series(levels[ok].values, index=dates[ok].dt.to_period("M"))
        s = s[~s.index.duplicated()]
        if root(name) not in out or len(s) > len(out[root(name)]):   # two tickers for one company: keep the longer
            out[root(name)] = s
    return pd.DataFrame(out).sort_index()


def read_french(path, names):
    """Ken French monthly CSV (YYYYMM rows, in percent); the annual table at the bottom is ignored"""
    rows = []
    for line in open(path, errors="ignore"):
        p = [x.strip() for x in line.split(",")]
        if len(p) > len(names) and len(p[0]) == 6 and p[0].isdigit():
            vals = [float(x) / 100 for x in p[1:len(names) + 1]]
            rows.append([pd.Period(year=int(p[0][:4]), month=int(p[0][4:]), freq="M")]
                        + [np.nan if v <= -0.99 else v for v in vals])      # -99.99 means missing
    return pd.DataFrame(rows, columns=["month"] + names).set_index("month")


raw = pd.read_csv(membership_file, header=None, dtype=str)
members = {}
for c in range(1, raw.shape[1] - 1, 2):
    if pd.isna(raw.iat[0, c]):
        continue
    names, wts = raw.iloc[3:, c], pd.to_numeric(raw.iloc[3:, c + 1], errors="coerce")
    ok = names.notna() & wts.notna()
    month = pd.to_datetime(raw.iat[0, c], format="%m/%d/%y").to_period("M")
    members[month] = {root(t): w for t, w in zip(names[ok], wts[ok])}

# layout: prices -> tickers on row 5, data from row 7 (total-return index); benchmarks -> tickers on row 0, data from row 5
prices = read_levels(prices_file, header_row=5, first_row=7)
bench = read_levels(bench_file, header_row=0, first_row=5)
returns = prices / prices.shift(1) - 1
mkt_ret = lambda col: bench[col] / bench[col].shift(1) - 1
dow = mkt_ret("DJITR")

try:
    ff = read_french(FF_FILE, ["Mkt-RF", "SMB", "HML", "RF"]).join(read_french(MOM_FILE, ["UMD"]), how="inner")
except FileNotFoundError as e:
    ff = None
    print(f"NOTE: {e.filename} not found: factor regressions skipped, flat RISK_FREE used as cash return.")


def rf_for(idx):
    flat = pd.Series(RISK_FREE / 12, index=idx)
    return ff["RF"].reindex(idx).fillna(flat) if ff is not None else flat


# backtest
def backtest(weighting):
    months, rows, contrib, sec_s, sec_d, old_w, miss, total = prices.index, [], {}, {}, {}, {}, {}, 0
    sec = lambda s: s.groupby([SECTORS.get(t, "Other") for t in s.index]).sum()
    for month in sorted(members):
        if month not in months:
            continue
        i, mem = months.get_loc(month), members[month]
        if i < LOOKBACK or i + 1 >= len(months):
            continue
        active = [t for t in mem if t in prices.columns and pd.notna(prices.iloc[i][t])]
        total += len(mem)
        for t in set(mem) - set(active):
            miss[t] = miss.get(t, 0) + 1

        score = prices.iloc[i - SKIP][active] / prices.iloc[i - LOOKBACK][active] - 1
        if RISK_ADJUSTED:
            win = returns.iloc[i - LOOKBACK + 1: i - SKIP + 1][active]
            score = score / win.std().where(win.count() >= LOOKBACK - SKIP - 1)
        picks = list(score.dropna().sort_values(ascending=False).index[:TOP_N])
        if not picks:
            continue
        w = pd.Series({t: mem[t] for t in picks}) if weighting == "price" else pd.Series(1.0, index=picks)
        w = w / w.sum()
        if TREND_FILTER:
            level = bench["DJITR"].loc[month - 9: month]
            if len(level) == 10 and level.iloc[-1] < level.mean():
                w = pd.Series(dtype=float)

        # turnover = target weights vs the weights actually held before rebalancing (after price drift)
        turnover = sum(abs(w.get(t, 0) - old_w.get(t, 0)) for t in set(w.index) | set(old_w))
        r_next = returns.iloc[i + 1].reindex(w.index).fillna(0)
        part = w * r_next                                         # each stock's contribution
        gross = part.sum()
        old_w = (w * (1 + r_next) / (1 + gross)).to_dict() if len(w) else {}

        ww = pd.Series(mem).reindex(active)
        ww = ww / ww.sum()
        nxt = months[i + 1]
        rows.append({"month": nxt, "gross": gross, "return": gross - COST * turnover, "cost": COST * turnover,
                     "turnover": turnover, "dow": dow.get(nxt), "dow_ew": returns.iloc[i + 1][active].mean(),
                     "dow_px": (ww * returns.iloc[i + 1][active].fillna(0)).sum(), "holdings": " ".join(picks)})
        contrib[nxt], sec_s[nxt], sec_d[nxt] = part, sec(w), sec(ww)
    return {"result": pd.DataFrame(rows).set_index("month"), "contrib": pd.DataFrame(contrib).T.fillna(0),
            "sec": pd.DataFrame(sec_s).T.fillna(0), "sec_dow": pd.DataFrame(sec_d).T.fillna(0),
            "missing": miss, "total": total}


bt = backtest(WEIGHTING)
res = bt["result"]
all_ = pd.DataFrame({"net": res["return"], "gross": res["gross"], "dow_ew": res["dow_ew"],
                     "dow": res["dow"].astype(float), "dow_px": res["dow_px"]})
mtum = mkt_ret(MTUM).reindex(all_.index) if MTUM and MTUM in bench.columns else None



def summary(r):
    r = r.dropna()
    if len(r) < 2:
        return dict.fromkeys(["Annual return", "Volatility", "Return / risk", "Worst drawdown"], np.nan)
    g = (1 + r).cumprod()
    return {"Annual return": g.iloc[-1] ** (12 / len(r)) - 1, "Volatility": r.std() * 12 ** 0.5,
            "Return / risk": r.mean() / r.std() * 12 ** 0.5, "Worst drawdown": (g / g.cummax().clip(lower=1) - 1).min()}


def perf(df, cols=LABELS):
    return pd.DataFrame({lab: summary(df[c]) for c, lab in cols.items()})


print(f"\n{len(all_)} months, {all_.index[0]} to {all_.index[-1]} (first {LOOKBACK} months are used by the lookback)")
show("Full period", perf(all_))
if SPLIT:
    cut = pd.Period(SPLIT, "M")
    show(f"Before {SPLIT} ({(all_.index < cut).sum()} months)", perf(all_[all_.index < cut]))
    show(f"{SPLIT} onward ({(all_.index >= cut).sum()} months)", perf(all_[all_.index >= cut]))

g, n = summary(res["gross"])["Annual return"], summary(res["return"])["Annual return"]
print(f"\nTurnover and costs (measured against drifted pre-rebalance weights; cost {COST * 1e4:.1f} bps per $1 traded)\n"
      f"  monthly turnover {res['turnover'].mean():.1%} two-sided ({res['turnover'].mean() / 2:.1%} one-way), "
      f"return gross {g:.2%} -> net {n:.2%} (drag {g - n:.2%}/yr)")

miss, total = bt["missing"], bt["total"]
if miss:
    share = sum(miss.values()) / total
    print(f"\n{'NOTE' if share < 0.01 else 'WARNING: results unreliable until the price sheet is complete'}: "
          f"{sum(miss.values())} of {total} Dow member-months ({share:.2%}) had no price and were skipped. "
          f"Worst: " + ", ".join(f"{t} ({n})" for t, n in sorted(miss.items(), key=lambda kv: -kv[1])[:8]))
chk = all_[["dow_px", "dow"]].dropna()
ann = lambda r: (1 + r).prod() ** (12 / len(r)) - 1
print(f"\nDividend check: DJITR (total return) beats a price-only replica of the Dow by {ann(chk['dow']) - ann(chk['dow_px']):.2%}/yr."
      f"\n  Near the Dow's dividend yield (~2-3%) => your stock prices EXCLUDE dividends; near 0 => total-return prices "
      f"(the current price sheet is TOT_RETURN_INDEX_GROSS_DVDS, so ~0 is expected).")


# regressions
def ols(y, X, lags=3):
    """OLS with intercept and Newey-West standard errors -> (coef/t table, R^2, n)"""
    X = X.copy()
    X.insert(0, "alpha", 1.0)
    A, yv = X.values, y.values
    b = np.linalg.lstsq(A, yv, rcond=None)[0]
    e = yv - A @ b
    Z = A * e[:, None]
    S = Z.T @ Z
    for L in range(1, lags + 1):
        G = Z[L:].T @ Z[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    inv = np.linalg.inv(A.T @ A)
    return pd.DataFrame({"coef": b, "t": b / np.sqrt(np.diag(inv @ S @ inv))}, index=X.columns), 1 - e.var() / yv.var(), len(yv)


def risk_stats(r, market):
    d = pd.concat([r, market], axis=1, keys=["r", "m"]).dropna()
    rf = rf_for(d.index)
    y, m = d["r"] - rf, d["m"] - rf
    co, _, n = ols(y, m.to_frame("mkt"))
    return {"Mean return (annual, x12)": d["r"].mean() * 12, "Std dev (annual)": d["r"].std() * 12 ** 0.5,
            "Sharpe ratio (annual)": y.mean() / d["r"].std() * 12 ** 0.5, "Alpha (annual)": co.loc["alpha", "coef"] * 12,
            "Alpha t-stat": co.loc["alpha", "t"], "Beta": co.loc["mkt", "coef"],
            "Correlation with market": d["r"].corr(d["m"]), "Months": n}


series = {LABELS["net"]: all_["net"], LABELS["dow_ew"]: all_["dow_ew"]}
if mtum is not None:
    series["MTUM"] = mtum
market = mkt_ret(MARKET).reindex(all_.index)
show(f"Risk statistics vs {MARKET} (cash = {'French RF' if ff is not None else f'{RISK_FREE:.1%}/yr'}; "
     f"Newey-West t-stats, |alpha t| > ~2 means unlikely to be luck)",
     pd.DataFrame({k: risk_stats(v, market) for k, v in series.items()}))

if mtum is not None and mtum.notna().any():
    sh = pd.concat([all_[["net", "dow"]], mtum.rename("mtum")], axis=1).dropna()
    show(f"MTUM comparison, shared period {sh.index[0]} to {sh.index[-1]} ({len(sh)} months)",
         perf(sh, {"net": LABELS["net"], "dow": LABELS["dow"], "mtum": "MTUM"}))
    d = sh["net"] - sh["mtum"]
    print(f"  {LABELS['net']} minus MTUM: {d.mean() * 12:+.2%}/yr, t-stat {d.mean() / d.std() * len(d) ** 0.5:.2f}")
elif MTUM:
    print(f"\nNOTE: no '{MTUM}' column in the benchmarks sheet, MTUM comparison skipped.")

if ff is not None:                                   # does the strategy actually load on momentum?
    out = {}
    for name, r in {**series, LABELS["gross"]: all_["gross"]}.items():
        d = pd.concat([r.rename("r"), ff], axis=1, join="inner").dropna()
        if len(d) < 24:
            continue
        co, r2, n = ols(d["r"] - d["RF"], d[FACTORS])
        col = {"Alpha (annual)": co.loc["alpha", "coef"] * 12, "Alpha t": co.loc["alpha", "t"]}
        for f in FACTORS:
            col[f"{f} beta"], col[f"{f} t"] = co.loc[f, "coef"], co.loc[f, "t"]
        out[name] = {**col, "R-squared": r2, "Months": n}
    show("FF3 + momentum (UMD) regression on excess returns. UMD beta near 0 / insignificant = "
         "strategy does not capture momentum (MTUM shows what a real loading looks like)", pd.DataFrame(out))

# contributions and sectors
cp = bt["contrib"]
for label, keep in [("Full period", lambda ix: np.ones(len(ix), bool))] + (
        [(f"{SPLIT} onward", lambda ix: ix >= pd.Period(SPLIT, "M"))] if SPLIT else []):
    t = (cp[keep(cp.index)].sum() * 100).sort_values()
    show(f"Stock contributions, {label} (sum of monthly weight x return, in % points): "
         f"5 biggest detractors, then 5 biggest contributors", pd.concat([t.head(5), t.tail(5)]).to_frame("contribution"), 2)
cp.to_csv("stock_contributions.csv")

ss, sd = bt["sec"], bt["sec_dow"]
show("Average sector weights (%)", pd.DataFrame({W: ss.mean(), "Dow members": sd.mean()}).fillna(0)
     .sort_values("Dow members", ascending=False) * 100, 1)
print(f"Largest sector in an average month: {ss.max(axis=1).mean():.0%}; "
      f"months with 50%+ in one sector: {(ss.max(axis=1) >= .5).sum()}"
      + ("\nNOTE: some tickers are not in SECTORS and show as 'Other'." if "Other" in ss.columns else ""))


# Monte Carlo forward test
def monte_carlo(r, b):
    """block bootstrap of past monthly returns -> growth paths of $1, shape (sims, months, 2): strategy and Dow"""
    d = pd.concat([r, b], axis=1).dropna().values
    T, rng = MC_YEARS * 12, np.random.default_rng(MC_SEED)
    starts = rng.integers(0, len(d), size=(MC_SIMS, int(np.ceil(T / MC_BLOCK))))
    idx = ((starts[:, :, None] + np.arange(MC_BLOCK)) % len(d)).reshape(MC_SIMS, -1)[:, :T]
    return np.cumprod(1 + d[idx], axis=1)


mc = monte_carlo(all_["net"], all_["dow"])
a = mc[:, -1, :] ** (1 / MC_YEARS) - 1
q = lambda x: " / ".join(f"{v:.1%}" for v in np.percentile(x, [5, 50, 95]))
print(f"\nForward test: {MC_SIMS} block-bootstrap paths ({MC_BLOCK}-month blocks), {MC_YEARS} years ahead. "
      f"Annualised return, 5th / median / 95th percentile:\n  {LABELS['net']}: {q(a[:, 0])}   Dow: {q(a[:, 1])}   "
      f"P(beats Dow) {(a[:, 0] > a[:, 1]).mean():.0%}, P(loses money) {(mc[:, -1, 0] < 1).mean():.0%}")
print("  (The bootstrap reuses past months, so it assumes the future resembles the past and cannot capture a new regime.)")


# figure generation
C = {"net": "#1f77b4", "dow_ew": "#8c8c8c"}
def plain_log(ax):
    """log y-axis with plain $ labels (e.g. $2, $5, $10) instead of 10^x notation"""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}" if v in (2, 3, 5, 20, 30, 50) else ""))


growth = lambda r: (1 + r.dropna()).cumprod()
xs = lambda g: g.index.to_timestamp()

fig, a1 = plt.subplots(figsize=(11, 5.5))
curves = {**{c: LABELS[c] for c in ("net", "dow_ew")}}
for c, lab in curves.items():
    g = growth(mtum if c == "mtum" else all_[c])
    a1.plot(xs(g), g.values, color=C[c], lw=1.8 if c == "net" else 1.2, label=lab)
plain_log(a1)
a1.set(ylabel="Growth of $1 (log scale)", title="Historic Returns: CapMo vs DJIA Equal Weight")
if SPLIT:
    a1.axvline(cut.to_timestamp(), color="gray", ls=":")
    a1.text(cut.to_timestamp(), a1.get_ylim()[0], f" {SPLIT}", color="gray", va="bottom")
a1.legend(loc="upper left")
a1.grid(alpha=.3)
fig.tight_layout()
fig.savefig("backtest_chart1.png", dpi=150)


C = {"net": "#1f77b4", "dow_ew": "#8c8c8c", "dow": "#111111", "mtum": "#d62728"}


def plain_log(ax):
    """log y-axis with plain $ labels (e.g. $2, $5, $10) instead of 10^x notation"""
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}" if v in (2, 3, 5, 20, 30, 50) else ""))


growth = lambda r: (1 + r.dropna()).cumprod()
xs = lambda g: g.index.to_timestamp()

fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
curves = {**{c: LABELS[c] for c in ("net", "dow_ew", "dow")}, **({"mtum": "MTUM"} if mtum is not None else {})}
for c, lab in curves.items():
    g = growth(mtum if c == "mtum" else all_[c])
    a1.plot(xs(g), g.values, color=C[c], lw=1.8 if c == "net" else 1.2, label=lab)
    if c in ("net", "dow"):
        a2.plot(xs(g), (g / g.cummax() - 1).values * 100, color=C[c], lw=1)
plain_log(a1)
a1.set(ylabel="Growth of $1 (log scale)", title="Backtest: top-10 Dow momentum vs benchmarks (net of costs)")
a2.set(ylabel="Drawdown (%)")
if SPLIT:
    for ax in (a1, a2):
        ax.axvline(cut.to_timestamp(), color="gray", ls=":")
    a1.text(cut.to_timestamp(), a1.get_ylim()[0], f" {SPLIT}", color="gray", va="bottom")
a1.legend(loc="upper left")
a1.grid(alpha=.3), a2.grid(alpha=.3)
fig.tight_layout()
fig.savefig("backtest_chart.png", dpi=150)


fig, ax = plt.subplots(figsize=(9, 5.5))
hist, dh = growth(all_["net"]), growth(all_["dow"])
fx = pd.period_range(hist.index[-1], periods=MC_YEARS * 12 + 1, freq="M").to_timestamp()
band = np.hstack([np.full((5, 1), hist.iloc[-1]), np.percentile(mc[:, :, 0], [5, 25, 50, 75, 95], axis=0) * hist.iloc[-1]])
ax.plot(xs(hist), hist.values, color=C["net"], lw=1.8, label=f"{LABELS['net']}: backtest")
ax.plot(xs(dh), dh.values, color=C["dow"], lw=1, label="Dow: backtest")
ax.fill_between(fx, band[0], band[4], color=C["net"], alpha=.15, label="5th-95th percentile")
ax.fill_between(fx, band[1], band[3], color=C["net"], alpha=.30, label="25th-75th percentile")
ax.plot(fx, band[2], color=C["net"], ls="--", lw=1.5, label="Median forecast")
ax.plot(fx, np.r_[dh.iloc[-1], np.percentile(mc[:, :, 1], 50, axis=0) * dh.iloc[-1]], color=C["dow"], ls="--", lw=1,
        label="Dow median forecast")
ax.axvline(hist.index[-1].to_timestamp(), color="gray", ls=":")
plain_log(ax)
ax.set(ylabel="Growth of $1 (log scale)", title=f"{LABELS['net']}: {MC_YEARS}-year forward test ({MC_SIMS:,} bootstrap paths)")
ax.grid(alpha=.3), ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("forward_test_chart.png", dpi=150)

# save files
out = all_.join(res[["turnover", "cost"]])
out["holdings"] = res["holdings"]
out.to_csv("monthly_returns.csv")
print("\nHolding for next month:", res["holdings"].iloc[-1])
print("Saved monthly_returns.csv, stock_contributions.csv, backtest_chart.png, forward_test_chart.png")