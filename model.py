import numpy as np
import pandas as pd

WORKBOOK = "FRA_maize_data.xlsx"
RESULTS = "FRA_model_results.xlsx"
HORIZON = 8
PATHS = 6000
SEED = 11
GRID_R = np.arange(0, 2.51e6, 5e4)
TARGETS = (0.10, 0.05, 0.02, 0.01)
FLOOR_PRICE_PER_TONNE = 347 * 20


def load_parameters(path=WORKBOOK):
    table = pd.read_excel(path, sheet_name="Parameters", nrows=11)
    params = {str(r.iloc[0]).split(" ")[0]: tuple(float(r.iloc[k]) for k in (1, 2, 3)) for _, r in table.iterrows()}
    supply = pd.read_excel(path, sheet_name="Other supply")
    other = supply[pd.to_numeric(supply.iloc[:, 0], errors="coerce").notna()].iloc[:, 10].astype(float)
    positive = other[other > 0]
    params["other_supply"] = (positive.min(), positive.median(), positive.max())
    return params


def load_series(path=WORKBOOK):
    d = pd.read_excel(path, sheet_name="Maize production").iloc[:, :9]
    d.columns = ["year", "season", "cfs", "bought", "target", "req", "carry", "floor", "cap"]
    d = d.sort_values("year").reset_index(drop=True)
    d["log_ratio"] = np.log(d.cfs / d.req)
    return d


def build_case(params, case="base", large_import_cap=False, hold_scale=1.0):
    low_cost, high_cost = {"cheap": (0, 2), "base": (1, 1), "costly": (2, 0)}[case]
    return dict(
        hold=params["hold"][low_cost] * hold_scale,
        rent_extra=params["rent_extra"][low_cost],
        loss_own=params["loss_own"][low_cost],
        loss_rent=params["loss_rent"][low_cost],
        import_cost=params["imp_cost"][low_cost],
        import_delay=params["import_delay"][low_cost],
        finance_premium=params["fin_prem"][low_cost],
        sale_ratio=params["sale_ratio"][high_cost],
        other_supply=params["other_supply"][high_cost],
        buy_budget=params["buy_budget"][1],
        max_buy_share=params["max_buy_share"][2],
        import_cap=1.5e6 if large_import_cap else params["import_cap"][2],
        requirement=4.2e6,
        capacity=1105510.0,
    )


def calibrate(series):
    surplus = series[series.cfs > series.req]
    stock = series.bought + series.carry
    drawn = ((stock - series.carry.shift(-1)) / np.maximum(stock - 5e5, 1)).where(stock > 5e5).clip(0, 1)
    return dict(
        log_ratio=series.log_ratio.values,
        price_support=float((surplus.bought / surplus.cfs).mean()),
        drawdown=float(drawn.mean()),
        surplus_years=int(len(surplus)),
        forecast_sd=0.04,
    )


class Shocks:
    def __init__(self, cal, paths, horizon, seed):
        g = np.random.default_rng(seed)
        self.log_ratio = cal["log_ratio"][g.integers(0, len(cal["log_ratio"]), (paths, horizon))] + 0.05 * g.standard_normal((paths, horizon))
        self.forecast = cal["forecast_sd"] * g.standard_normal((paths, horizon))
        self.paths, self.horizon = paths, horizon


def step(stock, harvest, forecast, requirement, capacity, policy, par):
    target, support, drawdown = policy
    bought = np.minimum(np.maximum(0, target - stock) + support * harvest * (forecast > requirement), par["max_buy_share"] * harvest)
    held = stock + bought
    own, rented = np.minimum(held, capacity), np.maximum(0, held - capacity)
    loss = par["loss_own"] * own + par["loss_rent"] * rented
    holding = par["hold"] * own + (par["hold"] + par["rent_extra"]) * rented
    after_loss = held - loss
    need = np.maximum(0, requirement - (harvest - bought) - par["other_supply"] * requirement)
    released = np.minimum(after_loss, need)
    drawn_down = drawdown * np.maximum(0, after_loss - released - target)
    remaining = need - released
    imports = np.minimum(remaining, par["import_cap"])
    unmet = np.maximum(0, remaining - (1 - par["import_delay"]) * imports)
    next_stock = after_loss - released - drawn_down
    financing = par["finance_premium"] * np.maximum(0, bought - par["buy_budget"])
    recovery = par["sale_ratio"] if par.get("drawdown_recovery") is None else par["drawdown_recovery"]
    cash = bought - par["sale_ratio"] * released - recovery * drawn_down + holding + par["import_cost"] * imports + financing
    cost = cash - par["sale_ratio"] * (next_stock - stock)
    return dict(stock=next_stock, cost=cost, cash=cash, unmet=unmet, bought=bought, rented=rented, imports=imports)


def simulate(policy, par, shocks):
    stock = np.full(shocks.paths, float(policy[0]))
    costs, cash, unmet = [], [], []
    for t in range(shocks.horizon):
        harvest = par["requirement"] * np.exp(shocks.log_ratio[:, t])
        forecast = harvest * np.exp(shocks.forecast[:, t])
        out = step(stock, harvest, forecast, par["requirement"], par["capacity"], policy, par)
        stock = out["stock"]
        costs.append(out["cost"]); cash.append(out["cash"]); unmet.append(out["unmet"])
    costs, cash, unmet = np.array(costs), np.array(cash), np.array(unmet)
    flat = np.sort(costs.ravel())
    worst = flat[-max(1, int(0.05 * flat.size)):]
    return dict(mean_cost=costs.mean(), tail_cost=worst.mean(), peak_cash=np.percentile(cash.max(axis=0), 95),
                shortage_prob=(unmet > 0).mean(), path_shortage_prob=(unmet > 0).any(axis=0).mean(), unmet_kt=unmet.mean() / 1e3)


def cheapest(target_prob, par, shocks):
    best = None
    for reserve in GRID_R:
        result = simulate((reserve, 0.0, 0.0), par, shocks)
        if result["shortage_prob"] <= target_prob and (best is None or result["mean_cost"] < best[1]["mean_cost"]):
            best = ((reserve, 0.0, 0.0), result)
    return best


def smallest_feasible(target_prob, par, shocks):
    for reserve in GRID_R:
        if simulate((reserve, 0.0, 0.0), par, shocks)["shortage_prob"] <= target_prob:
            return reserve
    return np.nan


def drawdown_sensitivity(par, cal, shocks, shares=(0.3, 0.5, None, 1.0)):
    rows = []
    for share in shares:
        share = cal["drawdown"] if share is None else share
        out = simulate((5e5, cal["price_support"], share), par, shocks)
        rows.append(dict(drawdown_share=round(share, 2), **out))
    return pd.DataFrame(rows)


def recovery_sensitivity(par, cal, shocks, shares=(1.0, 0.5, 0.0)):
    rows = []
    for share in shares:
        case = {**par, "drawdown_recovery": share * par["sale_ratio"]}
        out = simulate((5e5, cal["price_support"], cal["drawdown"]), case, shocks)
        rows.append(dict(recovery_share_of_sale_price=share, **out))
    return pd.DataFrame(rows)


def shortage_clustering(reserve, par, shocks):
    stock = np.full(shocks.paths, float(reserve))
    unmet = []
    for t in range(shocks.horizon):
        harvest = par["requirement"] * np.exp(shocks.log_ratio[:, t])
        forecast = harvest * np.exp(shocks.forecast[:, t])
        out = step(stock, harvest, forecast, par["requirement"], par["capacity"], (reserve, 0.0, 0.0), par)
        stock = out["stock"]
        unmet.append(out["unmet"] > 0)
    unmet = np.array(unmet)
    previous, following = unmet[:-1], unmet[1:]
    return dict(annual_probability=unmet.mean(), probability_after_shortage=following[previous].mean(),
                independent_eight_year=1 - (1 - unmet.mean()) ** shocks.horizon, simulated_eight_year=unmet.any(axis=0).mean())


def frontier(par, shocks, targets=(0.10, 0.05, 0.02)):
    shares = sorted({0.0, 0.037, 0.08, par["other_supply"], 0.20, 0.286, 0.35, 0.433})
    rows = []
    for share in shares:
        case = {**par, "other_supply": share}
        results = [(reserve, simulate((reserve, 0.0, 0.0), case, shocks)) for reserve in GRID_R]
        row = {"other_supply": round(share, 3)}
        for target in targets:
            feasible = [(r, o) for r, o in results if o["shortage_prob"] <= target]
            best = min(feasible, key=lambda x: x[1]["mean_cost"]) if feasible else None
            row[f"reserve_{int(target * 100)}pct"] = best[0] if best else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def exclusion_test(series, par, cal, year=2024, targets=TARGETS):
    kept = series.log_ratio.values[(series.year != year).values]
    shocks = Shocks({**cal, "log_ratio": kept}, PATHS, HORIZON, SEED)
    rows = []
    for target in targets:
        best = cheapest(target, par, shocks)
        rows.append(dict(target=target, reserve_without_year=best[0][0] if best else np.nan,
                         mean_cost=best[1]["mean_cost"] if best else np.nan,
                         shortage_prob=best[1]["shortage_prob"] if best else np.nan))
    no_reserve = simulate((0.0, 0.0, 0.0), par, shocks)["shortage_prob"]
    return pd.DataFrame(rows), no_reserve


def replay(policy, series, par):
    stock = np.array([float(series.carry.iloc[0])])
    rows = []
    for _, y in series.iterrows():
        out = step(stock, np.array([y.cfs]), np.array([y.cfs]), y.req, y.cap, policy, par)
        stock = out["stock"]
        rows.append(dict(year=int(y.year), model_bought=out["bought"][0], actual_bought=y.bought,
                         model_end_stock=stock[0], imports=out["imports"][0], unmet=out["unmet"][0]))
    return pd.DataFrame(rows)


def run():
    pd.set_option("display.width", 230)
    params = load_parameters()
    series = load_series()
    par = build_case(params)
    cal = calibrate(series)
    shocks = Shocks(cal, PATHS, HORIZON, SEED)

    policies = {
        "Fixed 300k": (3e5, 0.0, cal["drawdown"]),
        "Fixed 500k": (5e5, 0.0, cal["drawdown"]),
        "Fixed 1.0m": (1e6, 0.0, cal["drawdown"]),
        "FRA-like": (5e5, cal["price_support"], cal["drawdown"]),
    }
    comparison = pd.DataFrame([dict(policy=name, reserve=p[0], **simulate(p, par, shocks)) for name, p in policies.items()])

    curve_rows = []
    for target in TARGETS:
        best = cheapest(target, par, shocks)
        curve_rows.append(dict(target=target, reserve=best[0][0], **best[1]) if best else dict(target=target, reserve=np.nan))
    curve = pd.DataFrame(curve_rows)
    curve["smallest_feasible_reserve"] = [smallest_feasible(t, par, shocks) for t in TARGETS]

    cases = [("base", "base", False, 1.0), ("cheap parameters", "cheap", False, 1.0), ("costly parameters", "costly", False, 1.0),
             ("import cap 1.5m t", "base", True, 1.0), ("holding cost x0.5", "base", False, 0.5), ("holding cost x2", "base", False, 2.0)]
    sensitivity_rows = []
    for label, case, large, scale in cases:
        best = cheapest(0.05, build_case(params, case, large, scale), shocks)
        sensitivity_rows.append(dict(setting=label, reserve=best[0][0] if best else np.nan, mean_cost=best[1]["mean_cost"] if best else np.nan))
    for label, share in (("other supply low", params["other_supply"][0]), ("other supply high", params["other_supply"][2])):
        best = cheapest(0.05, {**par, "other_supply": share}, shocks)
        sensitivity_rows.append(dict(setting=label, reserve=best[0][0] if best else np.nan, mean_cost=best[1]["mean_cost"] if best else np.nan))
    sensitivity = pd.DataFrame(sensitivity_rows)

    reserve_frontier = frontier(par, shocks)
    drawdown_table = drawdown_sensitivity(par, cal, shocks)
    recovery_table = recovery_sensitivity(par, cal, shocks)
    clustering = pd.DataFrame([dict(reserve=r, **shortage_clustering(r, par, shocks)) for r in (250000, 1850000)])
    exclusion, no_reserve_without = exclusion_test(series, par, cal)
    exclusion.insert(1, "reserve_full_record", curve["reserve"].values)
    full_no_reserve = simulate((0.0, 0.0, 0.0), par, shocks)["shortage_prob"]
    chosen = cheapest(0.05, par, shocks)
    history = replay(chosen[0], series, par) if chosen else pd.DataFrame()

    print("Other supply share (low, base, high):", tuple(round(v, 3) for v in params["other_supply"]))
    print(f"Price support share {cal['price_support']:.2f}, drawdown share {cal['drawdown']:.2f}")
    print(f"Costs are in tonnes at floor price; multiply by {FLOOR_PRICE_PER_TONNE:,} for kwacha")
    print("\nPolicies\n", comparison.round(3).to_string(index=False))
    print("\nCheapest policy by reliability target\n", curve.round(3).to_string(index=False))
    print("\nSensitivity at a 5% target\n", sensitivity.round(3).to_string(index=False))
    print("\nReserve needed by target and other supply (blank = not reachable up to 2.5 million t)\n", reserve_frontier.to_string(index=False))
    print("\nSensitivity: reserve needed with and without the 2023/24 drought in the harvest record\n", exclusion.round(3).to_string(index=False))
    print(f"Shortage probability with no reserve: {full_no_reserve:.3f} (full record), {no_reserve_without:.3f} (without 2023/24)")
    print("\nFRA-like policy under different drawdown shares\n", drawdown_table.round(3).to_string(index=False))
    print("\nFRA-like policy when drawn-down stock earns less than the sale price\n", recovery_table.round(3).to_string(index=False))
    print("\nClustering of shortages (independent harvests, carried-over stocks)\n", clustering.round(3).to_string(index=False))
    print(f"Seasons with production above requirement (basis of the price support share): {cal['surplus_years']}")
    print("\nReplay\n", history.round(0).to_string(index=False))

    with pd.ExcelWriter(RESULTS) as writer:
        comparison.to_excel(writer, sheet_name="Policy comparison", index=False)
        curve.to_excel(writer, sheet_name="Cost vs reliability", index=False)
        sensitivity.to_excel(writer, sheet_name="Sensitivity", index=False)
        reserve_frontier.to_excel(writer, sheet_name="Frontier", index=False)
        exclusion.to_excel(writer, sheet_name="Exclusion test", index=False)
        drawdown_table.to_excel(writer, sheet_name="Drawdown sensitivity", index=False)
        recovery_table.to_excel(writer, sheet_name="Recovery sensitivity", index=False)
        clustering.to_excel(writer, sheet_name="Clustering", index=False)
        history.to_excel(writer, sheet_name="Replay", index=False)


if __name__ == "__main__":
    run()
