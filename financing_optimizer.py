#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Оптимизатор структуры финансирования инвестиционного проекта
=============================================================
Курсовая работа: «Методика оптимального финансирования инвестиционного проекта».

Программа отвечает на вопрос «где брать деньги»: по исходным данным (JSON-файл)
находит, сколько привлечь из каждого источника, чтобы капитал обошёлся дешевле
всего и при этом проект мог обслуживать долг.

Что считает
-----------
1. СТАТИЧЕСКАЯ модель (формулы 1.6–1.10 курсовой):
   минимизирует стоимость капитала (WACC) при ограничениях на лимиты источников,
   долю собственного капитала и долю долга. График платежей НЕ учитывается.
2. МНОГОПЕРИОДНАЯ модель (формулы 1.11–1.13):
   максимизирует NPV для собственника при тех же ограничениях, а также при условии
   DSCR >= норматив в КАЖДОМ году и минимальных объёмах выпуска (булевы переменные).
3. Сравнение с типовыми (эталонными) структурами и сценарный анализ.
4. Показатели эффективности проекта (NPV, IRR, PI, дисконтированный срок окупаемости),
   пороги устойчивости (допустимое падение выручки, рост ставок) и влияние смягчения
   лимитов и требований к структуре капитала на стоимость капитала.

Запуск
------
    python financing_optimizer.py data_example.json
    python financing_optimizer.py data_example.json --plot --xlsx result.xlsx
    python financing_optimizer.py my_data.json --no-scenarios --no-sensitivity

Нужны: Python 3.9+, numpy, scipy (>=1.9). Необязательно: matplotlib (--plot),
openpyxl (--xlsx).

Единицы измерения: деньги — в млн BYN (или в любых одинаковых единицах),
ставки — в долях (0.14 = 14 %).

Формат входного файла см. data_example.json:
  project              — параметры проекта и требования кредиторов
  operations           — допущения для расчёта денежного потока (ИЛИ вместо него
                         список "cfads" с готовым денежным потоком по годам)
  sources              — источники финансирования
  reference_structures — (необязательно) структуры для сравнения
  scenarios            — (необязательно) сценарии для анализа чувствительности

Виды источников (kind):
  own_equity       собственные средства (цена = требуемая доходность "cost")
  external_equity  внешний инвестор: платит дивиденды "cost" ежегодно, выкуп в конце
  debt             кредит / лизинг / облигации: "rate", "term", "grace", "repayment"
                   (equal_principal | annuity | bullet), "fee" — разовые расходы,
                   "market": true — ставка меняется в сценарии "rate_shift"
"""

import argparse
import copy
import json
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

EQUITY_KINDS = ("own_equity", "external_equity")


# ----------------------------------------------------------------------------
# 1. Подготовка данных: графики платежей и стоимость источников
# ----------------------------------------------------------------------------
def repayment_schedule(rate, term, grace, repayment):
    """Платежи и проценты по годам на 1 единицу привлечённой суммы."""
    pay, interest, balance = [], [], 1.0
    n = max(term - grace, 1)
    for t in range(1, term + 1):
        i = balance * rate
        if repayment == "bullet":                      # проценты, долг — в конце
            principal = balance if t == term else 0.0
        elif repayment == "equal_principal":           # равные доли долга
            principal = 1.0 / n if t > grace else 0.0
        elif repayment == "annuity":                   # равные платежи
            if t <= grace:
                principal = 0.0
            else:
                a = rate / (1 - (1 + rate) ** -n) if rate > 0 else 1.0 / n
                principal = a - i
        else:
            raise ValueError(f"Неизвестная схема погашения: {repayment}")
        pay.append(i + principal)
        interest.append(i)
        balance -= principal
    return np.array(pay), np.array(interest)


def effective_rate(pay, fee):
    """Эффективная ставка k: сумма PV платежей = 1 - fee (формула 2.1)."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        pv = sum(p / (1 + mid) ** (t + 1) for t, p in enumerate(pay))
        lo, hi = (mid, hi) if pv > 1 - fee else (lo, mid)
    return lo


def build_sources(data, rate_shift=0.0, limit_overrides=None):
    """Возвращает список источников с рассчитанными платежами и стоимостью."""
    P = data["project"]
    T, tax = P["horizon"], P["tax_rate"]
    limit_overrides = limit_overrides or {}
    out = []
    for s in data["sources"]:
        src = dict(s)
        src["limit"] = limit_overrides.get(s["name"], s["limit"])
        src.setdefault("min_volume", 0.0)
        if s["kind"] == "debt":
            rate = s["rate"] + (rate_shift if s.get("market", True) else 0.0)
            pay, inte = repayment_schedule(rate, s["term"], s.get("grace", 0), s["repayment"])
            k_eff = effective_rate(pay, s.get("fee", 0.0))
            src["k"] = k_eff * (1 - tax)                      # стоимость после налога (1.2)
            if s["term"] > T:
                print(f"  ! Предупреждение: срок «{s['name']}» больше горизонта {T} лет; "
                      f"платежи после года {T} в расчёте платёжеспособности не учитываются.")
            src["pay"] = np.pad(pay, (0, max(0, T - len(pay))))[:T]
            src["int"] = np.pad(inte, (0, max(0, T - len(inte))))[:T]
        elif s["kind"] in EQUITY_KINDS:
            src["k"] = s["cost"]
        else:
            raise ValueError(f"Неизвестный вид источника: {s['kind']}")
        out.append(src)
    return out


# ----------------------------------------------------------------------------
# 2. Денежный поток проекта
# ----------------------------------------------------------------------------
def project_cashflow(data, revenue_mult=1.0):
    """Возвращает (CFADS по годам, остаточная стоимость в конце горизонта)."""
    P = data["project"]
    T, tax, I = P["horizon"], P["tax_rate"], P["investment"]
    if "operations" not in data:                           # готовый поток из файла
        cf = np.array(data["cfads"], dtype=float) * revenue_mult
        return cf, float(data.get("salvage_value", 0.0))
    o = data["operations"]
    wc = o["working_capital"]
    dep = (I - wc) / o["depreciation_years"]
    ramp = list(o["ramp"]) + [o["ramp"][-1]] * max(0, T - len(o["ramp"]))
    cf = []
    for t in range(1, T + 1):
        revenue = (o["head_count"] * o["yield_per_head"] * o["commercial_share"] / 1e6
                   * o["price"] * ramp[t - 1] * (1 + o["other_revenue_share"]) * revenue_mult)
        fixed = o["fixed_costs"] * (o.get("first_year_fixed_factor", 1.0) if t == 1 else 1.0)
        ebitda = revenue - revenue * o["variable_cost_share"] - fixed
        cf.append(ebitda - max(ebitda - dep, 0.0) * tax)   # CFADS = EBITDA - налог
    salvage = wc + (I - wc) * o["salvage_share"]
    return np.array(cf), salvage


# ----------------------------------------------------------------------------
# 3. Оценка заданной структуры
# ----------------------------------------------------------------------------
def evaluate(x, sources, cf, salvage, P):
    x = np.asarray(x, dtype=float)
    T, I, tax, kE = P["horizon"], P["investment"], P["tax_rate"], P["owner_discount_rate"]
    wacc = sum(s["k"] * xi for s, xi in zip(sources, x)) / I
    flows = cf.copy()
    flows[-1] += salvage
    npv_proj = -I + sum(f / (1 + wacc) ** (t + 1) for t, f in enumerate(flows))
    ds = np.zeros(T)
    owner = flows.copy()
    outlay = 0.0
    for s, xi in zip(sources, x):
        if s["kind"] == "debt":
            ds += xi * s["pay"]
            owner -= xi * (s["pay"] - tax * s["int"])      # платежи за вычетом налоговой экономии
        elif s["kind"] == "external_equity":
            div = np.full(T, s["cost"]); div[-1] += 1.0    # дивиденды + выкуп по номиналу
            owner -= xi * div
        else:
            outlay += xi
    disc = np.array([(1 + kE) ** -(t + 1) for t in range(T)])
    npv_owner = float(owner @ disc) - outlay
    dscr = np.where(ds > 1e-9, cf / np.where(ds > 1e-9, ds, 1), np.nan)
    return {"x": x, "wacc": wacc, "npv_project": npv_proj, "npv_owner": npv_owner,
            "ds": ds, "dscr": dscr, "min_dscr": float(np.nanmin(dscr)) if np.isfinite(dscr).any() else float("inf")}


# ----------------------------------------------------------------------------
# 4. Оптимизация (линейное и смешанно-целочисленное программирование)
# ----------------------------------------------------------------------------
def optimize(sources, cf, salvage, P, mode):
    """mode = 'static' (мин. WACC) или 'multi' (макс. NPV собственника + DSCR)."""
    n = len(sources)
    T, I, kE = P["horizon"], P["investment"], P["owner_discount_rate"]
    tax = P["tax_rate"]
    alpha, beta, dscr_min = P["min_equity_share"], P["max_debt_share"], P["min_dscr"]
    binaries = [j for j, s in enumerate(sources) if s["min_volume"] > 0] if mode == "multi" else []
    nv = n + len(binaries)

    # --- целевая функция (приводим к минимизации)
    c = np.zeros(nv)
    disc = np.array([(1 + kE) ** -(t + 1) for t in range(T)])
    for j, s in enumerate(sources):
        if mode == "static":
            c[j] = s["k"]
        elif s["kind"] == "debt":
            c[j] = float(disc @ (s["pay"] - tax * s["int"]))
        elif s["kind"] == "external_equity":
            div = np.full(T, s["cost"]); div[-1] += 1.0
            c[j] = float(disc @ div)
        else:
            c[j] = 1.0

    rows, lb, ub = [], [], []

    def add(row, lo, hi):
        rows.append(row); lb.append(lo); ub.append(hi)

    add(np.r_[np.ones(n), np.zeros(nv - n)], I, I)                                   # покрыть потребность
    eq_row = np.zeros(nv); debt_row = np.zeros(nv)
    for j, s in enumerate(sources):
        (eq_row if s["kind"] in EQUITY_KINDS else debt_row)[j] = 1.0
    add(eq_row, alpha * I, np.inf)                                                   # доля собственного капитала
    add(debt_row, 0, beta * I)                                                       # доля долга
    for b, j in enumerate(binaries):                                                 # min <= x <= limit при y=1
        r1 = np.zeros(nv); r1[j] = 1; r1[n + b] = -sources[j]["min_volume"]; add(r1, 0, np.inf)
        r2 = np.zeros(nv); r2[j] = 1; r2[n + b] = -sources[j]["limit"]; add(r2, -np.inf, 0)
    if mode == "multi":                                                              # DSCR в каждом году
        for t in range(T):
            row = np.zeros(nv)
            for j, s in enumerate(sources):
                if s["kind"] == "debt":
                    row[j] = s["pay"][t]
            add(row, 0, cf[t] / dscr_min)

    upper = np.r_[[s["limit"] for s in sources], np.ones(len(binaries))]
    integrality = np.r_[np.zeros(n), np.ones(len(binaries))]
    res = milp(c, constraints=LinearConstraint(np.array(rows), lb, ub),
               integrality=integrality, bounds=Bounds(np.zeros(nv), upper))
    if not res.success:
        return None
    x = np.clip(res.x[:n], 0, None)
    return evaluate(x, sources, cf, salvage, P)


# ----------------------------------------------------------------------------
# 4а. Показатели эффективности проекта и анализ устойчивости
# ----------------------------------------------------------------------------
def project_metrics(cf, salvage, P, base_rate, check_rates):
    """NPV, IRR, PI и дисконтированный срок окупаемости проекта (формула 1.1)."""
    I = P["investment"]
    flows = cf.copy()
    flows[-1] += salvage

    def npv(r):
        return -I + sum(f / (1 + r) ** (t + 1) for t, f in enumerate(flows))

    irr = None
    if npv(0.0) > 0 and npv(5.0) < 0:
        lo, hi = 0.0, 5.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if npv(mid) > 0 else (lo, mid)
        irr = lo
    dpp, cum = None, -I
    for t, f in enumerate(flows, 1):
        d = f / (1 + base_rate) ** t
        if cum + d >= 0:
            dpp = t - 1 + (-cum) / d
            break
        cum += d
    pi = (npv(base_rate) + I) / I
    return {"base_rate": base_rate, "npv": npv(base_rate), "irr": irr, "pi": pi, "dpp": dpp,
            "npv_at": {r: npv(r) for r in check_rates}}


def revenue_thresholds(data, sources, P, lo=0.5, tol=1e-3):
    """На сколько % может упасть выручка: (а) пока существует допустимая структура;
    (б) пока NPV для собственника неотрицательна. None — условие не выполнено уже в базе."""
    def solve(m):
        cf, salv = project_cashflow(data, m)
        return optimize(sources, cf, salv, P, "multi")

    def threshold(ok):
        if not ok(solve(1.0)):
            return None
        if ok(solve(lo)):
            return (1 - lo) * 100                      # устойчиво даже при падении на (1-lo)
        a, b = lo, 1.0
        while b - a > tol:
            mid = (a + b) / 2
            a, b = (a, mid) if ok(solve(mid)) else (mid, b)
        return (1 - b) * 100

    feasible = threshold(lambda r: r is not None)
    owner_ok = threshold(lambda r: r is not None and r["npv_owner"] >= 0)
    return feasible, owner_ok


def rate_stability(data, P, base, max_shift=0.15, step=0.01):
    """До какого роста рыночных ставок (в п. п.) состав структуры не меняется."""
    last = 0.0
    shift = step
    while shift <= max_shift + 1e-9:
        srcs = build_sources(data, shift)
        cf, salv = project_cashflow(data)
        sol = optimize(srcs, cf, salv, P, "multi")
        if sol is None or not np.allclose(sol["x"], base["x"], atol=0.05):
            return last * 100, True                    # True — структура изменилась
        last = shift
        shift += step
    return last * 100, False                           # не менялась до max_shift


def marginal_effects(sources, cf, salvage, P, base, step=1.0):
    """Как изменится WACC (статическая модель), если расширить лимит упёршегося
    в предел источника или смягчить требования к структуре капитала на step."""
    out = []
    for j, s in enumerate(sources):
        if base["x"][j] >= s["limit"] - 1e-6:
            alt = copy.deepcopy(sources)
            alt[j]["limit"] += step
            sol = optimize(alt, cf, salvage, P, "static")
            out.append((f"лимит «{s['name']}» +{fmt(step, 1)}", (sol["wacc"] - base["wacc"]) * 100,
                        sol["wacc"] * 100))
    I = P["investment"]
    P2 = dict(P)
    P2["min_equity_share"] = max(P["min_equity_share"] - step / I, 0.0)
    P2["max_debt_share"] = P["max_debt_share"] + step / I
    sol = optimize(sources, cf, salvage, P2, "static")
    out.append((f"смягчение требований к структуре капитала на {fmt(step, 1)}",
                (sol["wacc"] - base["wacc"]) * 100, sol["wacc"] * 100))
    return out


# ----------------------------------------------------------------------------
# 5. Вывод результатов
# ----------------------------------------------------------------------------
def fmt(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


def structure_text(names, x):
    parts = [f"{n} {fmt(v, 1)}" for n, v in zip(names, x) if v > 0.005]
    return "; ".join(parts) if parts else "—"


def print_solution(title, sol, sources, I):
    print(f"\n{title}")
    print("-" * len(title))
    if sol is None:
        print("  Допустимого решения нет: при заданных лимитах и требованиях проект профинансировать нельзя.")
        return
    w = max(len(s["name"]) for s in sources) + 2
    for s, xi in zip(sources, sol["x"]):
        if xi > 0.005:
            print(f"  {s['name']:<{w}} {fmt(xi):>7}   ({fmt(xi / I * 100, 1):>5} % потребности; стоимость {fmt(s['k'] * 100)} %)")
    print(f"  {'Итого':<{w}} {fmt(sol['x'].sum()):>7}")
    print(f"  WACC (средневзвешенная стоимость капитала): {fmt(sol['wacc'] * 100)} %")
    print(f"  NPV проекта при ставке WACC:                {fmt(sol['npv_project'])}")
    print(f"  NPV для собственника:                       {fmt(sol['npv_owner'])}")
    flag = "" if sol["min_dscr"] >= PROJECT_MIN_DSCR - 1e-6 else "   <-- НАРУШАЕТ норматив!"
    print(f"  Минимальный DSCR: {fmt(sol['min_dscr'])} (норматив {fmt(PROJECT_MIN_DSCR)}){flag}")
    print("  DSCR по годам: " + ", ".join("—" if np.isnan(d) else fmt(d) for d in sol["dscr"]))


def print_scenarios(rows):
    print("\nСЦЕНАРНЫЙ АНАЛИЗ (многопериодная модель)")
    print("-" * 40)
    for name, sol, names in rows:
        if sol is None:
            print(f"  {name}: допустимого решения нет")
        else:
            print(f"  {name}: {structure_text(names, sol['x'])} | WACC {fmt(sol['wacc'] * 100)} % | "
                  f"NPV собственника {fmt(sol['npv_owner'])} | мин. DSCR {fmt(sol['min_dscr'])}")


def save_xlsx(path, results, scenario_rows, names, years, extra_rows=None):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        print("  openpyxl не установлен — Excel-файл не создан (pip install openpyxl)")
        return
    wb = Workbook()
    ws = wb.active; ws.title = "Структура"
    ws.append(["Источник"] + [t for t, _ in results])
    for j, n in enumerate(names):
        ws.append([n] + [None if s is None else round(float(s["x"][j]), 3) for _, s in results])
    for label, key, nd in (("WACC, %", "wacc", 4), ("NPV проекта при WACC", "npv_project", 3),
                           ("NPV собственника", "npv_owner", 3), ("Мин. DSCR", "min_dscr", 3)):
        ws.append([label] + [None if s is None else round(float(s[key] * (100 if key == "wacc" else 1)), nd) for _, s in results])
    ws2 = wb.create_sheet("DSCR по годам")
    ws2.append(["Год"] + [t for t, s in results if s is not None])
    for t in range(years):
        ws2.append([t + 1] + [None if np.isnan(s["dscr"][t]) else round(float(s["dscr"][t]), 3)
                              for _, s in results if s is not None])
    ws3 = wb.create_sheet("Сценарии")
    ws3.append(["Сценарий", "Структура", "WACC, %", "NPV собственника", "Мин. DSCR"])
    for name, sol, nm in scenario_rows:
        if sol is None:
            ws3.append([name, "допустимого решения нет"])
        else:
            ws3.append([name, structure_text(nm, sol["x"]), round(sol["wacc"] * 100, 3),
                        round(sol["npv_owner"], 3), round(sol["min_dscr"], 3)])
    if extra_rows:
        ws4 = wb.create_sheet("Показатели и пороги")
        ws4.append(["Показатель", "Значение"])
        for label, value in extra_rows:
            ws4.append([label, value])
    for sheet in wb.worksheets:
        for cell in sheet[1]:
            cell.font = Font(bold=True)
        sheet.column_dimensions["A"].width = 38
        if sheet.title == "Сценарии":
            sheet.column_dimensions["B"].width = 70
        if sheet.title == "Показатели и пороги":
            sheet.column_dimensions["B"].width = 20
    wb.save(path)
    print(f"  Excel сохранён: {path}")


def save_plot(path, static, multi, dscr_min):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib не установлен — график не создан (pip install matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.3), dpi=200)
    years = None
    if static is not None:
        years = np.arange(1, len(static["dscr"]) + 1)
        ax.plot(years, static["dscr"], "s--", color="#444", ms=4, lw=1.3, label="Статическая модель")
    if multi is not None:
        years = np.arange(1, len(multi["dscr"]) + 1)
        ax.plot(years, multi["dscr"], "o-", color="k", ms=4, lw=1.6, label="Многопериодная модель")
    ax.axhline(dscr_min, color="#777", ls=":", lw=1.2)
    ax.set_xlabel("Год эксплуатации"); ax.set_ylabel("DSCR")
    if years is not None:
        ax.set_xticks(years)
    ax.grid(axis="y", color="#ddd", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path)
    print(f"  График сохранён: {path}")


# ----------------------------------------------------------------------------
# 6. Главная функция
# ----------------------------------------------------------------------------
PROJECT_MIN_DSCR = 1.2


def main():
    global PROJECT_MIN_DSCR
    ap = argparse.ArgumentParser(description="Оптимизация структуры финансирования инвестиционного проекта")
    ap.add_argument("data", nargs="?", default="data_example.json", help="JSON-файл с исходными данными")
    ap.add_argument("--xlsx", metavar="FILE", help="сохранить результаты в Excel")
    ap.add_argument("--plot", nargs="?", const="dscr.png", metavar="FILE", help="сохранить график DSCR (png)")
    ap.add_argument("--no-scenarios", action="store_true", help="не считать сценарии")
    ap.add_argument("--no-sensitivity", action="store_true", help="не считать пороги устойчивости (быстрее)")
    args = ap.parse_args()

    try:
        with open(args.data, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"Не удалось прочитать {args.data}: {e}")

    P = data["project"]
    PROJECT_MIN_DSCR = P["min_dscr"]
    I = P["investment"]
    sources = build_sources(data)
    names = [s["name"] for s in sources]
    cf, salvage = project_cashflow(data)

    print("=" * 78)
    print(f"ПРОЕКТ: {P.get('name', 'без названия')}")
    print(f"Потребность в инвестициях: {fmt(I)}; горизонт: {P['horizon']} лет; "
          f"налог на прибыль: {fmt(P['tax_rate'] * 100, 0)} %")
    print(f"Требования: собственный капитал ≥ {fmt(P['min_equity_share'] * 100, 0)} %, "
          f"долг ≤ {fmt(P['max_debt_share'] * 100, 0)} %, DSCR ≥ {fmt(P['min_dscr'])}")
    print("CFADS по годам: " + ", ".join(fmt(v) for v in cf) + f"; остаточная стоимость: {fmt(salvage)}")
    print("=" * 78)
    base_rate = P.get("preliminary_discount_rate", 0.10)
    check_rates = P.get("npv_check_rates", [0.08, 0.12])
    pm = project_metrics(cf, salvage, P, base_rate, check_rates)
    extra_rows = [(f"NPV проекта при ставке {fmt(base_rate * 100, 1)} %", round(pm["npv"], 3)),
                  ("IRR, %", None if pm["irr"] is None else round(pm["irr"] * 100, 3)),
                  ("Индекс рентабельности PI", round(pm["pi"], 3)),
                  ("Дисконтированный срок окупаемости, лет", None if pm["dpp"] is None else round(pm["dpp"], 2))]
    print("\nЭФФЕКТИВНОСТЬ ПРОЕКТА (до выбора структуры финансирования)")
    print(f"  NPV при ставке {fmt(base_rate * 100, 1)} %: {fmt(pm['npv'])}")
    print(f"  IRR: {'—' if pm['irr'] is None else fmt(pm['irr'] * 100) + ' %'}")
    print(f"  Индекс рентабельности PI: {fmt(pm['pi'])}")
    print(f"  Дисконтированный срок окупаемости: {'не окупается' if pm['dpp'] is None else fmt(pm['dpp'], 1) + ' года'}")
    for r_, v_ in pm["npv_at"].items():
        print(f"  NPV при ставке {fmt(r_ * 100, 1)} %: {fmt(v_)}")
        extra_rows.append((f"NPV проекта при ставке {fmt(r_ * 100, 1)} %", round(v_, 3)))
    print("\nСТОИМОСТЬ ИСТОЧНИКОВ (после налога)")
    for s in sources:
        lim = f"лимит {fmt(s['limit'], 1)}" + (f", мин. выпуск {fmt(s['min_volume'], 1)}" if s["min_volume"] else "")
        print(f"  {s['name']:<28} {fmt(s['k'] * 100):>6} %   ({lim})")

    static = optimize(sources, cf, salvage, P, "static")
    multi = optimize(sources, cf, salvage, P, "multi")
    print_solution("1. СТАТИЧЕСКАЯ МОДЕЛЬ — минимум стоимости капитала (график платежей не учитывается)",
                   static, sources, I)
    print_solution("2. МНОГОПЕРИОДНАЯ МОДЕЛЬ — максимум NPV собственника при DSCR в каждом году", multi, sources, I)

    results = [("Статическая модель", static), ("Многопериодная модель", multi)]
    for title, struct in data.get("reference_structures", {}).items():
        x = [struct.get(n, 0.0) for n in names]
        results.append((title, evaluate(x, sources, cf, salvage, P)))
        print_solution(f"3. ЭТАЛОН ДЛЯ СРАВНЕНИЯ — {title}", results[-1][1], sources, I)

    if static is not None and multi is not None:
        print(f"\nЦена платёжеспособности: WACC {fmt(static['wacc'] * 100)} % -> {fmt(multi['wacc'] * 100)} %, "
              f"мин. DSCR {fmt(static['min_dscr'])} -> {fmt(multi['min_dscr'])}.")

    scenario_rows = []
    if data.get("scenarios") and not args.no_scenarios:
        scenario_rows.append(("Базовый", multi, names))
        for sc in data["scenarios"]:
            srcs = build_sources(data, sc.get("rate_shift", 0.0), sc.get("limit_overrides"))
            cf_s, salv_s = project_cashflow(data, sc.get("revenue_mult", 1.0))
            scenario_rows.append((sc["name"], optimize(srcs, cf_s, salv_s, P, "multi"), names))
        print_scenarios(scenario_rows)

    if multi is not None and not args.no_sensitivity:
        print("\nУСТОЙЧИВОСТЬ РЕШЕНИЯ (многопериодная модель)")
        print("-" * 44)
        f_drop, o_drop = revenue_thresholds(data, sources, P)
        fmtp = lambda v: "не выполняется уже в базовом варианте" if v is None else f"не более {fmt(v, 1)} %"
        print(f"  Допустимая структура финансирования существует при падении выручки: {fmtp(f_drop)}")
        print(f"  NPV для собственника остаётся неотрицательной при падении выручки:   {fmtp(o_drop)}")
        extra_rows += [("Допустимое падение выручки (структура существует), %", None if f_drop is None else round(f_drop, 1)),
                       ("Допустимое падение выручки (NPV собственника ≥ 0), %", None if o_drop is None else round(o_drop, 1))]
        stable, changed = rate_stability(data, P, multi)
        if changed:
            print(f"  Состав структуры не меняется при росте рыночных ставок до +{fmt(stable, 0)} п. п.")
        else:
            print(f"  Состав структуры не меняется при росте рыночных ставок как минимум до +{fmt(stable, 0)} п. п.")
        extra_rows.append(("Структура не меняется при росте рыночных ставок до, п. п.", round(stable, 1)))
    if static is not None and not args.no_sensitivity:
        print("\nВЛИЯНИЕ ОГРАНИЧЕНИЙ НА СТОИМОСТЬ КАПИТАЛА (статическая модель)")
        print("-" * 62)
        for label, dw, w_new in marginal_effects(sources, cf, salvage, P, static):
            print(f"  {label}: WACC {fmt(static['wacc'] * 100)} % -> {fmt(w_new)} % ({fmt(dw)} п. п.)")
            extra_rows.append((f"WACC при {label}, %", round(w_new, 3)))

    print("\n" + "=" * 78)
    if multi is not None:
        print("ИТОГ: где брать деньги (рекомендуемая структура):")
        for s, xi in zip(sources, multi["x"]):
            if xi > 0.005:
                print(f"   • {s['name']}: {fmt(xi, 1)}  ({fmt(xi / I * 100, 0)} %)")
    else:
        print("ИТОГ: при заданных данных допустимой структуры финансирования нет — "
              "расширьте лимиты источников или смягчите требования кредиторов.")
    print("=" * 78)

    if args.xlsx:
        save_xlsx(args.xlsx, results, scenario_rows, names, P["horizon"], extra_rows)
    if args.plot:
        save_plot(args.plot, static, multi, P["min_dscr"])


if __name__ == "__main__":
    main()
