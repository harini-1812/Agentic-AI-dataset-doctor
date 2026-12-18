"""Seven agents. LangGraph is the orchestrator that runs them in order."""
import operator, re
from typing import Annotated, TypedDict
import numpy as np
import pandas as pd
from langgraph.graph import StateGraph, START, END
from sklearn.ensemble import IsolationForest

class State(TypedDict, total=False):
    raw: pd.DataFrame      # uploaded data
    std: pd.DataFrame      # standardised copy used for analysis
    plan: list             # proposed (then approved) actions
    info: dict
    clean: pd.DataFrame
    before: dict
    after: dict
    report: str
    log: Annotated[list, operator.add]

def note(agent, msg):
    return [{"Agent": agent, "Decision": msg}]

def step(column, issue, count, action, apply=True):
    return dict(apply=apply, column=column, issue=issue, count=int(count), action=action)

def parse_date(v):
    if pd.isna(v):
        return pd.NaT
    year_first = re.match(r"\d{4}", str(v))
    return pd.to_datetime(v, dayfirst=not year_first, errors="coerce")

def fix_format(name, s):
    """Trim spaces, convert number/date text, unify letter case, remove impossible values."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if not pd.api.types.is_numeric_dtype(s):
        t = s.map(lambda v: v.strip() if isinstance(v, str) else v).astype(object)
        t = t.mask(t.astype(str).str.lower().isin(["", "na", "n/a", "null", "none", "?", "-"]), np.nan)
        present = t.dropna().astype(str)
        if present.empty:
            return t
        if "date" in name.lower():
            return pd.to_datetime(t.map(parse_date))
        num = pd.to_numeric(t.astype(str).str.replace(",", ""), errors="coerce")
        leading_zero = present.str.match(r"0\d").any()  # keep IDs / phone numbers as text
        if not leading_zero and num.notna().sum() >= 0.8 * len(present):
            s = num
        else:
            if present.str.lower().nunique() < present.nunique():
                t = t.map(lambda v: v.title() if isinstance(v, str) else v)
            return t
    if any(k in name.lower() for k in ("age", "salary", "price", "quantity", "marks")):
        s = s.mask(s < 0)  # negative values are impossible here
    return s

def numeric_cols(df):
    return [c for c in df.select_dtypes("number").columns
            if df[c].nunique() > 5 and not re.search(r"(^|_)id$", c.lower())]

def limits(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

def format_changes(df, col):
    fixed = fix_format(col, df[col])
    both_empty = df[col].isna() & fixed.isna()
    return int(((df[col].astype(str) != fixed.astype(str)) & ~both_empty).sum())

def quality(df, bounds):
    missing = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    fmt = sum(format_changes(df, c) for c in df.columns)
    out = sum(int(((df[c] < lo) | (df[c] > hi)).sum()) for c, (lo, hi) in bounds.items()
              if pd.api.types.is_numeric_dtype(df[c]))
    cell_score = max(0, 1 - (missing + fmt) / max(df.size, 1))
    score = 100 * cell_score * (1 - dups / max(len(df), 1))
    return {"Rows": len(df), "Missing cells": missing, "Duplicate rows": dups,
            "Format errors": fmt, "Outliers": out, "Quality score": round(score, 1)}

# ---------- analysis agents ----------
def profiling_agent(state):
    raw = state["raw"]
    std, plan = raw.copy(), []
    for c in raw.columns:
        std[c] = fix_format(c, raw[c])
        n = format_changes(raw, c)
        if n:
            plan.append(step(c, "Inconsistent or invalid format", n, "standardise format"))
    return {"std": std, "plan": plan,
            "log": note("Profiling", f"{len(raw)} rows, {raw.shape[1]} columns, {len(plan)} columns need format fixes")}

def missing_agent(state):
    df, plan = state["std"], []
    for c in df.columns:
        n = df[c].isna().sum()
        if n:
            action = "fill median" if pd.api.types.is_numeric_dtype(df[c]) else "fill mode"
            mostly_empty = n > len(df) / 2
            plan.append(step(c, "Missing values", n, action, not mostly_empty))
    return {"plan": state["plan"] + plan,
            "log": note("Missing Value", f"{int(df.isna().sum().sum())} missing cells in {len(plan)} columns")}

def duplicate_agent(state):
    n = int(state["std"].duplicated().sum())
    plan = [step("(all columns)", "Duplicate rows", n, "remove duplicates")] if n else []
    return {"plan": state["plan"] + plan, "log": note("Duplicate Detection", f"{n} duplicate rows found")}

def anomaly_agent(state):
    df, plan = state["std"], []
    cols = numeric_cols(df)
    for c in cols:
        lo, hi = limits(df[c])
        n = ((df[c] < lo) | (df[c] > hi)).sum()
        if n:  # not ticked by default: unusual is not always wrong
            plan.append(step(c, f"Outliers outside {lo:.1f} to {hi:.1f}", n, "cap to limits", False))
    flagged = []
    if cols and len(df) >= 10:
        X = df[cols].fillna(df[cols].median()).fillna(0)
        pred = IsolationForest(contamination=0.05, random_state=42).fit_predict(X)
        flagged = df.index[pred == -1].tolist()
    return {"plan": state["plan"] + plan, "info": {"flagged": flagged},
            "log": note("Anomaly Detection", f"{len(plan)} columns with outliers; Isolation Forest flagged {len(flagged)} rows for review")}

# ---------- cleaning agents ----------
def cleaning_agent(state):
    df, plan = state["raw"].copy(), [p for p in state["plan"] if p["apply"]]
    order = ["standardise format", "remove duplicates", "cap to limits", "fill median", "fill mode", "drop rows"]
    for p in sorted(plan, key=lambda p: order.index(p["action"])):
        c, a = p["column"], p["action"]
        if a == "remove duplicates":
            df = df.drop_duplicates()
        elif c not in df.columns:
            continue
        elif a == "standardise format":
            df[c] = fix_format(c, df[c])
        elif a == "drop rows":
            df = df.dropna(subset=[c])
        elif a == "cap to limits":
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].clip(*limits(state["std"][c]))
        elif a == "fill median" and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
        elif not df[c].mode().empty:
            df[c] = df[c].fillna(df[c].mode()[0])
    return {"clean": df, "log": note("Data Cleaning", f"Applied {len(plan)} approved actions")}

def validation_agent(state):
    bounds = {c: limits(state["std"][c]) for c in numeric_cols(state["std"])}
    before, after = quality(state["raw"], bounds), quality(state["clean"], bounds)
    ok = not (after["Missing cells"] or after["Duplicate rows"] or after["Format errors"])
    return {"before": before, "after": after,
            "log": note("Validation", "PASS" if ok else "REVIEW: some issues remain")}

def report_agent(state):
    lines = ["DATASET QUALITY REPORT", "", "Metric: before -> after"]
    lines += [f"- {k}: {v} -> {state['after'][k]}" for k, v in state["before"].items()]
    lines += ["", "Approved actions:"]
    lines += [f"- {p['column']}: {p['issue']} ({p['count']}) -> {p['action']}" for p in state["plan"] if p["apply"]]
    lines += ["", "Score covers missing cells, format errors and duplicates. Outliers are listed separately."]
    return {"report": "\n".join(lines), "log": note("Report", "Quality report generated")}

def build(*nodes):
    g = StateGraph(State)
    prev = START
    for fn in nodes:
        g.add_node(fn.__name__, fn)
        g.add_edge(prev, fn.__name__)
        prev = fn.__name__
    g.add_edge(prev, END)
    return g.compile()

analysis_graph = build(profiling_agent, missing_agent, duplicate_agent, anomaly_agent)
cleaning_graph = build(cleaning_agent, validation_agent, report_agent)
