import json, sqlite3, urllib.request
from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st
from agents import analysis_graph, cleaning_graph

st.set_page_config(page_title="datatoinsights.ai | Dataset Doctor", page_icon="🩺", layout="wide")
ss = st.session_state

def db():
    con = sqlite3.connect("history.db")
    con.execute("CREATE TABLE IF NOT EXISTS runs(time TEXT, file TEXT, rows INT, score_before REAL, score_after REAL)")
    return con

def need(key, msg):
    if key not in ss:
        st.info(msg)
        st.stop()

def ask_ollama(prompt):
    body = json.dumps({"model": "llama3.2", "prompt": prompt, "stream": False}).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["response"]

st.sidebar.title("🩺 Dataset Doctor")
st.sidebar.caption("datatoinsights.ai")
page = st.sidebar.radio("Go to", ["Dashboard", "Upload Dataset", "Dataset Analysis", "AI Agent Control Center",
                                  "Cleaning Preview", "Validation Results", "Download Center"])
st.title(page)

if page == "Dashboard":
    con = db()
    h = pd.read_sql("SELECT * FROM runs", con)
    con.close()
    a, b, c = st.columns(3)
    a.metric("Datasets cleaned", len(h))
    b.metric("Average score before", f"{h.score_before.mean():.1f}" if len(h) else "-")
    c.metric("Average score after", f"{h.score_after.mean():.1f}" if len(h) else "-")
    if len(h):
        st.plotly_chart(px.bar(h, x="time", y=["score_before", "score_after"], barmode="group", hover_data=["file"]))
        st.dataframe(h, hide_index=True)
    else:
        st.info("No history yet. Start with Upload Dataset.")

elif page == "Upload Dataset":
    f = st.file_uploader("Choose a CSV file", type="csv")
    if f and ss.get("file_id") != f.file_id:
        try:
            try:
                raw = pd.read_csv(f)
            except UnicodeDecodeError:
                f.seek(0)
                raw = pd.read_csv(f, encoding="latin-1")
            if raw.empty:
                raise ValueError("The file has no data rows.")
            with st.spinner("Agents are analysing your data..."):
                result = analysis_graph.invoke({"raw": raw, "log": []})
            for k in ("result", "explain"):
                ss.pop(k, None)
            ss.analysis, ss.name, ss.file_id = result, f.name, f.file_id
        except Exception as e:
            st.error(f"Could not read this file: {e}")
    if "analysis" in ss:
        st.success(f"{ss.name} analysed. Open Dataset Analysis.")
        st.dataframe(ss.analysis["raw"].head(50))

elif page == "Dataset Analysis":
    need("analysis", "Upload a dataset first.")
    s = ss.analysis
    raw, std = s["raw"], s["std"]
    st.dataframe(pd.DataFrame({"Type": std.dtypes.astype(str), "Missing": std.isna().sum(),
                               "Unique": std.nunique()}))
    miss = std.isna().sum()
    if miss.sum():
        st.plotly_chart(px.bar(x=miss.index, y=miss.values, labels={"x": "Column", "y": "Missing values"}))
    if s["info"]["flagged"]:
        with st.expander("Unusual rows found by Isolation Forest (for review only)"):
            st.dataframe(raw.loc[s["info"]["flagged"]])
    st.subheader("Cleaning plan")
    if not s["plan"]:
        st.success("No problems found. You can still approve to validate the file.")
    st.caption("Tick the actions you approve. Outlier capping is off until you choose it.")
    plan = pd.DataFrame(s["plan"], columns=["apply", "column", "issue", "count", "action"])
    edited = st.data_editor(plan, hide_index=True, disabled=["column", "issue", "count"],
        column_config={"action": st.column_config.SelectboxColumn(options=[
            "standardise format", "remove duplicates", "cap to limits", "fill median", "fill mode", "drop rows"])})
    if st.button("Approve and clean", type="primary"):
        allowed = {"Missing values": ["fill median", "fill mode", "drop rows"]}
        rows = edited.to_dict("records")
        for row, original in zip(rows, s["plan"]):
            if row["action"] not in allowed.get(row["issue"], [original["action"]]):
                row["action"] = original["action"]  # block actions that don't fit the problem
        res = cleaning_graph.invoke({**s, "plan": rows, "log": []})
        res["log"] = s["log"] + res["log"]
        ss.result = res
        con = db()
        with con:
            con.execute("INSERT INTO runs VALUES(?,?,?,?,?)",
                        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ss.name, len(raw),
                         res["before"]["Quality score"], res["after"]["Quality score"]))
        con.close()
        st.success("Cleaning complete. Open Cleaning Preview.")

elif page == "AI Agent Control Center":
    need("analysis", "Upload a dataset to see the agents run.")
    s = ss.get("result", ss.analysis)
    st.write("Orchestrator (LangGraph) ran these agents in order:")
    st.dataframe(pd.DataFrame(s["log"]), hide_index=True)
    if st.button("Explain with local AI (optional, needs Ollama)"):
        try:
            with st.spinner("Thinking..."):
                ss.explain = ask_ollama("Explain these data cleaning findings in simple English: "
                                        + json.dumps(s["plan"]))
        except Exception:
            st.warning("Ollama is not running. The rest of the app works without it.")
    if "explain" in ss:
        st.write(ss.explain)

elif page == "Cleaning Preview":
    need("result", "Approve a cleaning plan in Dataset Analysis first.")
    a, b = st.columns(2)
    for col, label, key in ((a, "Original", "raw"), (b, "Cleaned", "clean")):
        col.subheader(f"{label} ({len(ss.result[key])} rows)")
        col.dataframe(ss.result[key].head(200))

elif page == "Validation Results":
    need("result", "Approve a cleaning plan in Dataset Analysis first.")
    before, after = ss.result["before"], ss.result["after"]
    st.metric("Quality score", after["Quality score"],
              round(after["Quality score"] - before["Quality score"], 1))
    table = pd.DataFrame({"Before": before, "After": after})
    st.dataframe(table)
    st.plotly_chart(px.bar(table.drop(["Rows", "Quality score"]), barmode="group"))
    st.write(ss.result["log"][-2]["Decision"])

else:
    need("result", "Approve a cleaning plan in Dataset Analysis first.")
    st.download_button("Download cleaned CSV", ss.result["clean"].to_csv(index=False), "cleaned_" + ss.name, "text/csv")
    st.download_button("Download quality report", ss.result["report"], "quality_report.txt")
    st.text(ss.result["report"])
