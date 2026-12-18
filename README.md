# Agentic AI Dataset Doctor (datatoinsights.ai)

## Run on Windows (VS Code)
1. Install Python 3.12 (tick "Add Python to PATH").
2. Unzip, then in VS Code: File > Open Folder > dataset_doctor.
3. Terminal > New Terminal, and run one line at a time:

       python -m venv venv
       venv\Scripts\python -m pip install -r requirements.txt
       venv\Scripts\python -m streamlit run app.py

4. Upload sample_data.csv, approve the plan, then explore each page.

Optional: install Ollama and run `ollama pull llama3.2`.

## How it works
- agents.py: seven agents. Two LangGraph graphs: analysis (4 agents), then, after your approval, cleaning, validation and report.
- app.py: the seven screens and the SQLite history.

## For your viva
- The agents are mostly rule-based Python (plus Isolation Forest). The LLM only explains findings.
- Why approval? An outlier can be a real value.
- Why median? Extreme values affect it less than the mean.
- Limits: CSV only, fixed rules, sequential workflow, day-first dates assumed.
