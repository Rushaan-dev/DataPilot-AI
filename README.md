# Chat with Your CSV – AI Data Analyst

An educational AI-powered data analysis application. Upload a CSV or .xlsx Excel file, ask questions in natural language, and receive calculated results, interactive charts, a readable Pandas code preview, and an explanation.

## Features

- CSV and Excel upload
- Built-in fictional retail dataset for demonstration
- Automatic schema, missing-value, duplicate, and numeric profiling
- Gemini-powered natural-language analysis
- Local demo mode for common requests without an API key
- Validated analysis plans and allowlisted Pandas operations
- Filtering, sorting, top-N, value counts, aggregation, descriptive statistics, missing-value and duplicate checks, correlation, and charts
- Interactive Plotly visualizations
- View the validated plan and equivalent Pandas code
- Download analysis results as CSV
- Conversation history and short follow-up context for the current Streamlit session
- Unit tests for the validation and analysis engine

## Requirements

- Python 3.11 or newer (the project is configured for Python 3.14.3; Streamlit and pandas publish Python 3.14-compatible releases)
- Internet access to install Python packages
- A Gemini API key for flexible AI-powered questions (optional for local demo mode)

## Windows installation

1. Extract the ZIP file.
2. Open the project folder.
3. Double-click `setup_windows.bat`.
4. Add your Gemini API key to `.env` (or enter it in the app sidebar).
5. Double-click `run_windows.bat`.
6. Open `http://localhost:8501` if the browser does not open automatically.

Manual installation:

```powershell
python --version
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

## macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Gemini API setup

1. Visit https://aistudio.google.com/apikey
2. Create an API key.
3. Open `.env` and set:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-4-hydrogen
```

4. Restart the app, or paste the key into the sidebar.

The app sends only the dataset schema (column names, data types, missing counts, unique counts, and row count) plus the user's question and a short summary of the last few chat turns to Gemini. It does not send the uploaded dataset rows or full file. The user must explicitly enable the sharing checkbox before Gemini is called.

## Example questions

- What is the average sales by region?
- Show the top 10 products by profit.
- Count the number of orders in each category.
- Show the distribution of sales.
- Calculate correlations between numeric columns.
- Give me descriptive statistics for Sales and Profit.
- Show rows where Region is North.
- Plot Sales against Quantity as a scatter chart.

The Gemini Interactions API returns a structured analysis plan. The application validates the plan against the uploaded columns and an allowlist of operations before running local Pandas code. The displayed Pandas snippet is a readable equivalent for transparency; arbitrary model-generated Python is never executed.

## Tests

After installation:

```bash
python -m pytest -q
```

## Project structure

```text
chat_with_csv_ai/
├── app.py
├── check_environment.py
├── core/
│   ├── profiler.py
│   ├── planner.py
│   ├── security.py
│   ├── engine.py
│   ├── charts.py
│   ├── code_preview.py
│   └── sample_data.py
├── tests/
│   ├── test_security.py
│   └── test_engine.py
├── data/
│   └── sample_sales_data.csv
├── .streamlit/
│   └── config.toml
├── .env.example
├── requirements.txt
├── setup_windows.bat
├── run_windows.bat
├── run_mac_linux.sh
└── START_HERE_WINDOWS.txt
```

## Important limitations

- This is a student/educational prototype, not a production multi-user service.
- Large files may use substantial RAM. The app currently limits uploads to 100 MB.
- The local demo planner supports a limited set of common requests, including missing-value and duplicate checks. Gemini is needed for flexible natural-language interpretation.
- Model explanations are not proof of causal reasoning or clinical validity.
- Do not upload confidential or regulated data unless you have permission and have reviewed the applicable data-handling requirements.
- The application does not modify the original uploaded file.
