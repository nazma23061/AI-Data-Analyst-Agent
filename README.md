# 🤖 AI Data Analyst Agent

An AI-powered Data Analyst Agent that allows users to analyze datasets using natural language. Built with Python, Streamlit, Gemini AI, Pandas, SQLite, and Plotly.

🚀 **Live Demo:** [AI Data Analyst Agent](https://ai-data-analyst-agent-nazma.streamlit.app/)

💻 **GitHub Repository:** [AI-Data-Analyst-Agent](https://github.com/nazma23061/AI-Data-Analyst-Agent)

## 🚀 Features

- **Dataset Upload:** Upload CSV and Excel files.
- **Automated Data Profiling:** Explore dataset structure, data types, statistics, and quality.
- **Data Cleaning Studio:** Detect and handle missing values and duplicate records.
- **Data Validation:** Identify invalid marks, attendance values, and duplicate student IDs.
- **Anomaly Detection:** Detect unusual numeric values using the IQR method.
- **Interactive Analytics Dashboard:** Visualize student performance using interactive charts and filters.
- **AI-Powered SQL Agent:** Ask questions in natural language and generate SQL queries using Gemini AI.
- **AI Academic Recommendations:** Generate insights to support academic analysis.
- **Student Risk Assessment:** Identify students who may need academic support using rule-based thresholds.
- **PDF Reports:** Generate downloadable analytics reports.
- **Data Export Center:** Export original, cleaned, and filtered datasets.
- **AI Chat History:** Review previous questions and query results during a session.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application framework |
| Google Gemini AI | AI-powered natural language processing and SQL generation |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| SQLite | Database management and SQL queries |
| Plotly | Interactive data visualization |
| ReportLab | PDF report generation |

## 📂 Project Structure

```text
AI-Data-Analyst-Agent/
│
├── app.py
├── database.py
├── requirements.txt
├── .gitignore
│
└── src/
    ├── agent.py
    ├── database.py
    ├── test_gemini.py
    └── text_to_sql.py
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nazma23061/AI-Data-Analyst-Agent.git
```

### 2. Navigate to the project folder

```bash
cd AI-Data-Analyst-Agent
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the Gemini API key

Create a `.env` file in the project root directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API key private. Never upload the `.env` file to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

## 📊 Sample Use Cases

Users can ask natural-language questions such as:

- Which students have marks below 75?
- What is the average marks by department?
- Show the top 5 students.
- Analyze student attendance and performance.

## 🔐 Security

- API keys are stored separately from source code.
- Sensitive environment files and local database files are excluded using `.gitignore`.
- AI-generated SQL is intended for data analysis and should be reviewed appropriately.

## 🎯 Project Objective

The goal of this project is to simplify data analysis by allowing users to interact with datasets using natural language instead of writing SQL queries manually.

It combines AI-powered query generation, data processing, visualization, and reporting in a single interactive application.

## 👩‍💻 Author

**Nazma Shaik**

Computer Science Undergraduate | Aspiring Data Scientist

- GitHub: [nazma23061](https://github.com/nazma23061)

---

*AI-generated insights may require human verification before making decisions.*
## 📸 Application Screenshots

### Dashboard
![AI Data Analyst Agent Dashboard](screenshots/image.png)
