
import sqlite3
import pandas as pd
import plotly.express as px
from google import genai
from dotenv import load_dotenv
import os

# Load Gemini API key
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(project_folder, ".env"))

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# Connect to database in read-only mode
database_path = os.path.join(project_folder, "students.db")

connection = sqlite3.connect(
    f"file:{database_path}?mode=ro",
    uri=True
)

# Enable query-only mode
connection.execute("PRAGMA query_only = ON")

# Get database structure
cursor = connection.cursor()
cursor.execute("PRAGMA table_info(students)")
schema = cursor.fetchall()

# SQL authorizer
def sql_authorizer(action, arg1, arg2, database, trigger):

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE
    }

    if action in allowed_actions:
        return sqlite3.SQLITE_OK

    return sqlite3.SQLITE_DENY


connection.set_authorizer(sql_authorizer)

# Ask user a question
question = input("Ask your data question: ")

# Generate SQL
prompt = f"""
You are an expert SQLite assistant.

Table: students
Columns: id, name, department, marks, semester

Question: {question}

Generate one valid SQLite SELECT query.
Return only SQL without markdown.
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

sql_query = response.text.strip()
sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

# Automatic SQL correction
max_attempts = 3
df = None

for attempt in range(max_attempts):

    print(f"\nAttempt {attempt + 1}")
    print("Generated SQL:")
    print(sql_query)

    normalized_sql = sql_query.strip().rstrip(";").strip()

    if not normalized_sql.lower().startswith("select"):
        print("Only SELECT queries are allowed.")
        break

    try:
        cursor.execute("EXPLAIN QUERY PLAN " + normalized_sql)

        df = pd.read_sql_query(normalized_sql, connection)

        print("\nQuery Result:")
        print(df)

        print("\nSQL executed successfully!")
        break

    except sqlite3.Error as error:

        print("\nSQL Error:", error)

        if attempt == max_attempts - 1:
            print("Maximum attempts reached.")
            break

        correction_prompt = f"""
You are an expert SQLite assistant.

Table: students
Columns: id, name, department, marks, semester

Original question: {question}
Incorrect SQL: {sql_query}
Error message: {error}

Correct the SQL query.

Return only one valid SQLite SELECT query.
Do not use markdown.
"""

        correction_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=correction_prompt
        )

        sql_query = correction_response.text.strip()
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()


# Create charts using Plotly
if df is not None and not df.empty:

    print("\nAvailable columns:", list(df.columns))

    if "department" in df.columns and "marks" in df.columns:

        if "name" in df.columns:
            fig = px.bar(
                df,
                x="name",
                y="marks",
                color="department",
                title="Student-wise Marks"
            )
        else:
            fig = px.bar(
                df,
                x="department",
                y="marks",
                title="Marks by Department"
            )

        fig.show()

    elif "department" in df.columns:

        fig = px.bar(
            df,
            x="department",
            title="Student Department Analysis"
        )

        fig.show()

    else:
        print("No suitable columns found for a chart.")

connection.close()
