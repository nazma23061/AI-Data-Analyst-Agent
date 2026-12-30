
import sqlite3
import pandas as pd
from google import genai
from dotenv import load_dotenv
import os
import re


# ==================================================
# 1. GEMINI CONFIGURATION
# ==================================================

PROJECT_FOLDER = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(PROJECT_FOLDER, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# ==================================================
# 2. SQL AUTHORIZER
# ==================================================

def create_sql_authorizer(allowed_tables):

    allowed_functions = {
        "avg", "count", "max", "min", "sum",
        "total", "lower", "upper", "length",
        "round", "abs", "coalesce", "ifnull",
        "nullif", "substr", "trim", "ltrim",
        "rtrim", "replace", "instr"
    }

    def sql_authorizer(action, arg1, arg2, database, trigger):

        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK

        if action == sqlite3.SQLITE_READ:
            if arg1 in allowed_tables:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:
            function_name = (arg2 or "").lower()

            if function_name in allowed_functions:
                return sqlite3.SQLITE_OK

            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_RECURSIVE:
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    return sql_authorizer


# ==================================================
# 3. CLEAN SQL RESPONSE
# ==================================================

def clean_sql(response):

    sql = response.text or ""

    sql = re.sub(
        r"```(?:sql)?",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = sql.replace("```", "").strip()

    sql = sql.rstrip().removesuffix(";").strip()

    return sql


# ==================================================
# 4. GENERATE AND EXECUTE SQL
# ==================================================

def generate_and_execute(question, connection, table_schemas):

    cursor = connection.cursor()

    schema_description = "\n".join(
        f"Table: {table}\nColumns: {columns}"
        for table, columns in table_schemas.items()
    )

    prompt = f"""
You are an expert AI Data Analyst.

Convert the user's natural language question
into one valid SQLite SELECT query.

DATABASE SCHEMA:
{schema_description}

USER QUESTION:
{question}

RULES:
1. Generate exactly one SELECT query.
2. Use only available tables and columns.
3. Use valid SQLite syntax.
4. Use COUNT() for counting records.
5. Use AVG() for average calculations.
6. Use MAX() for highest values.
7. Use MIN() for lowest values.
8. Use GROUP BY for grouped calculations.
9. Use JOIN only when necessary.
10. For highest or lowest marks, return student
    name and marks when available.
11. Never use INSERT, UPDATE, DELETE, DROP,
    ALTER, CREATE, ATTACH or PRAGMA.
12. Never generate multiple SQL statements.
13. Return SQL only without markdown.
"""

    max_attempts = 3
    sql_query = ""
    error_message = ""

    for attempt in range(max_attempts):

        try:

            if attempt == 0:

                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt
                )

            else:

                correction_prompt = f"""
Correct the SQLite query.

QUESTION:
{question}

PREVIOUS SQL:
{sql_query}

ERROR:
{error_message}

AVAILABLE SCHEMA:
{schema_description}

Generate exactly one valid SELECT query.
Use only available columns and tables.
Return SQL only without markdown.
"""

                response = client.models.generate_content(
                    model=MODEL,
                    contents=correction_prompt
                )

            sql_query = clean_sql(response)

            print(f"Attempt {attempt + 1}: {sql_query}")

            if not sql_query:
                error_message = "Empty SQL response."
                continue

            if not re.match(
                r"^SELECT\b",
                sql_query,
                flags=re.IGNORECASE
            ):
                error_message = "Only SELECT queries are allowed."
                continue

            if ";" in sql_query:
                error_message = "Multiple SQL statements are not allowed."
                continue

            cursor.execute(
                "EXPLAIN QUERY PLAN " + sql_query
            )

            df = pd.read_sql_query(
                sql_query,
                connection
            )

            return sql_query, df, None

        except (sqlite3.Error, pd.errors.DatabaseError) as error:
            error_message = str(error)

        except Exception as error:
            error_message = str(error)

    return (
        sql_query,
        None,
        f"SQL generation failed after {max_attempts} attempts. "
        f"Last error: {error_message}"
    )


# ==================================================
# 5. AI-GENERATED DATA INSIGHTS
# ==================================================

def generate_data_insights(question, df):

    try:

        if df is None:
            return "No query results are available to analyze."

        if df.empty:
            return (
                "The query completed successfully, "
                "but no matching records were found."
            )

        # Convert results into JSON for Gemini
        result_data = df.head(30).to_json(
            orient="records",
            force_ascii=False
        )

        columns = list(df.columns)

        prompt = f"""
You are an expert AI Data Analyst.

Analyze the SQL query results and explain them
in simple English.

USER QUESTION:
{question}

RESULT COLUMNS:
{columns}

NUMBER OF RESULT ROWS:
{len(df)}

QUERY RESULTS (up to 30 rows):
{result_data}

INSTRUCTIONS:

1. Directly answer the user's question.
2. Highlight important numbers and findings.
3. Mention patterns or comparisons when relevant.
4. Explain the results in simple English.
5. Do not invent information.
6. Do not claim trends that the data does not establish.
7. If the result contains grouped counts, explain
   which group has the highest or lowest count.
8. Keep the explanation concise and readable.
9. Use short bullet points where useful.
10. Mention if the displayed results contain only
    the first 30 rows.

Return only the data insights.
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        insight = (response.text or "").strip()

        if not insight:
            return "AI could not generate insights for these results."

        return insight

    except Exception as error:

        print("Insight generation error:", error)

        return (
            "The SQL query was successful, but AI insights "
            "could not be generated. Please try again."
        )


# ==================================================
# 6. SQLITE DATABASE AGENT
# ==================================================

def ask_agent(question):

    database_path = os.path.join(
        PROJECT_FOLDER,
        "students.db"
    )

    connection = None

    try:

        connection = sqlite3.connect(
            f"file:{database_path}?mode=ro",
            uri=True
        )

        connection.execute("PRAGMA query_only = ON")

        cursor = connection.cursor()

        table_schemas = {}

        for table in ["students", "courses"]:

            cursor.execute(
                f"PRAGMA table_info({table})"
            )

            columns = cursor.fetchall()

            if columns:

                table_schemas[table] = [
                    column[1]
                    for column in columns
                ]

        if not table_schemas:
            return None, None, "No database tables found."

        connection.set_authorizer(
            create_sql_authorizer(
                set(table_schemas)
            )
        )

        return generate_and_execute(
            question,
            connection,
            table_schemas
        )

    except Exception as error:
        return None, None, str(error)

    finally:

        if connection is not None:
            connection.close()


# ==================================================
# 7. CSV DATA ANALYST AGENT
# ==================================================

def ask_csv_agent(question, uploaded_df):

    connection = None

    try:

        if uploaded_df is None:
            return None, None, "Please upload a CSV file first."

        if uploaded_df.empty:
            return None, None, "Uploaded CSV file is empty."

        if not uploaded_df.columns.is_unique:

            return (
                None,
                None,
                "CSV contains duplicate column names. "
                "Please rename them before uploading."
            )

        connection = sqlite3.connect(":memory:")

        uploaded_df.to_sql(
            "uploaded_data",
            connection,
            index=False,
            if_exists="replace"
        )

        connection.execute("PRAGMA query_only = ON")

        cursor = connection.cursor()

        cursor.execute(
            "PRAGMA table_info(uploaded_data)"
        )

        schema = cursor.fetchall()

        columns = [
            column[1]
            for column in schema
        ]

        if not columns:
            return None, None, "Unable to read CSV columns."

        table_schemas = {
            "uploaded_data": columns
        }

        connection.set_authorizer(
            create_sql_authorizer(
                {"uploaded_data"}
            )
        )

        return generate_and_execute(
            question,
            connection,
            table_schemas
        )

    except Exception as error:
        return None, None, str(error)

    finally:

        if connection is not None:
            connection.close()
