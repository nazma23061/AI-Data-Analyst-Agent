import streamlit as st
import sys
import os
import hashlib
import plotly.express as px
import pandas as pd

from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from agent import (
    ask_agent,
    ask_csv_agent,
    generate_data_insights
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="📊",
    layout="wide"
)

st.title("🤖 AI Data Analyst Agent")

st.write(
    "Ask questions about your data using natural language. "
    "Gemini generates SQL queries, analyzes results, "
    "and explains important findings."
)


# ==================================================
# 2. EXCEL EXPORT FUNCTION
# ==================================================

def convert_to_excel(df):

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(
            writer,
            index=False,
            sheet_name="Results"
        )

    return output.getvalue()


# ==================================================
# 3. DATA CLEANING FUNCTION
# ==================================================

def clean_dataset(df):

    cleaned_df = df.copy()

    original_rows = len(cleaned_df)
    duplicate_count = int(cleaned_df.duplicated().sum())

    cleaned_df = cleaned_df.drop_duplicates().copy()

    missing_before = int(cleaned_df.isnull().sum().sum())

    for column in cleaned_df.columns:

        if cleaned_df[column].isnull().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(cleaned_df[column]):

            median_value = cleaned_df[column].median()

            if pd.notna(median_value):
                cleaned_df[column] = cleaned_df[column].fillna(
                    median_value
                )

        else:

            mode_values = cleaned_df[column].mode(dropna=True)

            if not mode_values.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    mode_values.iloc[0]
                )

    missing_after = int(cleaned_df.isnull().sum().sum())

    return (
        cleaned_df,
        original_rows,
        duplicate_count,
        missing_before,
        missing_after
    )


# ==================================================
# 3B. DATA VALIDATION
# ==================================================

def validate_dataset(df):

    issues = []
    normalized_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    def add_issue(mask, column, issue_type, description):
        if mask is None:
            return

        matching_rows = df.index[mask.fillna(False)].tolist()

        for row_index in matching_rows:
            issues.append({
                "Row Number": int(df.index.get_loc(row_index)) + 2,
                "Column": str(column),
                "Issue": issue_type,
                "Details": description
            })

    # Required identity fields, when present.
    for required_column in ["student_id", "name"]:

        actual_column = normalized_columns.get(required_column)

        if actual_column is not None:

            missing_mask = df[actual_column].isna() | (
                df[actual_column].astype(str).str.strip() == ""
            )

            add_issue(
                missing_mask,
                actual_column,
                "Missing required value",
                f"{required_column.replace('_', ' ').title()} is empty."
            )

    # Duplicate student IDs, when a student ID column exists.
    student_id_column = normalized_columns.get("student_id")

    if student_id_column is not None:

        ids = df[student_id_column]

        duplicate_mask = ids.notna() & ids.astype(str).duplicated(
            keep=False
        )

        add_issue(
            duplicate_mask,
            student_id_column,
            "Duplicate student ID",
            "This student ID appears more than once."
        )

    # Common academic numeric fields and their valid ranges.
    numeric_rules = {
        "marks": (0, 100),
        "attendance": (0, 100)
    }

    for column_name, (minimum, maximum) in numeric_rules.items():

        actual_column = normalized_columns.get(column_name)

        if actual_column is None:
            continue

        converted = pd.to_numeric(
            df[actual_column],
            errors="coerce"
        )

        non_empty = df[actual_column].notna() & (
            df[actual_column].astype(str).str.strip() != ""
        )

        invalid_numeric = non_empty & converted.isna()

        add_issue(
            invalid_numeric,
            actual_column,
            "Invalid numeric value",
            f"{column_name.title()} must contain a number."
        )

        out_of_range = converted.notna() & (
            (converted < minimum) | (converted > maximum)
        )

        add_issue(
            out_of_range,
            actual_column,
            "Value out of range",
            f"{column_name.title()} must be between {minimum} and {maximum}."
        )

    issue_columns = [
        "Row Number",
        "Column",
        "Issue",
        "Details"
    ]

    issues_df = pd.DataFrame(
        issues,
        columns=issue_columns
    )

    return issues_df


# ==================================================
# 3C. ANOMALY DETECTION
# ==================================================

def detect_anomalies(df):
    """Find statistical outliers in numeric columns using the IQR rule."""

    anomalies = []

    for column in df.select_dtypes(include=["number"]).columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        valid_values = values.dropna()

        # Avoid unstable outlier checks on very small samples.
        if len(valid_values) < 4:
            continue

        q1 = valid_values.quantile(0.25)
        q3 = valid_values.quantile(0.75)

        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            continue

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outlier_mask = values.notna() & (
            (values < lower_bound) |
            (values > upper_bound)
        )

        for row_position in range(len(df)):

            if bool(outlier_mask.iloc[row_position]):

                anomalies.append({
                    "Row Number": row_position + 2,
                    "Column": str(column),
                    "Value": values.iloc[row_position],
                    "Lower Expected Bound": round(
                        float(lower_bound), 2
                    ),
                    "Upper Expected Bound": round(
                        float(upper_bound), 2
                    ),
                    "Detection Method": (
                        "IQR (1.5 × interquartile range)"
                    )
                })

    return pd.DataFrame(
        anomalies,
        columns=[
            "Row Number",
            "Column",
            "Value",
            "Lower Expected Bound",
            "Upper Expected Bound",
            "Detection Method"
        ]
    )

# ==================================================
# 4. ACADEMIC PERFORMANCE ANALYSIS
# ==================================================

def build_academic_analysis(df):

    data = df.copy()

    for column in ["marks", "attendance"]:

        if column in data.columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    findings = []
    warnings = []

    # Department performance

    if "department" in data.columns and "marks" in data.columns:

        department_summary = (
            data.dropna(subset=["department", "marks"])
            .groupby("department")["marks"]
            .mean()
            .reset_index()
            .sort_values("marks", ascending=False)
        )

        if not department_summary.empty:

            for _, row in department_summary.iterrows():

                findings.append({
                    "Category": "Department Performance",
                    "Finding": str(row["department"]),
                    "Details": (
                        f"Average marks: {row['marks']:.2f}"
                    )
                })

            top_department = department_summary.iloc[0]

            findings.append({
                "Category": "Top-performing Department",
                "Finding": str(top_department["department"]),
                "Details": (
                    f"Highest average marks: "
                    f"{top_department['marks']:.2f}"
                )
            })

    # Students with low marks

    if "marks" in data.columns:

        low_marks = data[data["marks"] < 40]

        findings.append({
            "Category": "Academic Support",
            "Finding": "Students with marks below 40",
            "Details": f"{len(low_marks)} student(s) identified."
        })

        for _, student in low_marks.iterrows():

            student_name = (
                str(student["name"])
                if "name" in data.columns
                else str(student.get("student_id", "Unknown"))
            )

            warnings.append({
                "Student": student_name,
                "Warning": "Low Marks",
                "Marks": student["marks"],
                "Attendance": student.get("attendance", None)
            })

    # Students with low attendance

    if "attendance" in data.columns:

        low_attendance = data[data["attendance"] < 75]

        findings.append({
            "Category": "Attendance",
            "Finding": "Students with attendance below 75%",
            "Details": f"{len(low_attendance)} student(s) identified."
        })

        for _, student in low_attendance.iterrows():

            student_name = (
                str(student["name"])
                if "name" in data.columns
                else str(student.get("student_id", "Unknown"))
            )

            warnings.append({
                "Student": student_name,
                "Warning": "Low Attendance",
                "Marks": student.get("marks", None),
                "Attendance": student["attendance"]
            })

    # Overall average marks

    if "marks" in data.columns:

        average_marks = data["marks"].mean()

        if pd.notna(average_marks):

            findings.append({
                "Category": "Overall Performance",
                "Finding": "Average Marks",
                "Details": f"{average_marks:.2f}"
            })

    # Overall attendance

    if "attendance" in data.columns:

        average_attendance = data["attendance"].mean()

        if pd.notna(average_attendance):

            findings.append({
                "Category": "Overall Attendance",
                "Finding": "Average Attendance",
                "Details": f"{average_attendance:.2f}%"
            })

    findings_df = pd.DataFrame(
        findings,
        columns=["Category", "Finding", "Details"]
    )

    warnings_df = pd.DataFrame(
        warnings,
        columns=["Student", "Warning", "Marks", "Attendance"]
    )

    return findings_df, warnings_df


# ==================================================
# 5. PDF ANALYTICS REPORT FUNCTION
# ==================================================

def create_dashboard_pdf(
    df,
    dataset_name,
    department_filter="All",
    course_filter="All"
):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph(
            "AI DATA ANALYST - ANALYTICS REPORT",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            f"<b>Dataset:</b> {dataset_name}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Generated:</b> "
            f"{datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Department Filter:</b> {department_filter}",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Course Filter:</b> {course_filter}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    # KPI metrics

    story.append(
        Paragraph(
            "1. Key Performance Indicators",
            styles["Heading2"]
        )
    )

    total_records = len(df)

    average_marks = None
    highest_marks = None
    average_attendance = None

    if "marks" in df.columns:

        numeric_marks = pd.to_numeric(
            df["marks"],
            errors="coerce"
        )

        average_marks = numeric_marks.mean()
        highest_marks = numeric_marks.max()

    if "attendance" in df.columns:

        numeric_attendance = pd.to_numeric(
            df["attendance"],
            errors="coerce"
        )

        average_attendance = numeric_attendance.mean()

    kpi_data = [
        ["Metric", "Value"],
        ["Total Records", str(total_records)],
        [
            "Average Marks",
            f"{average_marks:.2f}"
            if pd.notna(average_marks) else "N/A"
        ],
        [
            "Highest Marks",
            f"{highest_marks:.2f}"
            if pd.notna(highest_marks) else "N/A"
        ],
        [
            "Average Attendance",
            f"{average_attendance:.2f}%"
            if pd.notna(average_attendance) else "N/A"
        ]
    ]

    kpi_table = Table(
        kpi_data,
        colWidths=[250, 200]
    )

    kpi_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#1F4E78")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                8
            )
        ])
    )

    story.append(kpi_table)
    story.append(Spacer(1, 20))

    # Chart function

    def add_bar_chart(title, labels, values):

        if not labels or not values:
            return

        story.append(
            Paragraph(title, styles["Heading2"])
        )

        drawing = Drawing(460, 230)

        chart = VerticalBarChart()

        chart.x = 45
        chart.y = 45
        chart.width = 380
        chart.height = 145

        chart.data = [values]

        chart.categoryAxis.categoryNames = [
            str(label)[:18] for label in labels
        ]

        chart.categoryAxis.labels.fontSize = 7
        chart.valueAxis.labels.fontSize = 8

        chart.valueAxis.valueMin = 0

        chart.valueAxis.valueMax = (
            max(values) * 1.2 if max(values) > 0 else 1
        )

        chart.valueAxis.valueStep = max(
            1,
            round(chart.valueAxis.valueMax / 5)
        )

        chart.bars[0].fillColor = colors.HexColor("#2878B5")
        chart.barWidth = 25

        drawing.add(chart)

        story.append(drawing)
        story.append(Spacer(1, 12))

    # Department chart

    if "department" in df.columns:

        department_counts = (
            df["department"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        add_bar_chart(
            "2. Department-wise Student Distribution",
            department_counts.index.tolist(),
            department_counts.values.tolist()
        )

    # Course chart

    if "course" in df.columns:

        course_counts = (
            df["course"]
            .dropna()
            .astype(str)
            .value_counts()
        )

        add_bar_chart(
            "3. Course Distribution",
            course_counts.index.tolist(),
            course_counts.values.tolist()
        )

    # Marks distribution

    if "marks" in df.columns:

        numeric_marks = pd.to_numeric(
            df["marks"],
            errors="coerce"
        ).dropna()

        if not numeric_marks.empty:

            marks_bins = pd.cut(
                numeric_marks,
                bins=5,
                duplicates="drop"
            )

            marks_counts = (
                marks_bins.value_counts()
                .sort_index()
            )

            add_bar_chart(
                "4. Marks Distribution",
                [str(value) for value in marks_counts.index],
                marks_counts.values.tolist()
            )

    # Important findings

    story.append(
        Paragraph(
            "5. Important Findings",
            styles["Heading2"]
        )
    )

    findings = [
        f"Total records analyzed: {total_records}."
    ]

    if pd.notna(average_marks):

        findings.append(
            f"Average marks: {average_marks:.2f}."
        )

    if pd.notna(highest_marks):

        findings.append(
            f"Highest marks: {highest_marks:.2f}."
        )

    if pd.notna(average_attendance):

        findings.append(
            f"Average attendance: {average_attendance:.2f}%."
        )

    if (
        "department" in df.columns
        and not df["department"].dropna().empty
    ):

        top_department = df["department"].value_counts().idxmax()

        findings.append(
            f"Department with the most records: {top_department}."
        )

    if (
        "course" in df.columns
        and not df["course"].dropna().empty
    ):

        top_course = df["course"].value_counts().idxmax()

        findings.append(
            f"Most common course: {top_course}."
        )

    for finding in findings:

        story.append(
            Paragraph(
                f"• {finding}",
                styles["Normal"]
            )
        )

        story.append(Spacer(1, 7))

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Report generated by AI Data Analyst Agent.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# 3D. AUTOMATED DATA PROFILING
# ==================================================

def generate_data_profile(dataframe):
    """
    Build a reusable data-quality and statistical profile.
    The original dataframe is never modified.
    """

    data = dataframe.copy()

    total_rows, total_columns = data.shape
    total_cells = total_rows * total_columns
    total_missing = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())

    column_records = []

    for column in data.columns:
        series = data[column]
        missing = int(series.isna().sum())
        non_missing = series.dropna()
        unique_count = int(series.nunique(dropna=True))

        record = {
            "Column": str(column),
            "Data Type": str(series.dtype),
            "Non-Null Count": int(series.notna().sum()),
            "Missing Count": missing,
            "Missing (%)": round(
                (missing / total_rows) * 100, 2
            ) if total_rows else 0.0,
            "Unique Values": unique_count,
            "Unique (%)": round(
                (unique_count / max(len(non_missing), 1)) * 100, 2
            ) if len(non_missing) else 0.0,
            "Sample Values": ", ".join(
                non_missing.astype(str).head(3).tolist()
            )
        }

        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce").dropna()

            record.update({
                "Mean": round(float(numeric.mean()), 3)
                if not numeric.empty else None,
                "Median": round(float(numeric.median()), 3)
                if not numeric.empty else None,
                "Std Dev": round(float(numeric.std()), 3)
                if len(numeric) > 1 else None,
                "Minimum": round(float(numeric.min()), 3)
                if not numeric.empty else None,
                "Maximum": round(float(numeric.max()), 3)
                if not numeric.empty else None
            })

        else:
            mode_values = non_missing.mode(dropna=True)
            record.update({
                "Most Frequent Value": (
                    str(mode_values.iloc[0])
                    if not mode_values.empty else None
                ),
                "Most Frequent Count": (
                    int((non_missing == mode_values.iloc[0]).sum())
                    if not mode_values.empty else 0
                )
            })

        column_records.append(record)

    column_profile = pd.DataFrame(column_records)

    missing_profile = pd.DataFrame({
        "Column": [str(c) for c in data.columns],
        "Missing Count": [int(data[c].isna().sum()) for c in data.columns],
        "Missing (%)": [
            round(float(data[c].isna().mean() * 100), 2)
            if total_rows else 0.0
            for c in data.columns
        ]
    }).sort_values(
        ["Missing Count", "Column"],
        ascending=[False, True]
    )

    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        c for c in data.columns
        if c not in numeric_columns
    ]

    constant_columns = [
        str(c) for c in data.columns
        if data[c].nunique(dropna=False) <= 1
    ]

    all_missing_columns = [
        str(c) for c in data.columns
        if data[c].isna().all()
    ]

    high_cardinality_columns = []
    for column in data.columns:
        non_missing_count = int(data[column].notna().sum())
        unique_count = int(data[column].nunique(dropna=True))

        if (
            non_missing_count >= 10
            and unique_count / max(non_missing_count, 1) >= 0.90
        ):
            high_cardinality_columns.append(str(column))

    summary = {
        "Rows": total_rows,
        "Columns": total_columns,
        "Total Cells": total_cells,
        "Missing Cells": total_missing,
        "Missing (%)": round(
            (total_missing / total_cells) * 100, 2
        ) if total_cells else 0.0,
        "Duplicate Rows": duplicate_rows,
        "Duplicate Rows (%)": round(
            (duplicate_rows / total_rows) * 100, 2
        ) if total_rows else 0.0,
        "Numeric Columns": len(numeric_columns),
        "Categorical / Other Columns": len(categorical_columns),
        "Memory Usage (KB)": round(
            float(data.memory_usage(deep=True).sum()) / 1024, 2
        )
    }

    return {
        "summary": summary,
        "column_profile": column_profile,
        "missing_profile": missing_profile,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "constant_columns": constant_columns,
        "all_missing_columns": all_missing_columns,
        "high_cardinality_columns": high_cardinality_columns
    }


def convert_profile_to_excel(profile):
    """Export the profiling summary and column-level details to Excel."""

    output = BytesIO()

    summary_df = pd.DataFrame(
        list(profile["summary"].items()),
        columns=["Metric", "Value"]
    )

    quality_df = pd.DataFrame({
        "Check": [
            "Constant columns",
            "Entirely empty columns",
            "High-cardinality columns"
        ],
        "Columns": [
            ", ".join(profile["constant_columns"]) or "None",
            ", ".join(profile["all_missing_columns"]) or "None",
            ", ".join(profile["high_cardinality_columns"]) or "None"
        ]
    })

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary_df.to_excel(
            writer, index=False, sheet_name="Dataset Summary"
        )
        profile["column_profile"].to_excel(
            writer, index=False, sheet_name="Column Profile"
        )
        profile["missing_profile"].to_excel(
            writer, index=False, sheet_name="Missing Values"
        )
        quality_df.to_excel(
            writer, index=False, sheet_name="Quality Checks"
        )

    return output.getvalue()



# ==================================================
# 6. SESSION STATE
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_df" not in st.session_state:
    st.session_state.uploaded_df = None

if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


# ==================================================
# 7. SIDEBAR
# ==================================================

st.sidebar.title("📊 Navigation")

st.sidebar.markdown("""
### Available Features

- CSV / Excel Upload
- Data Preview
- Automated Data Profiling
- Data Cleaning Studio
- Data Validation
- Anomaly Detection
- Analytics Dashboard
- AI SQL Assistant
- Academic Recommendations
- Student Performance Risk
- PDF Analytics Report
- CSV / Excel Export
- AI Chat History
""")

st.sidebar.divider()

st.sidebar.info(
    "AI Data Analyst Agent helps analyze datasets "
    "using Python, SQL, Pandas, Streamlit and Gemini."
)


# ==================================================
# 8. FILE UPLOAD
# ==================================================

st.header("📂 Upload Your Own Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):

            uploaded_df = pd.read_csv(uploaded_file)

        else:

            uploaded_df = pd.read_excel(uploaded_file)

        st.session_state.uploaded_df = uploaded_df.copy()

        st.session_state.uploaded_filename = uploaded_file.name

        st.session_state.cleaned_df = None

        st.success("File uploaded successfully!")

    except Exception as e:

        st.error(f"Unable to read the uploaded file: {e}")


# ==================================================
# 9. DATASET SOURCE
# ==================================================

data_source = st.radio(
    "Select Data Source",
    [
        "Uploaded Dataset",
        "SQLite Database"
    ],
    horizontal=True
)

df = None

if data_source == "Uploaded Dataset":

    if st.session_state.uploaded_df is not None:

        df = st.session_state.uploaded_df.copy()

    else:

        st.info("Please upload a CSV or Excel dataset first.")

else:

    database_path = os.path.join(
        os.path.dirname(__file__),
        "students.db"
    )

    if os.path.exists(database_path):

        import sqlite3

        try:

            connection = sqlite3.connect(
                f"file:{database_path}?mode=ro",
                uri=True
            )

            tables = pd.read_sql_query(
                """
                SELECT name
                FROM sqlite_master
                WHERE type='table'
                AND name NOT LIKE 'sqlite_%'
                """,
                connection
            )

            if not tables.empty:

                selected_table = st.selectbox(
                    "Choose database table",
                    tables["name"].tolist()
                )

                # Table names are selected from sqlite_master.
                safe_table = selected_table.replace('"', '""')

                df = pd.read_sql_query(
                    f'SELECT * FROM "{safe_table}"',
                    connection
                )

            else:

                st.warning("No tables found in the database.")

            connection.close()

        except Exception as e:

            st.error(f"Database error: {e}")

    else:

        st.warning("students.db was not found.")


# ==================================================
# 10. DATASET PREVIEW
# ==================================================

if df is not None:

    st.divider()

    st.header("📋 Uploaded Dataset Preview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", len(df))

    col2.metric("Total Columns", len(df.columns))

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.subheader("📥 Download Original Dataset")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            "Download Original CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="original_dataset.csv",
            mime="text/csv"
        )

    with col2:

        st.download_button(
            "Download Original Excel",
            data=convert_to_excel(df),
            file_name="original_dataset.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            )
        )


# ==================================================
# 10B. AUTOMATED DATA PROFILING
# ==================================================

if df is not None:

    st.divider()
    st.header("🔎 Automated Data Profiling")

    st.write(
        "Automatically inspect dataset structure, column types, "
        "missing values, duplicates, statistical summaries and "
        "potential data-quality concerns."
    )

    profile = generate_data_profile(df)
    summary = profile["summary"]

    profile_col1, profile_col2, profile_col3, profile_col4 = st.columns(4)

    profile_col1.metric("Rows", f"{summary['Rows']:,}")
    profile_col2.metric("Columns", f"{summary['Columns']:,}")
    profile_col3.metric(
        "Missing Cells",
        f"{summary['Missing Cells']:,}",
        delta=f"{summary['Missing (%)']}% of all cells",
        delta_color="inverse"
    )
    profile_col4.metric(
        "Duplicate Rows",
        f"{summary['Duplicate Rows']:,}",
        delta=f"{summary['Duplicate Rows (%)']}% of rows",
        delta_color="inverse"
    )

    profile_tab1, profile_tab2, profile_tab3, profile_tab4 = st.tabs([
        "📋 Column Overview",
        "🧩 Missing Values",
        "📊 Distributions",
        "⚠️ Quality Checks"
    ])

    with profile_tab1:
        st.subheader("Column-level profile")
        st.dataframe(
            profile["column_profile"],
            use_container_width=True,
            hide_index=True
        )

        type_col1, type_col2, type_col3 = st.columns(3)
        type_col1.metric("Numeric Columns", summary["Numeric Columns"])
        type_col2.metric(
            "Categorical / Other",
            summary["Categorical / Other Columns"]
        )
        type_col3.metric(
            "Memory Usage",
            f"{summary['Memory Usage (KB)']} KB"
        )

    with profile_tab2:
        st.subheader("Missing values by column")

        missing_view = profile["missing_profile"]
        if not missing_view.empty and missing_view["Missing Count"].sum() > 0:
            missing_nonzero = missing_view[
                missing_view["Missing Count"] > 0
            ]

            missing_chart = px.bar(
                missing_nonzero,
                x="Column",
                y="Missing Count",
                hover_data=["Missing (%)"],
                title="Missing values in each column",
                text="Missing Count"
            )
            missing_chart.update_layout(
                xaxis_title="Column",
                yaxis_title="Missing cells"
            )
            st.plotly_chart(
                missing_chart,
                use_container_width=True
            )
            st.dataframe(
                missing_nonzero,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("No missing values detected in this dataset.")

    with profile_tab3:
        st.subheader("Explore column distributions")

        numeric_columns = profile["numeric_columns"]
        categorical_columns = profile["categorical_columns"]

        if numeric_columns:
            selected_numeric = st.selectbox(
                "Choose a numeric column",
                numeric_columns,
                key="profile_numeric_column"
            )

            numeric_values = pd.to_numeric(
                df[selected_numeric],
                errors="coerce"
            ).dropna()

            if not numeric_values.empty:
                histogram = px.histogram(
                    x=numeric_values,
                    nbins=20,
                    title=f"Distribution of {selected_numeric}",
                    labels={"x": selected_numeric, "y": "Frequency"}
                )
                st.plotly_chart(
                    histogram,
                    use_container_width=True
                )

                numeric_stats = pd.DataFrame({
                    "Metric": [
                        "Count", "Mean", "Median",
                        "Standard Deviation", "Minimum", "Maximum"
                    ],
                    "Value": [
                        int(numeric_values.count()),
                        round(float(numeric_values.mean()), 3),
                        round(float(numeric_values.median()), 3),
                        round(float(numeric_values.std()), 3)
                        if len(numeric_values) > 1 else None,
                        round(float(numeric_values.min()), 3),
                        round(float(numeric_values.max()), 3)
                    ]
                })
                st.dataframe(
                    numeric_stats,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("This numeric column has no valid numeric values.")

        if categorical_columns:
            selected_category = st.selectbox(
                "Choose a categorical column",
                categorical_columns,
                key="profile_category_column"
            )

            category_counts = (
                df[selected_category]
                .fillna("(Missing)")
                .astype(str)
                .value_counts()
                .head(15)
                .rename_axis("Category")
                .reset_index(name="Count")
            )

            category_chart = px.bar(
                category_counts,
                x="Category",
                y="Count",
                title=f"Top values in {selected_category}",
                text="Count"
            )
            st.plotly_chart(
                category_chart,
                use_container_width=True
            )
            st.caption(
                "Showing up to 15 most frequent values. "
                "Missing entries are shown separately."
            )

        if not numeric_columns and not categorical_columns:
            st.info("No columns are available for distribution analysis.")

    with profile_tab4:
        st.subheader("Potential data-quality concerns")

        quality_checks = [
            {
                "Check": "Constant columns",
                "Count": len(profile["constant_columns"]),
                "Details": ", ".join(profile["constant_columns"]) or "None"
            },
            {
                "Check": "Entirely empty columns",
                "Count": len(profile["all_missing_columns"]),
                "Details": ", ".join(profile["all_missing_columns"]) or "None"
            },
            {
                "Check": "High-cardinality columns",
                "Count": len(profile["high_cardinality_columns"]),
                "Details": (
                    ", ".join(profile["high_cardinality_columns"]) or "None"
                )
            }
        ]

        st.dataframe(
            pd.DataFrame(quality_checks),
            use_container_width=True,
            hide_index=True
        )

        if summary["Missing Cells"] > 0:
            st.warning(
                "Missing values were found. Review the Missing Values tab "
                "before using the dataset for analysis."
            )
        else:
            st.success("No missing cells were detected.")

        if summary["Duplicate Rows"] > 0:
            st.warning(
                f"{summary['Duplicate Rows']} fully duplicated row(s) "
                "were detected. Review them before removing anything."
            )
        else:
            st.success("No fully duplicated rows were detected.")

        if profile["constant_columns"]:
            st.warning(
                "Constant columns contain only one distinct value. "
                "They may not add useful information to analysis."
            )

        if profile["all_missing_columns"]:
            st.error(
                "Some columns are completely empty. "
                "They need attention before analysis."
            )

        st.info(
            "These are profiling observations, not automatic data changes. "
            "Your original dataset remains unchanged."
        )

    st.download_button(
        "📥 Download Data Profiling Report (Excel)",
        data=convert_profile_to_excel(profile),
        file_name="automated_data_profiling_report.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        use_container_width=True
    )

    # ==================================================
# 11. DATA CLEANING STUDIO
# ==================================================

if df is not None:

    st.divider()

    st.header("🧹 Data Cleaning Studio")

    st.write(
        "Detect missing values and duplicate records, "
        "then clean your dataset without changing the original."
    )

    missing_count = int(df.isnull().sum().sum())

    duplicate_count = int(df.duplicated().sum())

    complete_rows = len(df) - int(df.isnull().any(axis=1).sum())

    col1, col2, col3 = st.columns(3)

    col1.metric("Missing Values", missing_count)

    col2.metric("Duplicate Rows", duplicate_count)

    col3.metric("Complete Rows", complete_rows)

    with st.expander("🔍 Missing Values by Column"):

        missing_by_column = (
            df.isnull()
            .sum()
            .reset_index()
        )

        missing_by_column.columns = [
            "Column",
            "Missing Values"
        ]

        st.dataframe(
            missing_by_column,
            use_container_width=True
        )

    with st.expander("🔍 Duplicate Records"):

        duplicate_records = df[
            df.duplicated(keep=False)
        ]

        if duplicate_records.empty:

            st.success("No duplicate records found.")

        else:

            st.dataframe(
                duplicate_records,
                use_container_width=True
            )

    st.subheader("⚙️ Clean Dataset")

    if st.button(
        "✨ Clean My Dataset",
        use_container_width=True
    ):

        (
            cleaned_df,
            original_rows,
            removed_duplicates,
            missing_before,
            missing_after
        ) = clean_dataset(df)

        st.session_state.cleaned_df = cleaned_df

        st.success("Dataset cleaning completed!")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Original Rows",
            original_rows
        )

        col2.metric(
            "Duplicates Removed",
            removed_duplicates
        )

        col3.metric(
            "Missing Before",
            missing_before
        )

        col4.metric(
            "Missing After",
            missing_after
        )

    if st.session_state.cleaned_df is not None:

        st.subheader("✅ Cleaned Dataset Preview")

        st.dataframe(
            st.session_state.cleaned_df,
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(
                "📥 Download Cleaned CSV",
                data=st.session_state.cleaned_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="cleaned_dataset.csv",
                mime="text/csv"
            )

        with col2:

            st.download_button(
                "📥 Download Cleaned Excel",
                data=convert_to_excel(
                    st.session_state.cleaned_df
                ),
                file_name="cleaned_dataset.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                )
            )


# ==================================================
# 12. DATA VALIDATION
# ==================================================

if df is not None:

    st.divider()

    st.header("✅ Data Validation")

    st.write(
        "Check the dataset for missing student details, "
        "duplicate IDs, invalid marks, and attendance values."
    )

    validation_df = validate_dataset(df)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Issues Found",
        len(validation_df)
    )

    col2.metric(
        "Rows Checked",
        len(df)
    )

    col3.metric(
        "Columns Checked",
        len(df.columns)
    )

    if validation_df.empty:

        st.success(
            "Excellent! No data validation issues found."
        )

    else:

        st.warning(
            f"{len(validation_df)} validation issue(s) found."
        )

        st.dataframe(
            validation_df,
            use_container_width=True
        )

        st.download_button(
            "📥 Download Validation Report",
            data=validation_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="data_validation_report.csv",
            mime="text/csv"
        )


# ==================================================
# 13. ANOMALY DETECTION
# ==================================================

if df is not None:

    st.divider()

    st.header("🚨 Anomaly Detection")

    st.write(
        "Identify unusual numeric values using the "
        "Interquartile Range (IQR) method."
    )

    anomaly_df = detect_anomalies(df)

    numeric_columns = len(
        df.select_dtypes(include=["number"]).columns
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Anomalies Detected",
        len(anomaly_df)
    )

    col2.metric(
        "Numeric Columns Checked",
        numeric_columns
    )

    if anomaly_df.empty:

        st.success(
            "No statistical anomalies detected."
        )

    else:

        st.warning(
            "Potential statistical outliers were identified. "
            "These values are not automatically errors."
        )

        st.dataframe(
            anomaly_df,
            use_container_width=True
        )

        st.download_button(
            "📥 Download Anomaly Report",
            data=anomaly_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="anomaly_report.csv",
            mime="text/csv"
        )
    # ==================================================
# 14. PROFESSIONAL ANALYTICS DASHBOARD
# ==================================================

if df is not None:

    st.divider()

    st.header("📊 Professional Analytics Dashboard")

    st.write(
        "Explore student performance using interactive filters, "
        "performance indicators, and visual analytics."
    )

    dashboard_df = df.copy()

    # Convert numeric columns safely
    for column in ["marks", "attendance"]:

        if column in dashboard_df.columns:

            dashboard_df[column] = pd.to_numeric(
                dashboard_df[column],
                errors="coerce"
            )

    # --------------------------------------------------
    # DASHBOARD FILTERS
    # --------------------------------------------------

    st.subheader("🎯 Dashboard Filters")

    filter_col1, filter_col2 = st.columns(2)

    if "department" in dashboard_df.columns:

        departments = ["All"] + sorted(
            dashboard_df["department"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        with filter_col1:

            selected_department = st.selectbox(
                "Select Department",
                departments,
                key="dashboard_department"
            )

    else:

        selected_department = "All"

    if "course" in dashboard_df.columns:

        courses = ["All"] + sorted(
            dashboard_df["course"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        with filter_col2:

            selected_course = st.selectbox(
                "Select Course",
                courses,
                key="dashboard_course"
            )

    else:

        selected_course = "All"

    # Apply filters
    filtered_df = dashboard_df.copy()

    if selected_department != "All":

        filtered_df = filtered_df[
            filtered_df["department"].astype(str)
            == selected_department
        ]

    if selected_course != "All":

        filtered_df = filtered_df[
            filtered_df["course"].astype(str)
            == selected_course
        ]

    st.caption(
        f"Showing {len(filtered_df)} of "
        f"{len(dashboard_df)} records."
    )

    # --------------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # --------------------------------------------------

    st.subheader("📌 Key Performance Indicators")

    total_students = len(filtered_df)

    average_marks = (
        filtered_df["marks"].mean()
        if "marks" in filtered_df.columns
        else 0
    )

    highest_marks = (
        filtered_df["marks"].max()
        if "marks" in filtered_df.columns
        else 0
    )

    average_attendance = (
        filtered_df["attendance"].mean()
        if "attendance" in filtered_df.columns
        else 0
    )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric(
        "👨‍🎓 Total Students",
        total_students
    )

    kpi2.metric(
        "📈 Average Marks",
        f"{average_marks:.2f}"
        if pd.notna(average_marks)
        else "N/A"
    )

    kpi3.metric(
        "🏆 Highest Marks",
        f"{highest_marks:.0f}"
        if pd.notna(highest_marks)
        else "N/A"
    )

    kpi4.metric(
        "📅 Average Attendance",
        f"{average_attendance:.2f}%"
        if pd.notna(average_attendance)
        else "N/A"
    )

    # --------------------------------------------------
    # DEPARTMENT-WISE ANALYSIS
    # --------------------------------------------------

    if (
        not filtered_df.empty
        and "department" in filtered_df.columns
    ):

        st.subheader("🏢 Department-wise Student Distribution")

        department_counts = (
            filtered_df["department"]
            .value_counts()
            .reset_index()
        )

        department_counts.columns = [
            "Department",
            "Students"
        ]

        fig_department = px.bar(
            department_counts,
            x="Department",
            y="Students",
            color="Department",
            title="Students by Department",
            text="Students"
        )

        st.plotly_chart(
            fig_department,
            use_container_width=True
        )

    # --------------------------------------------------
    # COURSE-WISE ANALYSIS
    # --------------------------------------------------

    if (
        not filtered_df.empty
        and "course" in filtered_df.columns
    ):

        st.subheader("📚 Course-wise Student Distribution")

        course_counts = (
            filtered_df["course"]
            .value_counts()
            .reset_index()
        )

        course_counts.columns = [
            "Course",
            "Students"
        ]

        fig_course = px.pie(
            course_counts,
            names="Course",
            values="Students",
            title="Student Distribution by Course",
            hole=0.4
        )

        st.plotly_chart(
            fig_course,
            use_container_width=True
        )

    # --------------------------------------------------
    # MARKS DISTRIBUTION
    # --------------------------------------------------

    if (
        not filtered_df.empty
        and "marks" in filtered_df.columns
    ):

        st.subheader("📈 Marks Distribution")

        fig_marks = px.histogram(
            filtered_df,
            x="marks",
            nbins=10,
            title="Student Marks Distribution",
            labels={
                "marks": "Marks",
                "count": "Number of Students"
            }
        )

        st.plotly_chart(
            fig_marks,
            use_container_width=True
        )

    # --------------------------------------------------
    # MARKS VS ATTENDANCE
    # --------------------------------------------------

    if (
        not filtered_df.empty
        and "marks" in filtered_df.columns
        and "attendance" in filtered_df.columns
    ):

        st.subheader("📊 Marks vs Attendance")

        color_column = (
            "department"
            if "department" in filtered_df.columns
            else None
        )

        fig_scatter = px.scatter(
            filtered_df,
            x="attendance",
            y="marks",
            color=color_column,
            hover_name=(
                "name"
                if "name" in filtered_df.columns
                else None
            ),
            title="Relationship Between Attendance and Marks",
            labels={
                "attendance": "Attendance (%)",
                "marks": "Marks"
            }
        )

        st.plotly_chart(
            fig_scatter,
            use_container_width=True
        )

    # --------------------------------------------------
    # FILTERED STUDENT RECORDS
    # --------------------------------------------------

    st.subheader("🎓 Student Records")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.download_button(
        "📥 Download Filtered Dashboard Data",
        data=filtered_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="filtered_student_data.csv",
        mime="text/csv"
    )

    # --------------------------------------------------
    # ACADEMIC RECOMMENDATIONS
    # --------------------------------------------------

    st.divider()

    st.subheader("🎓 AI-Powered Academic Recommendations")

    st.write(
        "Analyze student performance, identify students "
        "needing support, and generate recommendations."
    )

    if st.button(
        "🤖 Generate Academic Recommendations",
        use_container_width=True
    ):

        if filtered_df.empty:

            st.warning("No records available for analysis.")

        else:

            findings_df, warnings_df = build_academic_analysis(
                filtered_df
            )

            st.session_state["academic_findings"] = findings_df

            st.session_state["academic_warnings"] = warnings_df

    if "academic_findings" in st.session_state:

        st.markdown("#### 📌 Academic Findings")

        st.dataframe(
            st.session_state["academic_findings"],
            use_container_width=True
        )

        st.markdown("#### ⚠️ Students Requiring Attention")

        if st.session_state["academic_warnings"].empty:

            st.success(
                "No students currently meet the low-marks "
                "or low-attendance warning thresholds."
            )

        else:

            st.dataframe(
                st.session_state["academic_warnings"],
                use_container_width=True
            )

        st.info(
            "Recommendations are based on the selected dataset "
            "and simple academic thresholds."
        )

    # --------------------------------------------------
    # PDF REPORT DOWNLOAD
    # --------------------------------------------------

    st.divider()

    st.subheader("📄 Analytics PDF Report")

    if st.button(
        "Generate PDF Analytics Report",
        use_container_width=True
    ):

        try:

            pdf_data = create_dashboard_pdf(
                filtered_df,
                st.session_state.uploaded_filename
                or "Student Dataset",
                selected_department,
                selected_course
            )

            st.session_state["dashboard_pdf"] = pdf_data

            st.success("PDF report generated successfully!")

        except Exception as e:

            st.error(f"PDF generation failed: {e}")

    if "dashboard_pdf" in st.session_state:

        st.download_button(
            "📥 Download PDF Report",
            data=st.session_state["dashboard_pdf"],
            file_name="AI_Data_Analytics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    # ==================================================
# 15. AI DATA ANALYST AGENT
# ==================================================

if df is not None:

    st.divider()

    st.header("🤖 AI Data Analyst Agent")

    st.write(
        "Ask questions about your uploaded data using natural language. "
        "Gemini generates SQL queries, executes them, and explains "
        "the results."
    )

    question = st.text_area(
        "Ask Your Data Question",
        placeholder=(
            "Example: Which students have marks below 75?\n"
            "Example: What is the average marks by department?\n"
            "Example: Show the top 5 students."
        ),
        height=100,
        key="data_question"
    )

    if st.button(
        "🔍 Analyze My Data",
        use_container_width=True
    ):

        if not question.strip():

            st.warning("Please enter a question first.")

        elif filtered_df.empty:

            st.warning("No data is available for analysis.")

        else:

            with st.spinner(
                "🤖 Gemini is analyzing your question..."
            ):

                try:

                    sql_query, result_df, error = ask_csv_agent(
                        question,
                        filtered_df
                    )

                    if error:

                        st.error(
                            f"Unable to analyze the question: {error}"
                        )

                    else:

                        st.session_state["last_question"] = question

                        st.session_state["last_sql"] = sql_query

                        st.session_state["last_result"] = result_df.copy()

                        st.session_state["last_error"] = None

                        st.session_state.chat_history.append({
                            "question": question,
                            "sql": sql_query,
                            "result": result_df.copy(),
                            "time": datetime.now().strftime(
                                "%d-%m-%Y %H:%M:%S"
                            )
                        })

                except Exception as e:

                    st.error(
                        f"Unexpected analysis error: {e}"
                    )

    # --------------------------------------------------
    # DISPLAY SQL QUERY
    # --------------------------------------------------

    if st.session_state.get("last_sql"):

        st.subheader("🧠 Generated SQL Query")

        st.code(
            st.session_state["last_sql"],
            language="sql"
        )

    # --------------------------------------------------
    # DISPLAY QUERY RESULTS
    # --------------------------------------------------

    if st.session_state.get("last_result") is not None:

        result_df = st.session_state["last_result"]

        st.subheader("📊 Query Results")

        if result_df.empty:

            st.info("The query executed successfully, but no records matched.")

        else:

            st.success("SQL executed successfully!")

            st.dataframe(
                result_df,
                use_container_width=True
            )

            # Result metrics
            st.subheader("📈 Data Insights")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Total Records",
                len(result_df)
            )

            numeric_columns = result_df.select_dtypes(
                include=["number"]
            ).columns.tolist()

            if numeric_columns:

                first_numeric = numeric_columns[0]

                average_value = result_df[first_numeric].mean()

                highest_value = result_df[first_numeric].max()

                metric2.metric(
                    f"Average {first_numeric.title()}",
                    f"{average_value:.2f}"
                )

                metric3.metric(
                    f"Highest {first_numeric.title()}",
                    f"{highest_value:.2f}"
                )

            else:

                metric2.metric("Average", "N/A")

                metric3.metric("Highest", "N/A")

            # --------------------------------------------------
            # AI-GENERATED INSIGHTS
            # --------------------------------------------------

            st.subheader("🤖 AI-Generated Insights")

            if st.button(
                "Generate AI Insights",
                key="generate_result_insights"
            ):

                with st.spinner(
                    "Generating insights..."
                ):

                    try:

                        insights = generate_data_insights(
                            st.session_state["last_question"],
                            result_df
                        )

                        st.session_state["last_insights"] = insights

                    except Exception as e:

                        st.session_state["last_insights"] = (
                            f"Unable to generate AI insights: {e}"
                        )

            if st.session_state.get("last_insights"):

                st.write(
                    st.session_state["last_insights"]
                )

            # --------------------------------------------------
            # EXPORT QUERY RESULTS
            # --------------------------------------------------

            st.subheader("📥 Export Query Results")

            export1, export2 = st.columns(2)

            with export1:

                st.download_button(
                    "Download Results CSV",
                    data=result_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="query_results.csv",
                    mime="text/csv"
                )

            with export2:

                st.download_button(
                    "Download Results Excel",
                    data=convert_to_excel(result_df),
                    file_name="query_results.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    )
                )

            # --------------------------------------------------
            # RESULT VISUALIZATION
            # --------------------------------------------------

            if (
                not result_df.empty
                and len(numeric_columns) > 0
            ):

                st.subheader("📊 Query Result Visualization")

                chart_column = st.selectbox(
                    "Choose numeric column",
                    numeric_columns,
                    key="query_chart_column"
                )

                fig = px.histogram(
                    result_df,
                    x=chart_column,
                    title=f"Distribution of {chart_column}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        # ==================================================
# 16. AI CHAT HISTORY
# ==================================================

st.divider()

st.header("💬 AI Chat History")

st.write(
    "Review the questions asked and the SQL results generated "
    "during this session."
)

if st.session_state.chat_history:

    st.caption(
        f"Total questions asked: {len(st.session_state.chat_history)}"
    )

    for index, chat in enumerate(
        reversed(st.session_state.chat_history)
    ):

        with st.expander(
            f"Question {len(st.session_state.chat_history) - index}: "
            f"{chat['question']}"
        ):

            st.caption(f"Time: {chat['time']}")

            st.markdown("**Generated SQL Query**")

            st.code(
                chat["sql"],
                language="sql"
            )

            st.markdown("**Query Results**")

            st.dataframe(
                chat["result"],
                use_container_width=True
            )

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.chat_history = []

        st.success("Chat history cleared.")

        st.rerun()

else:

    st.info(
        "No questions have been asked yet. "
        "Use the AI Data Analyst Agent to get started."
    )


# ==================================================
# 17. STUDENT PERFORMANCE RISK & EARLY WARNING
# ==================================================

if df is not None:

    st.divider()

    st.header("🚨 Student Performance Risk & Early Warning")

    st.write(
        "Identify students who may need academic support "
        "using transparent marks and attendance thresholds."
    )

    st.info(
        "This is a rule-based screening tool, not a trained "
        "machine-learning prediction model. It should support "
        "teacher review, not replace it."
    )

    required_columns = ["marks", "attendance"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        st.warning(
            "Risk analysis requires these columns: "
            + ", ".join(missing_columns)
        )

    else:

        risk_df = df.copy()

        risk_df["marks"] = pd.to_numeric(
            risk_df["marks"],
            errors="coerce"
        )

        risk_df["attendance"] = pd.to_numeric(
            risk_df["attendance"],
            errors="coerce"
        )

        st.subheader("⚙️ Risk Threshold Settings")

        threshold_col1, threshold_col2 = st.columns(2)

        with threshold_col1:

            marks_threshold = st.slider(
                "Low Marks Threshold",
                min_value=0,
                max_value=100,
                value=40,
                step=5,
                key="risk_marks_threshold"
            )

        with threshold_col2:

            attendance_threshold = st.slider(
                "Low Attendance Threshold (%)",
                min_value=0,
                max_value=100,
                value=75,
                step=5,
                key="risk_attendance_threshold"
            )

        # --------------------------------------------------
        # CALCULATE RISK SCORES
        # --------------------------------------------------

        risk_df["Low Marks"] = (
            risk_df["marks"] < marks_threshold
        ).fillna(False)

        risk_df["Low Attendance"] = (
            risk_df["attendance"] < attendance_threshold
        ).fillna(False)

        risk_df["Risk Score"] = (
            risk_df["Low Marks"].astype(int)
            + risk_df["Low Attendance"].astype(int)
        )

        def classify_risk(score):

            if score == 2:
                return "High Risk"

            elif score == 1:
                return "Needs Attention"

            return "Low Risk"

        risk_df["Risk Level"] = (
            risk_df["Risk Score"].apply(classify_risk)
        )

        risk_df["Recommended Action"] = risk_df[
            "Risk Level"
        ].map({
            "High Risk": (
                "Arrange individual academic support "
                "and attendance follow-up."
            ),
            "Needs Attention": (
                "Monitor performance and provide "
                "targeted support."
            ),
            "Low Risk": (
                "Continue regular academic monitoring."
            )
        })

        # Missing marks or attendance should not silently
        # be treated as a reliable low-risk assessment.
        incomplete_mask = (
            risk_df["marks"].isna()
            | risk_df["attendance"].isna()
        )

        risk_df.loc[
            incomplete_mask,
            "Risk Level"
        ] = "Insufficient Data"

        risk_df.loc[
            incomplete_mask,
            "Recommended Action"
        ] = "Verify missing marks or attendance data."

        # --------------------------------------------------
        # RISK SUMMARY
        # --------------------------------------------------

        high_risk = int(
            (risk_df["Risk Level"] == "High Risk").sum()
        )

        attention = int(
            (risk_df["Risk Level"] == "Needs Attention").sum()
        )

        low_risk = int(
            (risk_df["Risk Level"] == "Low Risk").sum()
        )

        insufficient = int(
            (risk_df["Risk Level"] == "Insufficient Data").sum()
        )

        st.subheader("📊 Student Risk Summary")

        risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)

        risk_col1.metric(
            "🔴 High Risk",
            high_risk
        )

        risk_col2.metric(
            "🟠 Needs Attention",
            attention
        )

        risk_col3.metric(
            "🟢 Low Risk",
            low_risk
        )

        risk_col4.metric(
            "⚪ Insufficient Data",
            insufficient
        )

        # --------------------------------------------------
        # RISK DISTRIBUTION CHART
        # --------------------------------------------------

        st.subheader("📈 Risk Distribution")

        risk_counts = (
            risk_df["Risk Level"]
            .value_counts()
            .reindex(
                [
                    "High Risk",
                    "Needs Attention",
                    "Low Risk",
                    "Insufficient Data"
                ],
                fill_value=0
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Students"
        ]

        fig_risk = px.bar(
            risk_counts,
            x="Risk Level",
            y="Students",
            color="Risk Level",
            text="Students",
            title="Student Performance Risk Distribution"
        )

        st.plotly_chart(
            fig_risk,
            use_container_width=True
        )

        # --------------------------------------------------
        # STUDENT RISK TABLE
        # --------------------------------------------------

        st.subheader("🎓 Student Risk Assessment")

        display_columns = []

        for column in [
            "student_id",
            "name",
            "department",
            "course",
            "marks",
            "attendance",
            "Risk Score",
            "Risk Level",
            "Recommended Action"
        ]:

            if column in risk_df.columns:
                display_columns.append(column)

        st.dataframe(
            risk_df[display_columns],
            use_container_width=True
        )

        # --------------------------------------------------
        # FILTER HIGH-RISK STUDENTS
        # --------------------------------------------------

        st.subheader("🔍 Filter Students by Risk Level")

        selected_risk = st.selectbox(
            "Select Risk Category",
            [
                "All",
                "High Risk",
                "Needs Attention",
                "Low Risk",
                "Insufficient Data"
            ],
            key="risk_filter"
        )

        if selected_risk == "All":

            selected_risk_df = risk_df.copy()

        else:

            selected_risk_df = risk_df[
                risk_df["Risk Level"] == selected_risk
            ]

        st.dataframe(
            selected_risk_df[display_columns],
            use_container_width=True
        )

        # --------------------------------------------------
        # DOWNLOAD RISK REPORT
        # --------------------------------------------------

        st.download_button(
            "📥 Download Student Risk Report",
            data=risk_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="student_performance_risk_report.csv",
            mime="text/csv",
            use_container_width=True
        )
    # ==================================================
# 18. COMPLETE DATASET EXPORT CENTER
# ==================================================

if df is not None:

    st.divider()

    st.header("📦 Data Export Center")

    st.write(
        "Download your original dataset, cleaned dataset, "
        "or filtered dashboard results."
    )

    export_option = st.selectbox(
        "Choose Dataset to Export",
        [
            "Original Dataset",
            "Cleaned Dataset",
            "Filtered Dashboard Dataset"
        ],
        key="export_dataset_option"
    )

    export_df = None

    if export_option == "Original Dataset":

        export_df = df.copy()

    elif export_option == "Cleaned Dataset":

        if st.session_state.cleaned_df is not None:

            export_df = st.session_state.cleaned_df.copy()

        else:

            st.warning(
                "Please clean your dataset first."
            )

    elif export_option == "Filtered Dashboard Dataset":

        if "filtered_df" in locals():

            export_df = filtered_df.copy()

        else:

            export_df = df.copy()

    if export_df is not None:

        st.caption(
            f"Ready to export {len(export_df)} records "
            f"and {len(export_df.columns)} columns."
        )

        export_col1, export_col2 = st.columns(2)

        with export_col1:

            st.download_button(
                "📥 Export CSV",
                data=export_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="ai_data_analyst_export.csv",
                mime="text/csv",
                use_container_width=True
            )

        with export_col2:

            st.download_button(
                "📥 Export Excel",
                data=convert_to_excel(export_df),
                file_name="ai_data_analyst_export.xlsx",
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "spreadsheetml.sheet"
                ),
                use_container_width=True
            )


# ==================================================
# 19. APPLICATION FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:20px;">

        <h3>🤖 AI Data Analyst Agent</h3>

        <p>
            Intelligent data analysis using Python, Streamlit,
            Pandas, SQLite, SQL, Plotly and Gemini AI.
        </p>

        <p>
            Built for interactive data exploration,
            academic analytics and decision support.
        </p>

        <small>
            AI-generated insights may require human verification.
        </small>

    </div>
    """,
    unsafe_allow_html=True
)