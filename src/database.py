
import sqlite3
import os

# Find the main project folder
project_folder = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

database_path = os.path.join(
    project_folder,
    "students.db"
)

# Connect to database
connection = sqlite3.connect(database_path)
cursor = connection.cursor()

# Enable foreign key support
cursor.execute("PRAGMA foreign_keys = ON")

# Create students table
cursor.execute("""
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY,
    name TEXT,
    department TEXT,
    marks INTEGER,
    semester INTEGER
)
""")

# Create courses table
cursor.execute("""
CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER,
    course TEXT,
    grade TEXT,
    FOREIGN KEY (student_id) REFERENCES students(id)
)
""")

# Clear old sample data
cursor.execute("DELETE FROM courses")
cursor.execute("DELETE FROM students")

# Insert students
students = [
    (1, "Asha", "CSE", 85, 3),
    (2, "Ravi", "ECE", 72, 3),
    (3, "Priya", "CSE", 95, 3),
    (4, "Rahul", "IT", 88, 3),
    (5, "Sneha", "ECE", 90, 3)
]

cursor.executemany("""
INSERT INTO students (id, name, department, marks, semester)
VALUES (?, ?, ?, ?, ?)
""", students)

# Insert course details
courses = [
    (1, "Python", "A"),
    (1, "SQL", "A"),
    (2, "Python", "B"),
    (3, "Python", "A+"),
    (3, "Machine Learning", "A"),
    (4, "SQL", "B+"),
    (5, "Machine Learning", "A")
]

cursor.executemany("""
INSERT INTO courses (student_id, course, grade)
VALUES (?, ?, ?)
""", courses)

connection.commit()

print("Database created successfully!")

print("\nSTUDENTS:")
cursor.execute("SELECT * FROM students")
print(cursor.fetchall())

print("\nCOURSES:")
cursor.execute("SELECT * FROM courses")
print(cursor.fetchall())

connection.close()
