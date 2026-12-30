from google import genai
from dotenv import load_dotenv
import os

# Load environment variables
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env_path = os.path.join(project_folder, ".env")

load_dotenv(env_path)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")

else:
    print("API key loaded successfully!")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Hello! I am building an AI Data Analyst Agent."
    )

    print(response.text)