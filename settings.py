
import os
from dotenv import load_dotenv

load_dotenv()

# Make both API keys available for use
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_API_KEY = GOOGLE_API_KEY  # They're the same key