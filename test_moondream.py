import os
import json
from pdf2image import convert_from_path
from PIL import Image
import moondream as md
from dotenv import load_dotenv

# ---------------- CONFIG ----------------

# Load environment variables from .env file
load_dotenv()

# Read API key from environment
MOONDREAM_API_KEY = os.getenv("MOONDREAM_API_KEY")

if not MOONDREAM_API_KEY:
    raise RuntimeError("MOONDREAM_API_KEY not found. Add it inside .env file.")

PDF_DIR = "input_pdfs"
PDF_FILE = "test_siddhesh.pdf"

POPPLER_PATH = r"C:\Users\user\OneDrive\Desktop\Release-25.11.0-0\poppler-25.11.0\Library\bin"
PDF_DPI = 260

OUTPUT_JSON = "output.json"

# ----------------------------------------


def pdf_to_first_image(pdf_path: str) -> Image.Image:
    pages = convert_from_path(pdf_path, dpi=PDF_DPI, poppler_path=POPPLER_PATH)
    return pages[0]


def main():
    pdf_path = os.path.join(PDF_DIR, PDF_FILE)

    if not os.path.exists(pdf_path):
        print("PDF not found:", pdf_path)
        return

    image = pdf_to_first_image(pdf_path)

    # Initialize Moondream with API key from .env
    model = md.vl(api_key=MOONDREAM_API_KEY)

    encoded_img = model.encode_image(image)

    # JSON extraction prompt
    prompt = """
You are reading an Indian caste certificate image.
Extract EXACTLY the printed names INCLUDING honorifics like SHRI / SMT / KUMARI.

Return JSON ONLY in this format:

{
  "son_name": "<exact son full name as printed>",
  "father_name": "<exact father full name as printed>"
}

Do not add any explanation. Only pure JSON response.
"""

    print("\n===== Querying Moondream (JSON MODE) =====\n")

    response = model.query(encoded_img, prompt)
    raw_json = response["answer"]
    print("RAW ANSWER:\n", raw_json)

    # Clean and parse JSON safely
    try:
        data = json.loads(raw_json)
    except:
        # Remove markdown ```json wrappers if they exist
        cleaned = raw_json.replace("```json", "").replace("```", "").strip()
        data = json.loads(cleaned)

    print("\n===== FINAL PARSED OUTPUT =====")
    print(data)

    # Save JSON output
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"\nJSON saved to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
