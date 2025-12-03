import os
import json
import csv
from pdf2image import convert_from_path
from PIL import Image
import moondream as md
from dotenv import load_dotenv

# ---------------- CONFIG ----------------
load_dotenv()
MOONDREAM_API_KEY = os.getenv("MOONDREAM_API_KEY")

if not MOONDREAM_API_KEY:
    raise RuntimeError("MOONDREAM_API_KEY not found. Add it to your .env file.")

INPUT_DIR = "input_pdfs"           # folder containing your PDFs
OUTPUT_DIR = "output"              # <-- new output directory
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "output_results.csv")
PDF_DPI = 260

POPPLER_PATH = r"C:\Users\user\OneDrive\Desktop\Release-25.11.0-0\poppler-25.11.0\Library\bin"
# ----------------------------------------


def ensure_output_folder():
    """Make sure output directory exists."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")


def pdf_to_first_image(pdf_path):
    pages = convert_from_path(pdf_path, dpi=PDF_DPI, poppler_path=POPPLER_PATH)
    return pages[0]


def clean_json(raw):
    """ Remove code block wrappers and return valid JSON text """
    cleaned = raw.replace("```json", "").replace("```", "").strip()
    return cleaned


def extract_names_from_pdf(model, pdf_path):
    try:
        # Convert PDF → Image
        image = pdf_to_first_image(pdf_path)
        encoded_img = model.encode_image(image)

        # Prompt Moondream
        prompt = """
You are reading an Indian caste certificate image.
Extract EXACTLY the printed names INCLUDING honorifics like SHRI / SMT / KUMARI.

Return JSON ONLY in this format:

{
  "son_name": "<exact son full name as printed>",
  "father_name": "<exact father full name as printed>"
}

Do not add any explanation. Only pure JSON.
"""

        response = model.query(encoded_img, prompt)
        raw = response["answer"]

        # Parse JSON
        try:
            return json.loads(raw)
        except:
            cleaned = clean_json(raw)
            return json.loads(cleaned)

    except Exception as e:
        print(f"[ERROR] Failed for {pdf_path}: {e}")
        return {
            "son_name": "ERROR",
            "father_name": "ERROR"
        }


def get_all_pdfs(folder):
    pdfs = []
    for file in os.listdir(folder):
        if file.lower().endswith(".pdf"):
            pdfs.append(os.path.join(folder, file))
    return pdfs


def main():
    ensure_output_folder()

    # Load Moondream model once
    model = md.vl(api_key=MOONDREAM_API_KEY)

    # Gather all PDFs
    pdf_files = get_all_pdfs(INPUT_DIR)

    if len(pdf_files) == 0:
        print("No PDFs found in input_pdfs/")
        return

    print(f"Found {len(pdf_files)} PDFs. Starting batch extraction...\n")

    # Prepare CSV output
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pdf_file", "son_name", "father_name"])

        # Process each PDF
        for i, pdf_path in enumerate(pdf_files, start=1):
            print(f"[{i}/{len(pdf_files)}] Processing: {pdf_path}")

            data = extract_names_from_pdf(model, pdf_path)

            writer.writerow([
                pdf_path,
                data.get("son_name", ""),
                data.get("father_name", "")
            ])

    print(f"\nExtraction complete! Results saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
