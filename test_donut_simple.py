import os
import re
from pdf2image import convert_from_path
from PIL import Image

import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel

# ---------------- CONFIG ----------------

PDF_DIR = "input_pdfs"
PDF_FILE = "test_siddhesh.pdf"   # change if needed

POPPLER_PATH = r"C:\Users\user\OneDrive\Desktop\Release-25.11.0-0\poppler-25.11.0\Library\bin"

MODEL_NAME = "naver-clova-ix/donut-base-finetuned-docvqa"

# ----------------------------------------


def pdf_to_first_image(pdf_path: str) -> Image.Image:
    print(f"Converting first page of PDF to image: {pdf_path}")
    pages = convert_from_path(pdf_path, dpi=220, poppler_path=POPPLER_PATH)
    return pages[0]


def extract_uppercase_name(text: str) -> str:
    """
    From a line of text, try to keep the longest ALL-CAPS-ish span,
    e.g. 'SHRI SHREEDHAR VASUDEV TORSASKAR'
    """
    # Replace multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Find sequences that look like names in uppercase + . & (common in Indian names)
    candidates = re.findall(r"[A-Z][A-Z .&]*[A-Z]", text)

    if not candidates:
        return text  # fallback

    # Choose the longest candidate
    best = max(candidates, key=len).strip()
    return best


def clean_answer(decoded: str, question: str) -> str:
    """
    Clean the model output so we try to keep ONLY the name text.
    """
    text = decoded.strip()

    # 1) If the full question text appears in the decoded output, remove it
    idx = text.lower().find(question.lower())
    if idx != -1:
        text = text[idx + len(question):].strip()

    # 2) Remove leading "answer:" or similar
    lower = text.lower()
    for prefix in ["answer:", "ans:", "answer -", "ans -"]:
        if lower.startswith(prefix):
            text = text[len(prefix):].strip()
            break

    # 3) If there is a question mark left, keep only after the last '?'
    if "?" in text:
        text = text.split("?")[-1].strip()

    # 4) Keep only the first line (names usually are on one line)
    if "\n" in text:
        text = text.splitlines()[0].strip()

    # 5) Remove common bullet/number prefixes, e.g. "1. SHRI ..."
    while text and (text[0].isdigit() or text[0] in ".-•)"):
        text = text[1:].lstrip()

    # 6) Trim trailing punctuation that is unlikely part of the name
    while text and text[-1] in [":", ";", ","]:
        text = text[:-1].rstrip()

    # 7) Try to keep only uppercase style name if possible
    text = extract_uppercase_name(text)

    return text


def main():
    pdf_path = os.path.join(PDF_DIR, PDF_FILE)
    if not os.path.exists(pdf_path):
        print(f"ERROR: PDF file not found: {pdf_path}")
        return

    # 1. Convert PDF → image
    image = pdf_to_first_image(pdf_path)

    # 2. Load model & processor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_NAME}")

    processor = DonutProcessor.from_pretrained(MODEL_NAME)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    # 3. Prepare image tensor once
    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

    # 4. ONLY son_name and father_name, with short, clear questions
    questions = {
        "son_name": (
            "What is the full name of the person (son) on this caste certificate?"
        ),
        "father_name": (
            "What is the full name of the father on this caste certificate?"
        ),
    }

    answers = {}

    for field, question in questions.items():
        print("\n" + "-" * 80)
        print(f"FIELD: {field}")
        print(f"QUESTION: {question}")

        # DocVQA-style prompt
        prompt = f"<s_docvqa><s_question>{question}</s_question><s_answer>"

        decoder_input_ids = processor.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors="pt"
        ).input_ids.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_new_tokens=40,   # ✅ instead of max_length
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        decoded = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        decoded = decoded.strip()

        print("RAW OUTPUT:")
        print(decoded)

        answer = clean_answer(decoded, question)
        print(f"CLEANED ANSWER for {field}: {answer!r}")
        answers[field] = answer

    print("\n" + "=" * 80)
    print("FINAL EXTRACTED DATA (DICT):")
    print(answers)


if __name__ == "__main__":
    main()
