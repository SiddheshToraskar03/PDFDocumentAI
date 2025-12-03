# Caste Certificate Name Extractor

This project extracts names from Indian caste certificates using AI vision models. It supports both Donut (local) and Moondream (API-based) implementations for processing PDF documents and automatically extracting the person's name and their father's name.

## Features

- Extracts names from Indian caste certificates
- Supports both Donut (local processing) and Moondream (cloud API) models
- Processes single PDF files or batch process multiple certificates
- Outputs results in JSON and CSV formats
- Handles various name formats including honorifics (SHRI, SMT, KUMARI)

## Prerequisites

- Python 3.7+
- Poppler library for PDF processing
- For Donut implementation: GPU recommended (works on CPU but slower)
- For Moondream implementation: API key required

## Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd donut_project
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Install Poppler:
   - Download from [Poppler for Windows](http://blog.alivate.com.au/poppler-windows/)
   - Extract and add to PATH, or update `POPPLER_PATH` in the scripts

4. For Moondream implementation, create a `.env` file with your API key:
   ```
   MOONDREAM_API_KEY=your_api_key_here
   ```

## Usage

### Single File Processing

1. Place your caste certificate PDF in the [input_pdfs](input_pdfs/) directory

2. For Donut implementation:
   ```bash
   python test_donut_simple.py
   ```

3. For Moondream implementation:
   ```bash
   python test_moondream.py
   ```

### Batch Processing

1. Place multiple caste certificate PDFs in the [input_pdfs](input_pdfs/) directory

2. Run the batch processor:
   ```bash
   python batch_moondream.py
   ```

## Output

- Single file processing: Results saved to `output.json`
- Batch processing: Results saved to [output/output_results.csv](output/output_results.csv)

## Configuration

Update the following variables in the scripts as needed:
- `PDF_FILE`: Specific PDF file to process (for single file processing)
- `POPPLER_PATH`: Path to Poppler binaries
- `MODEL_NAME`: Donut model to use (Donut implementation)
- `PDF_DPI`: DPI setting for PDF to image conversion

## Example Output

```json
{
  "son_name": "KUMAR SIDDHESH SHREEDHAR TORASKAR",
  "father_name": "SHRI SHREEDHAR VASUDEV TORASKAR"
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.