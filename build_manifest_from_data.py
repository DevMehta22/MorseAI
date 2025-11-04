import os, json, fitz, re
from tqdm import tqdm
import tiktoken

# --------------------------
# CONFIGURATION
# --------------------------
BASE_DIR = "ncert_books"
OUTPUT_MANIFEST = "dataset_manifest.jsonl"
MAX_TOKENS = 700
OVERLAP_TOKENS = 150
tokenizer = tiktoken.get_encoding("cl100k_base")

# --------------------------
# HELPERS
# --------------------------
def clean_text(text: str) -> str:
    """Basic cleaning to remove page numbers, headers, etc."""
    text = re.sub(r'\s+', ' ', text)  # normalize whitespace
    text = text.replace("‐", "-").strip()  # replace weird hyphens
    return text

def split_into_chunks(text: str, max_tokens=MAX_TOKENS, overlap=OVERLAP_TOKENS):
    """Split long text into overlapping chunks by token count."""
    tokens = tokenizer.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
        start += max_tokens - overlap
    return chunks

def extract_text_from_pdf(pdf_path):
    """Extract clean text from PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        page_text = page.get_text("text")
        text += "\n" + clean_text(page_text)
    doc.close()
    return text.strip()

# --------------------------
# MAIN PIPELINE
# --------------------------
manifest = []

for class_folder in sorted(os.listdir(BASE_DIR)):
    if not class_folder.startswith("Class_"):
        continue
    class_num = int(re.findall(r"\d+", class_folder)[0])
    class_path = os.path.join(BASE_DIR, class_folder)

    for subject in sorted(os.listdir(class_path)):
        subject_path = os.path.join(class_path, subject)
        if not os.path.isdir(subject_path):
            continue

        print(f"📘 Processing Class {class_num} - {subject}")
        for file in tqdm(os.listdir(subject_path)):
            if not file.lower().endswith(".pdf"):
                continue
            pdf_path = os.path.join(subject_path, file)
            chapter_name = file.replace(".pdf", "")
            raw_text = extract_text_from_pdf(pdf_path)
            if not raw_text.strip():
                continue
            chunks = split_into_chunks(raw_text)
            for i, chunk in enumerate(chunks):
                entry = {
                    "class": class_num,
                    "subject": subject.title(),
                    "book_title": f"{subject.title()} Textbook Class {class_num}",
                    "chapter": chapter_name,
                    "chunk_id": f"class{class_num}_{subject}_{chapter_name}_{i}",
                    "text": chunk,
                    "path": pdf_path
                }
                manifest.append(entry)

# --------------------------
# SAVE MANIFEST
# --------------------------
with open(OUTPUT_MANIFEST, "w", encoding="utf-8") as f:
    for m in manifest:
        f.write(json.dumps(m) + "\n")

print(f"\n✅ Completed. Created manifest with {len(manifest)} chunks in {OUTPUT_MANIFEST}")
