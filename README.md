# Dalil PDF RAG

Ask a question about a text-based PDF and check the original passage on the right page. Dalil works as an offline search tool. An optional local model can turn the retrieved excerpts into a cited answer.

## Quick start

Use Python 3.10+ in a virtual environment.

```sh
python -m pip install -r requirements.txt
python dalil.py --demo --ask "Que faire en cas de doublon ?"
```

The demo returns a passage from page 2 explaining how conflicting invoices are reviewed. It uses three built-in sample pages, so you can test retrieval before choosing a file.

## Read a document

Create a folder named `private` next to the script and place a PDF with selectable text inside it.

```sh
python dalil.py --pdf private/course.pdf --ask "What is a data mart?"
python dalil.py --pdf private/course.pdf
```

The second command opens an interactive session. Each question starts a fresh search. Submit an empty line to exit. Page numbers follow the PDF file order, including covers and blank pages.

## Generate a cited answer

Start Ollama with a local chat model. Set `--model` to the name installed on your device.

```sh
python dalil.py --demo --ask "Où vont les factures en conflit ?" --model qwen2.5:3b
```

1. pypdf extracts the text of each page.
2. Dalil creates overlapping chunks of up to 130 words, with 24 words of overlap. Chunks never span pages.
3. BM25 ranks lexical matches after case, accent and Arabic diacritic normalization. Up to three excerpts are selected.
4. With `--model`, the question and excerpts go to the local Ollama service at `127.0.0.1:11434`. The app discards generated answers whose page list refers to an unseen page. It also prints the source text.

## Boundaries

Page validation checks references. It cannot prove that the model interpreted the text correctly. Check each quotation yourself. Lexical search can miss paraphrases and translations. Queries without shared terms skip the model. Scans require OCR first. Encrypted files are unsupported.

The index lives in memory and disappears when you exit. The ignore rules exclude PDFs and the private folder. When using generation, choose a model hosted on your machine and check your local service's logging settings.

## Tests

```sh
python -m unittest -v
```

Tests create an in-memory PDF with a blank cover, check page boundaries, test search across writing systems and simulate local model responses. No model download is required.

[MIT license](LICENSE)
