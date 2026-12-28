import io
import json
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from dalil import DEMO, Index, Passage, generate, read_pages, respond, split_pages


def sample_pdf(text=True):
    """Two real PDF pages in memory. Page 1 is deliberately blank."""
    doc = PdfWriter()
    doc.add_blank_page(width=595, height=842)
    page = doc.add_blank_page(width=595, height=842)
    if text:
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 70 730 Td (Marrakech hosts the workshop.) Tj ET")
        page[NameObject("/Contents")] = stream
    buf = io.BytesIO()
    doc.write(buf)
    buf.seek(0)
    return buf


class RetrievalTests(unittest.TestCase):
    def test_pdf_preserves_numbers(self):
        pages = read_pages(sample_pdf())
        self.assertIn("[p. 2] Marrakech", respond(Index(pages), "Where is the workshop?"))

    def test_empty_pdf(self):
        with self.assertRaisesRegex(ValueError, "OCR"):
            read_pages(sample_pdf(False))

    def test_overlap(self):
        parts = list(split_pages(["a b c d e", "x y"], size=3, overlap=1))
        self.assertEqual(parts, [Passage(1, "a b c"), Passage(1, "c d e"), Passage(2, "x y")])

    def test_multilingual(self):
        self.assertEqual(Index(DEMO).search("verification")[0].page, 2)
        self.assertEqual(Index(["قَاعِدَة البيانات"]).search("قاعدة")[0].page, 1)

    @patch("dalil.urlopen")
    def test_no_evidence_skips_model(self, mocked):
        self.assertIn("No matching", respond(Index(DEMO), "volcano", "fixture"))
        mocked.assert_not_called()

    @patch("dalil.urlopen")
    def test_page_guard(self, mocked):
        for page in (2, 99):
            content = json.dumps({"answer": "In quarantine.", "pages": [page]})
            mocked.return_value = io.StringIO(json.dumps({"message": {"content": content}}))
            answer = generate("where?", [Passage(2, "quarantine")], "fixture")
            self.assertEqual(answer, "In quarantine. [p. 2]" if page == 2 else None)


if __name__ == "__main__":
    unittest.main()
