"""Step 1: read a PDF into clean text, one string per page."""
import re
from collections import Counter

from pypdf import PdfReader


def _key(line):
    # "... only Page 3" and "... only Page 4" become the same key, so a footer
    # that changes only by page number is still recognised as a repeat
    return re.sub(r"\d+", "#", line)


def read_pages(path):
    """Return a list of page texts (index 0 = page 1) with headers/footers removed."""
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append([ln.strip() for ln in text.splitlines() if ln.strip()])

    # A line that repeats on most pages is a header or footer, not content
    repeated = set()
    if len(pages) >= 3:
        counts = Counter(_key(ln) for lines in pages for ln in set(map(_key, lines)))
        repeated = {k for k, c in counts.items() if c >= 0.6 * len(pages)}

    cleaned = []
    for lines in pages:
        keep = [ln for ln in lines
                if _key(ln) not in repeated and not re.fullmatch(r"Page \d+( of \d+)?", ln)]
        cleaned.append("\n".join(keep))
    return cleaned