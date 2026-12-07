"""Step 2: split page text into chunks small enough to search precisely."""
import re


def _units(text, max_chars):
    """Split text into lines; break any very long line into sentences."""
    for line in text.splitlines():
        if len(line) <= max_chars:
            yield line
        else:
            for sent in re.split(r"(?<=[.!?])\s+", line):
                yield sent


def chunk_page(text, max_chars=900, overlap=150):
    """Group lines into chunks of up to max_chars, repeating a little text between chunks."""
    lines = list(_units(text, max_chars))
    chunks, current = [], []
    size = 0
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            chunks.append("\n".join(current))
            # start the next chunk with the last few lines of this one (the overlap)
            tail, tail_size = [], 0
            for prev in reversed(current):
                if tail_size + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_size += len(prev) + 1
            current, size = tail, tail_size
        current.append(line)
        size += len(line) + 1
    if current:
        chunks.append("\n".join(current))

    # Give every chunk its section heading (the first line of the page) for context
    heading = lines[0] if lines and len(lines[0]) <= 80 else ""
    result = []
    for c in chunks:
        if heading and not c.startswith(heading):
            c = f"{heading}\n{c}"
        result.append(c.strip())
    return [c for c in result if len(c) > 30]
