"""Code-only model input construction. No normalization of code content."""


def model_input(row):
    """Return the two original code strings as separate sequence inputs.

    A tokenizer can encode these as a pair later. Keeping a pair avoids inserting
    synthetic delimiters that might be mistaken for source code. No trimming or
    newline conversion is performed.
    """
    values = []
    for field in ("studentAnswer", "exceptedAnswer"):
        value = row.get(field)
        if not isinstance(value, str) or (field == "exceptedAnswer" and not value.strip()):
            raise ValueError(f"missing {field}")
        values.append(value)
    return tuple(values)
