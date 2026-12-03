"""Official Task C mapping from the PyMETA v2.0 dataset card and taxonomy."""

LABELS = (
    "No Error", "Logic Error", "Syntax Error", "Name Error", "Type Error",
    "Indentation Error", "Unbound Local Error", "Key Error", "Index Error",
    "EOF Error", "Recursion Error", "Value Error", "Tab Error", "Other Errors",
)
SOURCE_TO_ID = {
    "No error": 0, "LogicError": 1, "SyntaxError": 2, "NameError": 3,
    "TypeError": 4, "IndentationError": 5, "UnboundLocalError": 6,
    "KeyError": 7, "IndexError": 8, "EOFError": 9, "RecursionError": 10,
    "ValueError": 11, "TabError": 12,
    "AttributeError": 13, "RuntimeError": 13, "SyntaxWarning": 13,
    "ZeroDivisionError": 13, "MemoryError": 13, "ModuleNotFoundError": 13,
}


def task_c(row):
    source = row.get("all_errortype2")
    if source not in SOURCE_TO_ID:
        raise ValueError(f"unexpected all_errortype2: {source!r}")
    return SOURCE_TO_ID[source]
