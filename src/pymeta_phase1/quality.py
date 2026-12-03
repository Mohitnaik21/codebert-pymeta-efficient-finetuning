"""Observed and documented data-quality flags, without altering source labels."""

REFERENCE_MISMATCH_QUESTIONS = frozenset({215, 241, 519})
DEFECTIVE_STARTER_QUESTIONS = frozenset({236})
INCONSISTENT_EXAMPLES_QUESTIONS = frozenset({2923})
PLACEHOLDER_REFERENCES = frozenset({"No error"})


def quality_flags(row):
    student = row.get("studentAnswer")
    reference = row.get("exceptedAnswer")
    if not isinstance(student, str) or not isinstance(reference, str):
        raise ValueError("missing code field")
    return {
        "invalid_judge_outcome": row.get("status") == 4 and row.get("state") == "invalid",
        "empty_student_submission": not student.strip(),
        "documented_reference_mismatch": row.get("questionId") in REFERENCE_MISMATCH_QUESTIONS,
        "placeholder_reference": reference.strip() in PLACEHOLDER_REFERENCES or not reference.strip(),
        "documented_defective_starter": row.get("questionId") in DEFECTIVE_STARTER_QUESTIONS,
        "documented_inconsistent_examples": row.get("questionId") in INCONSISTENT_EXAMPLES_QUESTIONS,
    }


def proposed_primary_exclusion(flags):
    """Proposal only: invalid judge outcomes and unusable reference code."""
    return flags["invalid_judge_outcome"] or flags["placeholder_reference"]
