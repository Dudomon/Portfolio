"""Domain errors.

`FiscalInputError` is raised for input the caller can fix (malformed XML, unknown UF, an
out-of-range rate). Its message is written for the caller, which is usually an LLM, so it
says what was wrong and what a valid value looks like. Anything else is a bug and is not
shown to the caller verbatim.
"""

from __future__ import annotations


class FiscalInputError(ValueError):
    """Input that cannot be processed; the message is safe to return to the caller."""
