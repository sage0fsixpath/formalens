"""Answers and field values taken verbatim from ingested text, with page and box citations.

Nothing here generates text: every answer or value is a substring of a stored text span (embedded PDF text or
OCR), so it can always be traced back to a region on a page. Generation with a local VLM is a separate, later step.
"""
