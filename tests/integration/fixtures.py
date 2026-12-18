"""One- and two-line documents for the integration suite.

Each fixture checks one behaviour. Facts are stable, widely covered ones, so a
real search finds them on the first try and verdicts do not drift.
"""

from __future__ import annotations

TRUE_CLAIM = "The Eiffel Tower in Paris was completed in 1889."
FALSE_CLAIM = "The Eiffel Tower in Paris was completed in 1925."
OPINION = "I think pineapple belongs on pizza, and anyone who says otherwise is missing out."

CONTRADICTION_A = "The pilot program ran for six weeks."
CONTRADICTION_B = "Because the three-week pilot program ran short, we extended it."
CONTRADICTION = f"{CONTRADICTION_A} {CONTRADICTION_B}"

MIXED_TRUE = "Mount Everest is the highest mountain on Earth above sea level."
MIXED_FALSE = "The Pacific Ocean is the smallest ocean on Earth."
MIXED = f"{MIXED_TRUE} {MIXED_FALSE}"

DESIGN_DOC = "## Proposal\n\nWe will cache user sessions in Redis so that login checks stay fast."

BAD_TAVILY_KEY = "tvly-integration-test-invalid-key"
"""A syntactically plausible key Tavily rejects. Not a secret."""

RECORD_CVE = "CVE-2024-3094, the xz backdoor, has a CVSS base score of 5.5."
RECORD_RFC = "HTTP/1.1 is defined in RFC 2616, which is still the current standard."
RECORDS = f"{RECORD_CVE} {RECORD_RFC}"
