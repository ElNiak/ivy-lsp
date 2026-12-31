"""The check that a requirements manifest's texts are copies of their RFC sections.

A requirement's text is a copy of one passage of its RFC section. The check
looks for each text in its section's text as ``ivy_rfc`` serves it (the
section cleaned at the parse), with every whitespace run collapsed to one space
on both sides and case kept, and compares the served text's content hash with
the one the manifest records. A text not found, or a hash that differs, is a
warning. A check that cannot run is information: never a warning, never a pass.

The check reads an RFC, so it runs apart from ``validate_manifest()``, which
every manifest load calls and which stays structural and offline.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ivy_lsp.core.rfc.fetcher import FetchError, rfc_number
from ivy_lsp.core.rfc.service import RfcOfflineError, RfcService
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")

#: Information for a manifest whose ``metadata:`` records no content hash.
SOURCE_UNRECORDED = "Source unrecorded: no metadata records the source and content hash"
#: Information for a manifest whose ``rfc:`` names no RFC.
NOT_AN_RFC = "Not checked: not an RFC"


@dataclass
class TextCheck:
    """What the check found in one manifest.

    Attributes:
        warnings: One line per requirement whose text is not in its section,
            and one when the served text's hash differs from the recorded one.
        info: Information: an unrecorded source, or why the check did not run.
        not_run: The information line saying why the check could not run (no
            RFC service, RFC offline mode, a failed fetch); empty when it ran,
            or when the document is not an RFC and there is nothing to check.
    """

    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    not_run: str = ""

    def could_not_run(self, cause: str) -> None:
        """Record that the check could not run, as information."""
        self.not_run = cause
        self.info.append(cause)


def _collapsed(text: str) -> str:
    """Return *text* with each whitespace run made one space and its ends stripped."""
    return _WHITESPACE_RE.sub(" ", text).strip()


async def check_requirement_texts(
    rfc_field: str,
    requirements: Mapping[str, Any],
    recorded_hash: str,
    *,
    rfc_service: Optional[RfcService],
) -> TextCheck:
    """Check each requirement's text against its RFC section's served text.

    Args:
        rfc_field: The manifest's ``rfc:`` as written, such as ``RFC4271``.
        requirements: The manifest's requirements by id. An entry that is not
            a mapping, or has no text or no section, is left to the structural
            check.
        recorded_hash: The ``content_hash`` the manifest's ``metadata:``
            records, or "" when it records none.
        rfc_service: The RFC service that serves ``ivy_rfc``; None when the
            server has none.

    Returns:
        The manifest's warnings and information.
    """
    check = TextCheck()
    number = rfc_number(rfc_field)
    if number is None:
        check.info.append(NOT_AN_RFC)
        return check
    if not recorded_hash:
        check.info.append(SOURCE_UNRECORDED)
    if rfc_service is None:
        check.could_not_run("Not checked: RFC service not initialized.")
        return check

    try:
        doc = await rfc_service.get_rfc(number, format="full")
        served = await rfc_service.fetch_source(number)
    except RfcOfflineError as exc:
        # A refusal, not a failure: nothing was attempted, so no warning.
        check.could_not_run(f"Not checked: {exc}")
        return check
    except FetchError as exc:
        logger.warning(
            "RFC text for %s could not be served: %s", rfc_field, exc, exc_info=True
        )
        check.could_not_run(f"Not checked: {exc}")
        return check

    if recorded_hash and served.content_hash != recorded_hash:
        check.warnings.append(
            f"{rfc_field}: served text's content hash {served.content_hash[:12]}... "
            f"differs from the recorded {recorded_hash[:12]}..."
        )

    # The first section of a number, as ivy_rfc's section lookup finds it.
    sections: Dict[str, str] = {}
    for sec in doc.sections:
        sections.setdefault(sec.number, _collapsed(sec.text))

    for rid, entry in requirements.items():
        if not isinstance(entry, Mapping):
            continue
        text, section = entry.get("text"), entry.get("section")
        if not text or not section:
            continue
        section = str(section)
        if section not in sections:
            check.warnings.append(f"{rid}: section {section} is not in {rfc_field}")
        elif not sections[section]:
            check.warnings.append(
                f"{rid}: section {section} of {rfc_field} has no text"
            )
        else:
            needle = _collapsed(str(text))
            if not needle or needle not in sections[section]:
                check.warnings.append(
                    f"{rid}: text not found in section {section} of {rfc_field}"
                )
    return check
