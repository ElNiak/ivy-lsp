"""RFC staleness detection: checks whether manifests are up-to-date."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ivy_lsp.core.rfc.service import RfcOfflineError, RfcService
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


@dataclass
class StalenessReport:
    """Report on the freshness of a requirement manifest.

    ``checked_online`` says the RFC Editor was asked; ``record_answered`` says
    its record came back. A failed fetch reads as an empty selection, with
    ``record_answered`` false.
    """

    is_stale: bool = False
    reasons: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    content_hash_match: Optional[bool] = None
    obsoleted_by: str = ""
    updated_by: str = ""
    errata_ids: List[str] = field(default_factory=list)
    checked_online: bool = False
    record_answered: bool = False


async def check_staleness(
    manifest_source: str,
    manifest_hash: str,
    rfc_number: str = "",
    check_online: bool = True,
    *,
    rfc_service: RfcService,
) -> StalenessReport:
    """Check if a manifest is stale relative to its source RFC.

    Both checks fetch anew through the RFC service: a comparison against a
    cached copy would always match. In RFC offline mode a check that needs
    the network is skipped and says so in ``info``; it never reads as a
    match. A source that is a local file is compared in either mode.

    Args:
        manifest_source: The source URL or path recorded in manifest metadata.
        manifest_hash: The content_hash from manifest metadata.
        rfc_number: The RFC number (e.g. "9000") for metadata lookups.
        check_online: Whether to perform online checks (RFC editor API).
        rfc_service: The RFC service every fetch goes through.

    Returns:
        StalenessReport with staleness status and reasons.
    """
    report = StalenessReport()

    if not manifest_source and not rfc_number:
        report.info.append(
            "No source or RFC number in manifest metadata; " "cannot check staleness."
        )
        return report

    # 1. Content hash comparison (re-fetch source and compare)
    if manifest_source and manifest_hash:
        try:
            result = await rfc_service.fetch_fresh(manifest_source)
            report.content_hash_match = result.content_hash == manifest_hash
            if not report.content_hash_match:
                report.is_stale = True
                report.reasons.append(
                    "Source content has changed since manifest was generated "
                    f"(expected hash {manifest_hash[:12]}..., "
                    f"got {result.content_hash[:12]}...)"
                )
            else:
                report.info.append("Content hash matches source document.")
        except RfcOfflineError as exc:
            # A refusal, not a failure: nothing was attempted, so no warning.
            report.info.append(f"Could not verify content hash: {exc}")
        except Exception as exc:
            logger.warning(
                "Content-hash re-fetch failed for %s: %s",
                manifest_source,
                exc,
                exc_info=True,
            )
            report.info.append(f"Could not verify content hash: {exc}")

    # 2. RFC editor metadata check (obsolescence, updates, errata)
    if check_online and rfc_number:
        report.checked_online = True
        try:
            answer = await _fetch_rfc_metadata(rfc_number, rfc_service)
            report.record_answered = answer is not None
            rfc_meta = answer or {}
            if rfc_meta:
                if rfc_meta.get("obsoleted_by"):
                    obs = ", ".join(f"RFC{r}" for r in rfc_meta["obsoleted_by"])
                    report.obsoleted_by = obs
                    report.is_stale = True
                    report.reasons.append(f"RFC {rfc_number} is obsoleted by {obs}")

                if rfc_meta.get("updated_by"):
                    upd = ", ".join(f"RFC{r}" for r in rfc_meta["updated_by"])
                    report.updated_by = upd
                    report.info.append(f"RFC {rfc_number} has been updated by {upd}")

                if rfc_meta.get("errata"):
                    report.errata_ids = [str(e) for e in rfc_meta["errata"]]
                    report.info.append(
                        f"RFC {rfc_number} has {len(report.errata_ids)} "
                        f"errata entries"
                    )
        except RfcOfflineError as exc:
            report.checked_online = False
            report.info.append(f"Could not check RFC editor metadata: {exc}")
        except Exception as exc:
            logger.warning(
                "RFC editor metadata check failed for %s: %s",
                rfc_number,
                exc,
                exc_info=True,
            )
            report.info.append(f"Could not check RFC editor metadata: {exc}")

    return report


async def _fetch_rfc_metadata(
    rfc_number: str, rfc_service: RfcService
) -> Optional[dict]:
    """Fetch RFC metadata from the RFC editor JSON record.

    Returns a dict with optional keys: obsoleted_by, updated_by, errata, once
    the record came back. Any failure is logged at WARNING and returns None,
    which the caller reads as an empty selection that is no answer. The
    refusal of RFC offline mode is not a failure: it is raised for the caller
    to report.
    """
    result: dict = {}

    try:
        data = await rfc_service.fetch_fresh_record(rfc_number)

        obs = data.get("obsoleted_by", [])
        if isinstance(obs, list) and obs:
            result["obsoleted_by"] = obs

        upd = data.get("updated_by", [])
        if isinstance(upd, list) and upd:
            result["updated_by"] = upd

        errata = data.get("errata_url")
        if errata:
            result["errata"] = [errata]

    except RfcOfflineError:
        raise
    except Exception as exc:
        logger.warning("RFC metadata fetch failed for %s: %s", rfc_number, exc)
        return None

    return result
