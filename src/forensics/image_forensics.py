from pathlib import Path

from src.forensics.evidence_manager import (
    create_evidence_record,
    save_evidence_record
)
from src.forensics.ela_analyzer import analyze_ela


class ImageForensicsError(Exception):
    """Raised when image forensic analysis fails."""


def analyze_image_forensics(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise ImageForensicsError(
            f"Image does not exist: {image_path}"
        )

    try:
        # Capture original evidence before analysis.
        evidence = create_evidence_record(str(image_path))
        evidence_path = save_evidence_record(evidence)

        # Perform ELA without modifying the original.
        ela_result = analyze_ela(image_path)

        return {
            "status": "success",
            "filename": image_path.name,
            "evidence": {
                "evidence_id": evidence["evidence_id"],
                "sha256": evidence["sha256"],
                "file_category": evidence["file_category"],
                "file_size_bytes": evidence["file_size_bytes"],
                "acquisition_timestamp": evidence[
                    "acquisition_timestamp"
                ],
                "integrity_status": evidence["integrity_status"],
                "record_path": str(evidence_path)
            },
            "validation": evidence["validation"],
            "metadata": evidence["metadata"],
            "ela_analysis": ela_result,
            "interpretation_notes": [
                "Metadata availability does not establish authenticity.",
                "SHA-256 records file identity and supports later integrity comparison.",
                "ELA differences are not conclusive proof of manipulation.",
                "Forensic indicators should be interpreted together with model results."
            ]
        }

    except Exception as error:
        raise ImageForensicsError(
            f"Image forensic analysis failed: {error}"
        ) from error
