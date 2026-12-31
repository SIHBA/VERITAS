
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.forensics.file_validator import validate_file
from src.forensics.hash_utils import calculate_sha256
from src.forensics.metadata_extractor import extract_metadata


def create_evidence_record(file_path: str) -> dict:
    """
    Create a forensic evidence record for an image,
    audio or video file.
    """

    path = Path(file_path)

    # Step 1: Validate the input file
    validation = validate_file(str(path))

    # Step 2: Calculate SHA-256 hash
    file_hash = calculate_sha256(str(path))

    # Step 3: Extract metadata
    metadata_result = extract_metadata(str(path))

    # Step 4: Generate evidence record
    evidence = {
        "evidence_id": str(uuid.uuid4()),
        "filename": path.name,
        "original_path": str(path.resolve()),
        "file_category": validation["category"],
        "file_size_bytes": validation["size_bytes"],
        "file_size_mb": validation["size_mb"],
        "sha256": file_hash,
        "validation": validation,
        "metadata": metadata_result,
        "acquisition_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "integrity_status": "Hash recorded at intake"
    }

    return evidence


def save_evidence_record(evidence: dict) -> Path:
    """Save evidence record as a JSON file."""

    output_dir = Path("results/evidence")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{evidence['evidence_id']}.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(evidence, file, indent=4, ensure_ascii=False)

    return output_file


if __name__ == "__main__":
    print("Digital Forensics - Evidence Manager")
