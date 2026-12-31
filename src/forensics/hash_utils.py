
import hashlib
from pathlib import Path


def calculate_sha256(file_path: str) -> str:
    """
    Calculate the SHA-256 hash of a file.
    Reads the file in chunks to support large files.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


if __name__ == "__main__":
    print("SHA-256 Forensic Hashing Module")



def verify_sha256(file_path: str, original_hash: str) -> dict:
    """
    Verify file integrity by comparing its current
    SHA-256 hash with the original recorded hash.
    """

    current_hash = calculate_sha256(file_path)

    is_match = current_hash.lower() == original_hash.lower()

    return {
        "original_hash": original_hash,
        "current_hash": current_hash,
        "integrity_verified": is_match,
        "status": "INTEGRITY VERIFIED" if is_match
                  else "INTEGRITY COMPROMISED"
    }
