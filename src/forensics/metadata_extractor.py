
import json
import subprocess
from pathlib import Path


def extract_metadata(file_path: str) -> dict:
    """
    Extract metadata using ExifTool.
    Supports image, audio and video metadata.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    try:
        result = subprocess.run(
            ["exiftool", "-json", "-G1", "-a", "-s", str(path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=60
        )

        metadata = json.loads(result.stdout)

        if not metadata:
            return {
                "filename": path.name,
                "metadata": {},
                "status": "No metadata found"
            }

        return {
            "filename": path.name,
            "metadata": metadata[0],
            "status": "Metadata extracted successfully"
        }

    except FileNotFoundError:
        raise RuntimeError(
            "ExifTool is not installed or not available in PATH."
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError("Metadata extraction timed out.")

    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"ExifTool failed: {error.stderr}"
        )

    except json.JSONDecodeError:
        raise RuntimeError("Could not parse ExifTool output.")


if __name__ == "__main__":
    print("Digital Forensics - Metadata Extractor")
