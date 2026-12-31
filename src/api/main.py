import json
import logging
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from src.forensics.unified_analysis import analyze_media


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 500 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

UPLOAD_DIR = Path(tempfile.gettempdir()) / "multimodal_forensics_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Multimodal Deepfake Detection and Digital Forensics API",
    description=(
        "API for image, audio and video authenticity analysis "
        "with forensic evidence acquisition."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Multimodal Deepfake Detection API",
        "version": "1.0.0",
        "supported_modalities": ["image", "audio", "video"],
    }


@app.post("/api/analyze")
async def analyze_uploaded_media(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    original_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    if not original_filename or original_filename in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    temporary_directory = None
    temporary_path = None
    total_bytes = 0

    try:
        temporary_directory = tempfile.TemporaryDirectory(
            prefix="upload_",
            dir=UPLOAD_DIR,
        )
        temporary_path = Path(temporary_directory.name) / original_filename

        with temporary_path.open("wb") as temporary_file:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 500 MB upload limit.",
                    )

                temporary_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        logger.info(
            "Received upload: %s (%s bytes)",
            file.filename,
            total_bytes,
        )

        result = await run_in_threadpool(
            analyze_media,
            temporary_path,
        )

        result["filename"] = Path(file.filename).name

        if result.get("status") == "analysis_error":
            logger.error(
                "Analysis failed for %s: %s",
                file.filename,
                result.get("error"),
            )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Unexpected upload or analysis error")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during analysis.",
        ) from error

    finally:
        await file.close()

        if temporary_directory is not None:
            temporary_directory.cleanup()


@app.get("/api/evidence")
async def list_evidence_records():
    """Return saved forensic evidence records, newest first."""

    evidence_dir = Path("results/evidence")
    reports_dir = Path("results/reports")

    if not evidence_dir.exists():
        return {"count": 0, "records": []}

    records = []

    for record_path in evidence_dir.glob("*.json"):
        try:
            with record_path.open("r", encoding="utf-8") as record_file:
                evidence = json.load(record_file)

            evidence_id = evidence.get("evidence_id", record_path.stem)
            report_path = reports_dir / f"unified_{evidence_id}.json"

            records.append({
                "evidence_id": evidence_id,
                "filename": evidence.get("filename", "Unknown"),
                "modality": evidence.get("file_category", "Unknown"),
                "sha256": evidence.get("sha256", ""),
                "acquisition_timestamp": evidence.get("acquisition_timestamp"),
                "integrity_status": evidence.get("integrity_status", "Unknown"),
                "file_size_bytes": evidence.get("file_size_bytes", 0),
                "validation_status": evidence.get("validation", {}).get(
                    "validation_status", "Unknown"
                ),
                "report_available": report_path.is_file(),
            })

        except (OSError, json.JSONDecodeError, AttributeError) as error:
            logger.warning("Could not read evidence record %s: %s", record_path, error)

    records.sort(
        key=lambda item: item.get("acquisition_timestamp") or "",
        reverse=True,
    )

    return {"count": len(records), "records": records}


@app.get("/api/evidence/{evidence_id}/report")
async def get_evidence_report(evidence_id: str):
    """Retrieve the saved unified report for an evidence record."""

    try:
        validated_id = str(uuid.UUID(evidence_id))
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid evidence ID.",
        ) from error

    report_path = (
        Path("results/reports") /
        f"unified_{validated_id}.json"
    )

    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Unified report not found for this evidence record.",
        )

    try:
        with report_path.open("r", encoding="utf-8") as report_file:
            return json.load(report_file)
    except (OSError, json.JSONDecodeError) as error:
        logger.exception("Could not read report %s", report_path)
        raise HTTPException(
            status_code=500,
            detail="Could not read the saved forensic report.",
        ) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
