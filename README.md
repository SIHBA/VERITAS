# VERITAS
### Explainable Multimodal Deepfake Detection and Digital Forensics Framework

VERITAS is a research-oriented application for analysing the authenticity of images, audio recordings and videos. It combines deep-learning-based detection with digital forensic techniques and evidence integrity mechanisms.

## Key Features

- **Image Analysis:** ResNet18-based image deepfake detection.
- **Audio Analysis:** CNN-based audio deepfake detection.
- **Video Analysis:** Frame-based video analysis and prediction aggregation.
- **Forensic Evidence:** Evidence record creation and management.
- **SHA-256 Hashing:** Cryptographic file integrity verification.
- **Error Level Analysis:** Additional image forensic examination.
- **Grad-CAM:** Visual explanation of image model predictions.
- **Unified Reports:** Structured JSON forensic reports.
- **Web Dashboard:** Separate analysis modules, evidence registry, settings and help pages.

## Architecture

VERITAS uses independent detection pipelines for each media modality.

```text
                    VERITAS Dashboard
                           |
                     FastAPI Backend
                           |
                    Media Upload
                           |
                  File Validation
                           |
                 Evidence Generation
                    (SHA-256 Hash)
                           |
          +----------------+----------------+
          |                |                |
     Image Analysis   Audio Analysis   Video Analysis
       ResNet18        Audio CNN       Frame Analysis
          |                |                |
          +----------------+----------------+
                           |
                  Forensic Examination
                           |
                   Unified JSON Report
                           |
                    Evidence Registry
