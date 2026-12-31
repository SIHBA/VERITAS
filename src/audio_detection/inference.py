import json
import shutil
import subprocess
import tempfile

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from .model import create_model


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
DURATION = 6
TARGET_LENGTH = SAMPLE_RATE * DURATION

N_MELS = 80
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400

SPOOF_THRESHOLD = 0.5664907693862915

MODEL_PATH = Path("models/audio/best_audio_cnn_exp2.pth")

SUPPORTED_EXTENSIONS = {
    ".wav", ".flac", ".mp3", ".ogg",
    ".aac", ".m4a", ".wma", ".aiff", ".aif"
}


class AudioInferenceError(Exception):
    """Raised when audio cannot be processed for inference."""


class AudioDeepfakeDetector:

    def __init__(self, model_path=MODEL_PATH, device=None):

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Audio model checkpoint not found: {self.model_path}"
            )

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg is not installed or not in PATH.")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = create_model()

        state_dict = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print(f"Audio model loaded successfully on {self.device}")

    @staticmethod
    def _decode_audio(audio_path):

        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise AudioInferenceError("Audio file does not exist.")

        if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise AudioInferenceError(
                f"Unsupported audio extension: {audio_path.suffix}"
            )

        if audio_path.stat().st_size == 0:
            raise AudioInferenceError("Audio file is empty.")

        command = [
            "ffmpeg",
            "-nostdin",
            "-v", "error",
            "-i", str(audio_path),
            "-map", "0:a:0",
            "-vn",
            "-ac", "1",
            "-ar", str(SAMPLE_RATE),
            "-f", "f32le",
            "pipe:1"
        ]

        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                timeout=120
            )

        except subprocess.TimeoutExpired as error:
            raise AudioInferenceError(
                "Audio decoding timed out."
            ) from error

        except subprocess.CalledProcessError as error:
            message = error.stderr.decode(
                "utf-8", errors="replace"
            )[-500:]

            raise AudioInferenceError(
                f"FFmpeg could not decode the audio: {message}"
            ) from error

        audio = np.frombuffer(
            result.stdout,
            dtype="<f4"
        ).copy()

        if audio.size == 0:
            raise AudioInferenceError(
                "No decodable audio stream was found."
            )

        if not np.isfinite(audio).all():
            raise AudioInferenceError(
                "Audio contains invalid numerical values."
            )

        return audio

    @staticmethod
    def _preprocess_audio(audio):

        if audio.ndim != 1:
            raise AudioInferenceError(
                "Expected mono audio after decoding."
            )

        audio = audio.astype(np.float32)
        audio = np.nan_to_num(audio)

        peak = np.max(np.abs(audio))

        if peak > 0:
            audio = audio / peak

        if len(audio) < TARGET_LENGTH:
            audio = np.pad(
                audio,
                (0, TARGET_LENGTH - len(audio))
            )
        else:
            audio = audio[:TARGET_LENGTH]

        return audio

    @staticmethod
    def _generate_mel(audio):

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH,
            n_mels=N_MELS,
            power=2.0
        )

        log_mel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        return log_mel.astype(np.float32)

    def predict(self, audio_path):

        audio_path = Path(audio_path)

        try:
            decoded_audio = self._decode_audio(audio_path)

            original_duration = (
                len(decoded_audio) / SAMPLE_RATE
            )

            audio = self._preprocess_audio(decoded_audio)
            mel = self._generate_mel(audio)

            if mel.shape != (80, 601):
                raise AudioInferenceError(
                    f"Unexpected Mel shape: {mel.shape}"
                )

            if not np.isfinite(mel).all():
                raise AudioInferenceError(
                    "Generated Mel spectrogram contains invalid values."
                )

            input_tensor = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0)
            input_tensor = input_tensor.to(self.device)

            with torch.inference_mode():
                logits = self.model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)[0]

            bonafide_probability = probabilities[0].item()
            spoof_probability = probabilities[1].item()

            prediction = (
                "spoof"
                if spoof_probability >= SPOOF_THRESHOLD
                else "bonafide"
            )

            return {
                "status": "success",
                "filename": audio_path.name,
                "model": "AudioDeepfakeCNN",
                "experiment": "six_second",
                "prediction": prediction,
                "prediction_label": (
                    "Spoof" if prediction == "spoof"
                    else "Bonafide"
                ),
                "confidence": round(
                    max(
                        spoof_probability,
                        bonafide_probability
                    ) * 100,
                    2
                ),
                "probabilities": {
                    "bonafide": round(
                        bonafide_probability, 6
                    ),
                    "spoof": round(
                        spoof_probability, 6
                    )
                },
                "spoof_threshold": SPOOF_THRESHOLD,
                "audio_information": {
                    "sample_rate": SAMPLE_RATE,
                    "original_duration_seconds": round(
                        original_duration, 3
                    ),
                    "model_input_duration_seconds": DURATION,
                    "mel_shape": list(mel.shape)
                },
                "limitations": [
                    "Prediction is limited to the model's training domain.",
                    "Unseen manipulation techniques may be misclassified.",
                    "This prediction alone does not establish authenticity."
                ]
            }

        except AudioInferenceError as error:
            return {
                "status": "error",
                "filename": audio_path.name,
                "error": str(error)
            }


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Audio deepfake inference"
    )

    parser.add_argument(
        "audio_path",
        help="Path to the audio file"
    )

    parser.add_argument(
        "--output",
        help="Optional JSON output path"
    )

    args = parser.parse_args()

    detector = AudioDeepfakeDetector()
    result = detector.predict(args.audio_path)

    print(json.dumps(result, indent=4))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path.write_text(
            json.dumps(result, indent=4),
            encoding="utf-8"
        )

        print(f"\nResult saved to: {output_path}")


if __name__ == "__main__":
    main()
