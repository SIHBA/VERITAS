
import librosa
import numpy as np
import soundfile as sf

from pathlib import Path


TARGET_SAMPLE_RATE = 16000
TARGET_DURATION = 4
TARGET_LENGTH = TARGET_SAMPLE_RATE * TARGET_DURATION


def preprocess_audio(audio_path):

    # Load audio
    audio, sample_rate = sf.read(audio_path)

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Resample if necessary
    if sample_rate != TARGET_SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=TARGET_SAMPLE_RATE
        )

    # Convert to float32
    audio = audio.astype(np.float32)

    # Handle invalid values
    audio = np.nan_to_num(audio)

    # Normalize amplitude
    peak = np.max(np.abs(audio))

    if peak > 0:
        audio = audio / peak

    # Pad or truncate to fixed duration
    if len(audio) < TARGET_LENGTH:

        audio = np.pad(
            audio,
            (0, TARGET_LENGTH - len(audio))
        )

    else:
        audio = audio[:TARGET_LENGTH]

    return audio


def generate_mel_spectrogram(audio):

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=TARGET_SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=80,
        power=2.0
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return log_mel.astype(np.float32)


def save_processed_audio(audio_path, output_path):

    audio = preprocess_audio(audio_path)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        output_path,
        audio,
        TARGET_SAMPLE_RATE
    )

    return audio


if __name__ == "__main__":

    manifest_path = Path(
        "datasets/processed/audio_manifest.csv"
    )

    import pandas as pd

    df = pd.read_csv(manifest_path)

    sample_path = df.iloc[0]["audio_path"]

    audio = preprocess_audio(sample_path)
    mel = generate_mel_spectrogram(audio)

    print("Audio preprocessing successful!")
    print("Audio shape:", audio.shape)
    print("Sample rate:", TARGET_SAMPLE_RATE)
    print("Duration:", len(audio) / TARGET_SAMPLE_RATE)
    print("Mel spectrogram shape:", mel.shape)
    print("Mel data type:", mel.dtype)
