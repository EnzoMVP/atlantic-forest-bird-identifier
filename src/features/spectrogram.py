import librosa
import numpy as np

SR = 22050
N_FFT = 2048
HOP = 512
N_MELS = 128
FMIN = 500
FMAX = 11000
WIN = 130
STEP = 65


def compute_windows(audio_path):
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    S_db = librosa.power_to_db(S, ref=np.max)
    background = np.median(S_db, axis=1, keepdims=True)
    clean = np.maximum(S_db - background, 0)

    starts = list(range(0, clean.shape[1] - WIN + 1, STEP))
    if not starts:
        return None
    windows = np.stack([clean[:, s:s + WIN] for s in starts])
    start_seconds = np.array([s * HOP / SR for s in starts])
    return windows, start_seconds