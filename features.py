import numpy as np
import librosa

SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.5  # causal lookback window before pause_start
HOP_LENGTH = 160

FEATURE_NAMES = ["energy_slope", "last_rms_db", "energy_mean_db", "energy_ratio_300_700","voiced_fraction", "pitch_slope", "last_pitch_hz", "pitch_range_hz", "pitch_std","tail_pitch_slope", "final_voiced_duration","zcr_last","speaking_rate",
    "centroid_mean", "centroid_last", "centroid_slope","turn_so_far", "window_duration"]


def load_causal_window(wav_path, pause_start, window_seconds=WINDOW_SECONDS, sr=SAMPLE_RATE):
    """Load ONLY audio up to pause_start. Never touches audio after it."""
    audio, _ = librosa.load(wav_path, sr=sr, mono=True)
    end_sample = int(pause_start * sr)
    start_sample = max(0, end_sample - int(window_seconds * sr))
    return audio[start_sample:end_sample]


def _energy_window_db(audio, sr, seconds):
    """Mean RMS-dB over the last `seconds` of audio (or less if unavailable)."""
    num_samples = int(seconds * sr)
    if len(audio) >= num_samples:
        segment = audio[-num_samples:]
    else:
        segment = audio

    if len(segment) < 32:
        return -80.0

    rms = librosa.feature.rms(y=segment, frame_length=min(512, len(segment)), hop_length=HOP_LENGTH)[0]
    return float(librosa.amplitude_to_db(rms + 1e-6).mean())


def extract_energy_features(audio):
    rms = librosa.feature.rms(y=audio, frame_length=512, hop_length=HOP_LENGTH)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-6)
    num_frames = len(rms_db)

    if num_frames > 3:
        frame_idx = np.arange(num_frames)
        energy_slope = np.polyfit(frame_idx, rms_db, 1)[0]
    else:
        energy_slope = 0.0

    if num_frames >= 5:
        last_rms_db = rms_db[-5:].mean()
    else:
        last_rms_db = rms_db.mean()

    energy_mean_db = rms_db.mean()

    energy_300ms = _energy_window_db(audio, SAMPLE_RATE, 0.3)
    energy_700ms = _energy_window_db(audio, SAMPLE_RATE, 0.7)
    energy_ratio_300_700 = energy_300ms - energy_700ms  # sharp negative = sentence-final decay

    return energy_slope, last_rms_db, energy_mean_db, energy_ratio_300_700


def _final_voiced_run_duration(voiced_flag, hop_length, sr):
    """Length of the last voiced run, skipping trailing unvoiced frames first
    (pyin often marks the last 1-3 frames unvoiced even right after real speech)."""
    if voiced_flag is None or len(voiced_flag) == 0:
        return 0.0

    voiced = np.nan_to_num(voiced_flag.astype(float))
    frame_idx = len(voiced) - 1

    while frame_idx >= 0 and voiced[frame_idx] == 0:
        frame_idx -= 1

    voiced_frame_count = 0
    while frame_idx >= 0 and voiced[frame_idx] == 1:
        voiced_frame_count += 1
        frame_idx -= 1

    return voiced_frame_count * hop_length / sr


def extract_pitch_features(audio):
    try:
        pitch_track, voiced_flag, _ = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C6'),
            sr=SAMPLE_RATE,
            frame_length=1024,
            hop_length=HOP_LENGTH,
        )
    except Exception:
        pitch_track = np.array([np.nan])
        voiced_flag = np.array([False])

    if len(voiced_flag) > 0:
        voiced_fraction = np.nanmean(voiced_flag.astype(float))
    else:
        voiced_fraction = 0.0

    if pitch_track is not None:
        voiced_pitch = pitch_track[~np.isnan(pitch_track)]
    else:
        voiced_pitch = np.array([])

    if len(voiced_pitch) > 3:
        frame_idx = np.arange(len(voiced_pitch))
        pitch_slope = np.polyfit(frame_idx, voiced_pitch, 1)[0]
        last_pitch_hz = voiced_pitch[-3:].mean()
        pitch_range_hz = voiced_pitch.max() - voiced_pitch.min()
        pitch_std = voiced_pitch.std()
    else:
        pitch_slope = 0.0
        last_pitch_hz = 0.0
        pitch_range_hz = 0.0
        pitch_std = 0.0

    if len(voiced_pitch) > 3:
        tail_length = max(3, len(voiced_pitch) // 3)
        tail_pitch = voiced_pitch[-tail_length:]
        tail_pitch_slope = np.polyfit(np.arange(len(tail_pitch)), tail_pitch, 1)[0]
    else:
        tail_pitch_slope = 0.0

    final_voiced_duration = _final_voiced_run_duration(voiced_flag, HOP_LENGTH, SAMPLE_RATE)

    return pitch_slope, last_pitch_hz, pitch_range_hz, pitch_std, tail_pitch_slope, voiced_fraction, final_voiced_duration


def extract_spectral_features(audio):
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=512, hop_length=HOP_LENGTH)[0]
    if len(zcr) >= 5:
        zcr_last = zcr[-5:].mean()
    else:
        zcr_last = zcr.mean()

    onset_env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)
    duration = len(audio) / SAMPLE_RATE
    if duration > 0:
        speaking_rate = len(onsets) / duration
    else:
        speaking_rate = 0.0

    centroid = librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE, hop_length=HOP_LENGTH)[0]
    centroid_mean = centroid.mean()
    if len(centroid) >= 5:
        centroid_last = centroid[-5:].mean()
    else:
        centroid_last = centroid.mean()

    if len(centroid) > 3:
        frame_idx = np.arange(len(centroid))
        centroid_slope = np.polyfit(frame_idx, centroid, 1)[0]
    else:
        centroid_slope = 0.0

    return zcr_last, speaking_rate, centroid_mean, centroid_last, centroid_slope


def extract_features(wav_path, pause_start):
    audio = load_causal_window(wav_path, pause_start)

    if len(audio) < int(0.2 * SAMPLE_RATE):
        return np.zeros(len(FEATURE_NAMES))

    energy_slope, last_rms_db, energy_mean_db, energy_ratio_300_700 = extract_energy_features(audio)

    (pitch_slope, last_pitch_hz, pitch_range_hz, pitch_std,
     tail_pitch_slope, voiced_fraction, final_voiced_duration) = extract_pitch_features(audio)

    zcr_last, speaking_rate, centroid_mean, centroid_last, centroid_slope = extract_spectral_features(audio)

    turn_so_far = pause_start
    window_duration = len(audio) / SAMPLE_RATE

    return np.array([
        energy_slope, last_rms_db, energy_mean_db, energy_ratio_300_700,
        voiced_fraction, pitch_slope, last_pitch_hz, pitch_range_hz, pitch_std,
        tail_pitch_slope, final_voiced_duration,
        zcr_last,
        speaking_rate,
        centroid_mean, centroid_last, centroid_slope,
        turn_so_far, window_duration,
    ])

