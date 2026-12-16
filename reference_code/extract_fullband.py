from pathlib import Path
import os, sys, json, time, hashlib

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
H = Path(__file__).resolve().parent
F = H.parents[1]
S = F / "restart_20261125/acoustic_stage_discovery_20261126/common_area_boundaries"
sys.path.insert(0, str(S))
sys.path.insert(0, str(F / "tool2_audio_organized_20261202"))
sys.path.insert(0, str(F.parent / "tool_wear_audio_20261014/development_20261019"))
from discovery_components import load_audio
from native_flac import read
from audio_frontend import BANKS, FFTS, FS
import numpy as np
from scipy import signal

records = json.loads(
    (
        F
        / "model_continuation_20261202_round4/reference_profile_waveform/extraction_records.json"
    ).read_text()
)
keys, oldm, c, locks = load_audio()
ki = {k: i for i, k in enumerate(keys)}
rows = [r for r in records if tuple(r["key"]) in ki and 112 <= ki[tuple(r["key"])] < 784]
assert len(rows) == 672


def manual(x):
    images = []
    for nfft in FFTS:
        for ch in range(2):
            v = x[:, ch].astype(np.float32)
            v -= v.mean()
            v /= float(np.sqrt(np.mean(v * v)))
            v -= v.mean()
            _, tt, p = signal.spectrogram(
                v,
                FS,
                window="hann",
                nperseg=nfft,
                noverlap=nfft - 480,
                detrend=False,
                scaling="density",
            )
            mel = 10 * np.log10(BANKS[nfft] @ p + 1e-12)
            dest = np.linspace(tt[0], tt[-1], 40)
            images.append(np.stack([np.interp(dest, tt, row) for row in mel]))
    a = np.asarray(images, np.float32).mean(-1).astype(np.float64)
    a -= a.mean(-1, keepdims=True)
    result = []
    for n in [34, 48]:
        z = a[:, :n].copy()
        z -= z.mean(-1, keepdims=True)
        z = z.reshape(2, 2, n)
        result.append(np.stack([z.mean(1), abs(z[:, 0] - z[:, 1])], axis=1).reshape(4 * n))
    return result


start = time.monotonic()
all34 = []
all48 = []
ix = []
receipt = []
for rr in rows:
    key = tuple(rr["key"])
    i = ki[key]
    waves = []
    proof = []
    for raw in rr["source"]:
        p = Path(raw["path"])
        dg = hashlib.sha256(p.read_bytes()).hexdigest()
        assert dg == raw["FLAC_sha256"]
        pcm, fs = read(p)
        assert fs == FS and pcm.shape[1] == 1
        waves.append(pcm[:, 0])
        proof.append(dg)
    stereo = np.stack(waves, axis=1).astype(np.float64) / 32768
    offset = rr["activity_clip_frames"][0]
    guards = np.asarray(rr["guards_activity_frames"])
    low = []
    full = []
    counts = []
    for a, b in guards:
        count = min(8, max(1, int(np.floor(((b - a) / FS - 0.5) / 0.25 + 1e-7)) + 1))
        parts = []
        for s in np.linspace(a / FS, b / FS - 0.5, count):
            l = int(np.ceil(s * FS - 1e-7))
            assert a <= l and l + 24000 <= b
            parts.append(manual(stereo[offset + l : offset + l + 24000]))
        low.append(np.mean([x[0] for x in parts], axis=0))
        full.append(np.mean([x[1] for x in parts], axis=0))
        counts.append(count)
    m34 = np.r_[low[0], low[1]]
    m48 = np.r_[full[0], full[1]]
    error = float(abs(m34 - oldm[i, :272]).max())
    assert error < 1e-10, (key, error)
    all34.append(m34)
    all48.append(m48)
    ix.append(i)
    receipt.append(
        dict(key=key, index=i, lowband_parity=error, patch_count=counts, FLAC_sha256=proof)
    )
    if len(ix) % 28 == 0:
        print("FULLBAND", len(ix), "/672", round(time.monotonic() - start, 1), flush=True)
np.savez_compressed(
    H / "fullband_manual672.npz",
    indices=ix,
    manual272=np.asarray(all34),
    manual384=np.asarray(all48),
    cross352=oldm[np.asarray(ix), 272:],
    CNN3072=c[np.asarray(ix)],
)
(H / "extraction_receipt.json").write_text(
    json.dumps(
        dict(
            rows=receipt,
            max_low34_parity_error=max(r["lowband_parity"] for r in receipt),
            duration_s=time.monotonic() - start,
            raw_unchanged=True,
            CNN_forward_or_training_calls=0,
        ),
        indent=2,
    )
)
print("EXTRACTION_DONE", round(time.monotonic() - start, 1))
