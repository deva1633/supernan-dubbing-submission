# 🎬 Supernan Hindi Dubbing Pipeline

> **"The Golden 15 Seconds"** — A modular Python pipeline for AI-powered Hindi dubbing with voice cloning and lip sync.

---

## Pipeline Architecture

```
Input Video
     │
     ▼
[Step 1] Extract 15s segment ──────── ffmpeg
     │
     ▼
[Step 2] Transcribe audio ─────────── OpenAI Whisper (medium)
     │
     ▼
[Step 3] Translate → Hindi ────────── Helsinki-NLP / IndicTrans2
     │
     ▼
[Step 4] Voice Clone + TTS ────────── Coqui XTTS-v2
     │
     ▼
[Step 5] Align audio duration ──────── librosa / ffmpeg atempo
     │
     ▼
[Step 6] Lip-sync ──────────────────── Wav2Lip (GAN checkpoint)
     │
     ▼
[Step 7] Face restoration ──────────── GFPGAN (optional)
     │
     ▼
Output: final_dubbed.mp4
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- ffmpeg installed (`brew install ffmpeg` or `sudo apt install ffmpeg`)
- 8GB RAM minimum (16GB recommended)
- GPU strongly recommended for Step 4 & 6

### 1. Clone this repo
```bash
git clone https://github.com/YOUR_USERNAME/supernan-dubbing
cd supernan-dubbing
```

### 2. Run setup script (installs everything)
```bash
bash setup.sh
```

### 3. Download Wav2Lip checkpoint manually
The Wav2Lip GAN checkpoint must be downloaded from the [official Wav2Lip repo](https://github.com/Rudrabha/Wav2Lip#getting-the-weights):
- Download `wav2lip_gan.pth`
- Place it at: `Wav2Lip/checkpoints/wav2lip_gan.pth`

### 4. Run the pipeline
```bash
# Process 0:15–0:30 segment
python dub_video.py --input video.mp4 --start 15 --end 30 --output final_dubbed.mp4

# With face restoration (recommended for submission)
python dub_video.py --input video.mp4 --start 15 --end 30 --output final_dubbed.mp4 --restore_face

# Skip lip-sync (fast test of just audio)
python dub_video.py --input video.mp4 --start 15 --end 30 --output test_audio.mp4 --skip_lipsync

# Use large Whisper model (better transcription, needs more RAM)
python dub_video.py --input video.mp4 --start 15 --end 30 --whisper_model large-v3
```

---

## All Dependencies

| Package | Purpose | License |
|---------|---------|---------|
| `openai-whisper` | Speech transcription | MIT |
| `transformers` | Helsinki/IndicTrans2 translation | Apache 2.0 |
| `TTS` (Coqui) | XTTS-v2 voice cloning & Hindi TTS | MPL 2.0 |
| `librosa` | Audio time-stretching | ISC |
| `soundfile` | Audio I/O | BSD |
| `gfpgan` | Face restoration | Apache 2.0 |
| `opencv-python` | Frame extraction | Apache 2.0 |
| `Wav2Lip` | Lip sync (cloned repo) | Research only |
| `ffmpeg` | Video/audio processing | LGPL |

---

## Estimated Cost Per Minute (at Scale)

| Resource | Free Tier | Paid GPU |
|----------|-----------|----------|
| Transcription (Whisper) | $0 (self-hosted) | $0 |
| Translation (Helsinki-NLP) | $0 (self-hosted) | $0 |
| TTS / Voice Clone (XTTS-v2) | $0 (self-hosted) | $0 |
| Lip Sync (Wav2Lip) | ~2 min per 15s on T4 | ~10s on A100 |
| Face Restore (GFPGAN) | ~1 min per 15s on T4 | ~5s on A100 |
| **Total cloud cost (A100)** | — | **~$0.05/min of video** |

Using Google Colab free T4 GPU: ~₹0 for short clips.
Using Vast.ai A100 for 500hrs: ~$150 total (~₹12,500).

---

## How to Scale to 500 Hours of Video Overnight

With a budget, the architecture would change to:

1. **Job Queue**: Push each video segment as a job to a Redis/SQS queue
2. **Worker Fleet**: Spin up 50× A100 instances on Vast.ai (~$2/hr each)
3. **Parallel Processing**: Each worker picks a job, processes 1 segment, writes output to S3
4. **Batching**: Group 4 segments per worker to amortize model load time
5. **Estimated time**: 500hrs × 60 = 30,000 min ÷ 50 workers = 600 min = **10 hours**
6. **Cost**: 50 workers × 10hrs × $2 = **$1,000** (~₹83,000)

For truly long-form video:
- Split audio into silence-based chunks (not fixed time) using `librosa.effects.split()`
- Process chunks in parallel
- Rejoin with crossfade to eliminate seam artifacts

---

## Known Limitations

1. **Wav2Lip mouth blur**: The GAN checkpoint reduces this vs the base model, and GFPGAN post-processing helps further. VideoReTalking produces better full-face results.
2. **XTTS-v2 Hindi accent**: Occasionally sounds slightly non-native. IndicTTS (IIT Madras) would be more natural for Indian audiences.
3. **Hindi is longer than English**: Time-stretching beyond 1.3× degrades naturalness. Ideally, TTS sentences are shortened to fit.
4. **No word-level sync**: Wav2Lip syncs to the full audio waveform, not word-by-word. VideoReTalking with phoneme-level features would be better.
5. **CPU-only is slow**: Whisper medium on CPU takes ~3min for a 15s clip. GPU reduces this to ~10s.

---

## What I'd Improve With More Time

- [ ] Switch Wav2Lip → **VideoReTalking** for better full-face coherence
- [ ] Add **phoneme-level timing** to align each Hindi word to original English timestamps
- [ ] Use **IndicTTS** (IIT Madras) instead of XTTS for more natural Hindi accent
- [ ] Add **background music/noise separation** (Demucs) before TTS so voice clone doesn't include background noise
- [ ] Build a **Streamlit UI** for non-technical users
- [ ] Add **CodeFormer** as alternative to GFPGAN (better on blurry inputs)
- [ ] **Subtitle generation** as a byproduct (free from Whisper segments)

---

## Folder Structure

```
supernan-dubbing/
├── dub_video.py          # Main pipeline entry point
├── setup.sh              # One-click setup
├── requirements.txt      # Python dependencies
├── README.md
├── utils/
│   ├── extractor.py      # Step 1-2: ffmpeg segment + audio extraction
│   ├── transcriber.py    # Step 2: Whisper transcription
│   ├── translator.py     # Step 3: EN→HI translation
│   ├── tts.py            # Step 4: XTTS-v2 voice cloning
│   ├── aligner.py        # Step 5: Audio duration alignment
│   ├── lipsync.py        # Step 6: Wav2Lip inference
│   └── enhancer.py       # Step 7: GFPGAN face restoration
├── workspace/            # Auto-created, intermediate files
└── Wav2Lip/              # Cloned by setup.sh
```
