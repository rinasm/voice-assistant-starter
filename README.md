# Malayalam Voice Assistant 🔥🎙️

A voice assistant that speaks fluent Malayalam, built with a multi-provider streaming architecture. Supports both local and cloud-based STT/TTS with Claude as the brain.

## Architecture

The system supports two pipelines, switchable via a single config change:

### Local Pipeline
```
Mic → WebRTC VAD → IndicConformer STT (local) → Claude API → IndicF5 TTS (local) → Speaker
```
- Fully offline STT + TTS (only the LLM needs internet)
- IndicF5 supports voice cloning from a 4-second reference audio
- Best for privacy, but slower on CPU (~6s/chunk TTS generation)

### Cloud Pipeline (Recommended)
```
Mic → WebRTC VAD → Cloud STT → Claude Sonnet (streaming) → Cloud TTS → Speaker (SSE)
```
- Streaming sentence chunking: LLM tokens stream → sentence boundary detection (45 char min) → TTS fires per chunk → audio delivered via SSE
- Next chunk generates while current chunk plays — zero gaps
- First audio in ~7 seconds, continuous playback after

### Supported Providers

| Component | Provider | Avg Latency | Notes |
|-----------|----------|-------------|-------|
| **STT** | ai4bharat IndicConformer (local) | ~2-3s | Offline, 21 Indic languages |
| **STT** | Sarvam AI saaras:v3 | ~0.9s | Fast, accurate |
| **STT** | ElevenLabs Scribe v1 | ~1.2s | Multilingual |
| **TTS** | ai4bharat IndicF5 (local) | ~6s/chunk | Voice cloning, slow on CPU |
| **TTS** | Microsoft Edge TTS | ~1-2s/chunk | Free, robotic |
| **TTS** | Sarvam AI bulbul:v3 (WebSocket) | ~1.8s/chunk | Fast, flat tone |
| **TTS** | ElevenLabs v3 | ~1.5s/chunk | Near-human with emotion tags |
| **LLM** | Claude Sonnet 4 | ~3-5s | Best Malayalam quality |

## Features

- **Multi-provider switching** — swap between local/cloud STT and TTS with one config change
- **Streaming TTS pipeline** — sentence-chunked generation with overlapped playback
- **Voice cloning** — clone any voice with a short reference audio (IndicF5)
- **Emotion tags** — ElevenLabs supports (happy), (sad), (whispering), (laughing) etc.
- **WebRTC VAD** — voice activity detection for hands-free operation
- **Persistent TTS daemon** — keeps local IndicF5 model warm to skip 12s load time
- **Flask web server** — REST + SSE API for frontend integration

## Setup

```bash
# Create conda environment
conda create -n voice-assistant python=3.10 -y
conda activate voice-assistant

# Install dependencies
pip install -r requirements.txt

# Install AI4Bharat NeMo (for local STT)
git clone https://github.com/AI4Bharat/NeMo.git deps/NeMo
cd deps/NeMo && git checkout nemo-v2 && bash reinstall.sh && cd ../..

# Install IndicF5 (for local TTS)
pip install git+https://github.com/ai4bharat/IndicF5.git
```

## Configuration

Copy and edit `config/default.yaml`:

```yaml
# Switch provider: "sarvam", "elevenlabs", or "edge"
provider: "elevenlabs"

sarvam:
  api_key: "your_key"
  speaker: "priya"
  tts_model: "bulbul:v3"
  stt_model: "saaras:v3"

elevenlabs:
  api_key: "your_key"
  voice_id: "your_voice_id"
  model_id: "eleven_v3"

brain:
  models:
    quick: "claude-sonnet-4-20250514"
    think: "claude-sonnet-4-20250514"
    deep: "claude-opus-4-6"
  max_tokens: 500
```

Set your API keys:
```bash
export ANTHROPIC_API_KEY=your_key_here
```

## Running

```bash
# Web server (recommended — supports streaming)
python src/server.py

# CLI mode (local pipeline only)
python src/main.py
```

The web server runs on port 5250 by default.

## Project Structure

```
├── src/
│   ├── server.py        # Flask web server (REST + SSE streaming)
│   ├── main.py          # CLI voice loop
│   ├── brain.py         # Claude conversation engine
│   ├── stt.py           # IndicConformer STT wrapper
│   ├── tts.py           # TTS wrapper (Edge/IndicF5)
│   ├── tts_daemon.py    # Persistent IndicF5 daemon (keeps model warm)
│   ├── tts_worker.py    # Standalone TTS worker
│   ├── audio.py         # Mic input / speaker output / VAD
│   └── config.py        # Configuration loader
├── config/
│   └── default.yaml     # Provider config, prompts, audio settings
├── prompts/             # Reference audio for voice cloning
├── requirements.txt
└── README.md
```

## Languages Supported

**STT:** Hindi, English + 20 Indic languages (per-language models)
**TTS:** Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu

## License

MIT
