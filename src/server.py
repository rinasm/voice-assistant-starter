"""Web API server for voice assistant — multi-provider with streaming."""

import os
import sys
import re
import time
import uuid
import json
import base64
import asyncio
import tempfile
import requests as http_requests
import soundfile as sf
from pathlib import Path
from flask import Flask, request, jsonify, send_file, Response, stream_with_context
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))
from config import load_config

WEB_DIR = Path(__file__).parent.parent / "web"
ROOT_DIR = Path(__file__).parent.parent

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="")
CORS(app)

import threading

brain = None
config = None
provider = None  # "edge", "indicf5", "sarvam", "elevenlabs"
local_stt = None  # lazy-loaded IndicConformer
local_tts = None  # lazy-loaded IndicF5
_local_stt_lock = threading.Lock()
_local_tts_lock = threading.Lock()

TEMP_DIR = Path(tempfile.gettempdir()) / "voice-assistant"
TEMP_DIR.mkdir(exist_ok=True)

EMOTION_TAG_RE = re.compile(r'\([^)]{2,30}\)\s*')
# Strip emojis and other non-speech characters that break Sarvam TTS
EMOJI_RE = re.compile(
    r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF'
    r'\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251'
    r'\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF'
    r'\U00002600-\U000026FF\U0000FE00-\U0000FE0F\U0000200D]+', re.UNICODE)

def strip_emotion_tags(text: str) -> str:
    return EMOTION_TAG_RE.sub('', text).strip()

def strip_emojis(text: str) -> str:
    return EMOJI_RE.sub('', text).strip()


def init_models():
    global brain, config, provider
    config = load_config()
    provider = config.get("provider", "sarvam")

    brain_cfg = config["brain"]
    system_prompt = brain_cfg.get("system_prompt", "")
    if provider == "elevenlabs":
        emotion_prompt = brain_cfg.get("elevenlabs_emotion_prompt", "")
        if emotion_prompt:
            system_prompt = system_prompt.rstrip() + "\n\n" + emotion_prompt
    brain_cfg["system_prompt"] = system_prompt

    from brain import ClaudeBrain
    brain = ClaudeBrain(config)
    brain.load()

    if provider == "sarvam":
        speaker = config.get("sarvam", {}).get("speaker", "priya")
        print(f"🔊 Sarvam TTS: bulbul:v3 WebSocket streaming, speaker={speaker}")
        print(f"🎤 Sarvam STT: saaras:v3")
    elif provider == "edge":
        voice = config.get("tts", {}).get("edge_voice", "ml-IN-SobhanaNeural")
        print(f"🔊 Edge TTS: {voice}")
        print(f"🎤 IndicConformer STT (lazy-loaded on first request)")
    elif provider == "indicf5":
        print(f"🔊 IndicF5 TTS (lazy-loaded)")
        print(f"🎤 IndicConformer STT (lazy-loaded on first request)")
    else:
        voice_id = config.get("elevenlabs", {}).get("voice_id", "")
        print(f"🔊 ElevenLabs TTS: eleven_v3, voice={voice_id}")
        print(f"🎤 ElevenLabs STT: scribe_v1")
        print(f"🎭 Emotion tags: enabled")

    print(f"\n🔥 Server ready! (provider={provider})\n")


# ─── Sarvam WebSocket TTS (streaming) ───────────────────────────────────

def _sarvam_ws_config():
    """Common Sarvam WS config message."""
    cfg = config.get("sarvam", {})
    return {
        "type": "config",
        "data": {
            "speaker": cfg.get("speaker", "priya"),
            "target_language_code": "ml-IN",
            "speech_sample_rate": 24000,
            "output_audio_codec": "wav",
        }
    }, cfg


def sarvam_tts_ws_collect(text: str, output_path: str) -> float:
    """Generate TTS via Sarvam WebSocket — collect all chunks into WAV file."""
    import websockets

    config_msg, cfg = _sarvam_ws_config()

    async def _gen():
        uri = "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"
        headers = {"Api-Subscription-Key": cfg["api_key"]}

        async with websockets.connect(uri, additional_headers=headers) as ws:
            await ws.send(json.dumps(config_msg))
            await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
            await ws.send(json.dumps({"type": "flush"}))

            audio_parts = []
            while True:
                msg = await asyncio.wait_for(ws.recv(), timeout=15)
                data = json.loads(msg)
                if data.get("type") == "audio" and "data" in data:
                    audio_parts.append(base64.b64decode(data["data"]["audio"]))
                elif data.get("type") == "event":
                    break
                elif data.get("type") == "error":
                    raise RuntimeError(f"Sarvam WS error: {data}")

            return b"".join(audio_parts)

    audio_bytes = asyncio.run(_gen())
    with open(output_path, "wb") as f:
        f.write(audio_bytes)

    d, sr = sf.read(output_path)
    return len(d) / sr


def sarvam_tts_ws_stream(text: str) -> str:
    """Stream TTS via Sarvam WebSocket. Returns single base64 WAV string (all chunks combined)."""
    import websockets

    config_msg, cfg = _sarvam_ws_config()

    async def _gen():
        uri = "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"
        headers = {"Api-Subscription-Key": cfg["api_key"]}

        async with websockets.connect(uri, additional_headers=headers) as ws:
            await ws.send(json.dumps(config_msg))
            await ws.send(json.dumps({"type": "text", "data": {"text": text}}))
            await ws.send(json.dumps({"type": "flush"}))

            raw_parts = []
            while True:
                msg = await asyncio.wait_for(ws.recv(), timeout=15)
                data = json.loads(msg)
                if data.get("type") == "audio" and "data" in data:
                    raw_parts.append(base64.b64decode(data["data"]["audio"]))
                elif data.get("type") == "event":
                    break
                elif data.get("type") == "error":
                    raise RuntimeError(f"Sarvam WS error: {data}")

            return base64.b64encode(b"".join(raw_parts)).decode()

    return asyncio.run(_gen())


# ─── REST fallbacks ─────────────────────────────────────────────────────

def _sarvam_tts_rest(text: str, output_path: str) -> float:
    cfg = config.get("sarvam", {})
    resp = http_requests.post(
        "https://api.sarvam.ai/text-to-speech",
        headers={"api-subscription-key": cfg["api_key"], "Content-Type": "application/json"},
        json={"text": text, "target_language_code": "ml-IN", "model": "bulbul:v3",
              "speaker": cfg.get("speaker", "priya"), "speech_sample_rate": 24000},
    )
    resp.raise_for_status()
    audio_bytes = base64.b64decode(resp.json()["audios"][0])
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    d, sr = sf.read(output_path)
    return len(d) / sr


def _sarvam_stt(audio_path: str) -> str:
    cfg = config.get("sarvam", {})
    with open(audio_path, "rb") as f:
        resp = http_requests.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": cfg["api_key"]},
            files={"file": ("audio.wav", f, "audio/wav")},
            data={"model": "saaras:v3", "language_code": "ml-IN"},
        )
    resp.raise_for_status()
    return resp.json().get("transcript", "")


def _elevenlabs_tts(text: str, output_path: str) -> float:
    cfg = config.get("elevenlabs", {})
    resp = http_requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{cfg['voice_id']}/stream",
        headers={"xi-api-key": cfg["api_key"], "Content-Type": "application/json"},
        json={"text": text, "model_id": "eleven_v3", "language_code": "ml", "output_format": "mp3_44100_128"},
        stream=True,
    )
    resp.raise_for_status()
    with open(output_path, "wb") as f:
        for chunk in resp.iter_content(4096):
            if chunk:
                f.write(chunk)
    d, sr = sf.read(output_path)
    return len(d) / sr


def _elevenlabs_stt(audio_path: str) -> str:
    cfg = config.get("elevenlabs", {})
    with open(audio_path, "rb") as f:
        resp = http_requests.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": cfg["api_key"]},
            files={"file": ("audio.wav", f, "audio/wav")},
            data={"model_id": "scribe_v1", "language_code": "ml"},
        )
    resp.raise_for_status()
    return resp.json().get("text", "")


# ─── Edge TTS ───────────────────────────────────────────────────────────

def _edge_tts(text: str, output_path: str) -> float:
    """Generate TTS via Microsoft Edge TTS (local, free)."""
    import edge_tts

    tts_cfg = config.get("tts", {})
    voice = tts_cfg.get("edge_voice", "ml-IN-SobhanaNeural")
    rate = tts_cfg.get("edge_rate", "-10%")

    async def _gen():
        communicate = edge_tts.Communicate(text, voice, rate=rate)
        await communicate.save(output_path)

    asyncio.run(_gen())
    d, sr = sf.read(output_path)
    return len(d) / sr


def _edge_tts_stream(text: str) -> str:
    """Edge TTS → returns base64 WAV string."""
    temp_file = str(TEMP_DIR / f"edge_{uuid.uuid4().hex}.mp3")
    _edge_tts(text, temp_file)
    with open(temp_file, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    os.unlink(temp_file)
    return audio_b64


# ─── IndicF5 TTS ────────────────────────────────────────────────────────

def _ensure_local_tts():
    """Lazy-load the IndicF5 TTS model with manual checkpoint loading."""
    global local_tts
    with _local_tts_lock:
        if local_tts is not None:
            return local_tts

        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download

        device = config.get("device", "cpu")

        print("🔊 Loading IndicF5 vocoder...", flush=True)
        vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

        print("🔊 Loading IndicF5 model + weights...", flush=True)
        vocab_path = hf_hub_download("ai4bharat/IndicF5", filename="checkpoints/vocab.txt")
        ckpt_path = hf_hub_download("ai4bharat/IndicF5", filename="model.safetensors")

        model = load_model(
            DiT,
            dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            ckpt_path=ckpt_path,
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            device=device,
        )
        print("✅ IndicF5 ready (with weights)", flush=True)

        from tts import IndicF5TTS
        local_tts = IndicF5TTS(config)
        local_tts.ema_model = model
        local_tts.vocoder = vocoder

    return local_tts


def _indicf5_tts(text: str, output_path: str) -> float:
    """Generate TTS via IndicF5 (lazy-loaded)."""
    tts = _ensure_local_tts()
    tts.synthesize_to_file(text, output_path)
    d, sr = sf.read(output_path)
    return len(d) / sr


def _indicf5_tts_stream(text: str) -> str:
    """IndicF5 TTS → returns base64 WAV string."""
    temp_file = str(TEMP_DIR / f"f5_{uuid.uuid4().hex}.wav")
    _indicf5_tts(text, temp_file)
    with open(temp_file, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()
    os.unlink(temp_file)
    return audio_b64


# ─── Abstraction ────────────────────────────────────────────────────────

def tts_generate(text: str, output_path: str) -> float:
    if provider == "sarvam":
        return sarvam_tts_ws_collect(text, output_path)
    elif provider == "edge":
        return _edge_tts(text, output_path)
    elif provider == "indicf5":
        return _indicf5_tts(text, output_path)
    return _elevenlabs_tts(text, output_path)


def _ensure_local_stt():
    """Lazy-load the local IndicConformer STT model."""
    global local_stt
    with _local_stt_lock:
        if local_stt is None:
            from stt import IndicConformerSTT
            local_stt = IndicConformerSTT(config)
            local_stt.load()
    return local_stt


def stt_transcribe(audio_path: str) -> str:
    if provider in ("edge", "indicf5"):
        # Local STT for local TTS providers
        stt = _ensure_local_stt()
        return stt.transcribe_file(audio_path)
    elif provider == "elevenlabs":
        return _elevenlabs_stt(audio_path)
    else:
        # sarvam
        return _sarvam_stt(audio_path)


# ─── Chunking ───────────────────────────────────────────────────────────

MIN_CHUNK_CHARS = 45

def try_extract_chunk(buffer: str) -> tuple:
    if len(buffer) < MIN_CHUNK_CHARS:
        return None, buffer
    for m in re.finditer(r'[.!?।]', buffer):
        if m.end() >= MIN_CHUNK_CHARS * 0.7:
            return buffer[:m.end()].strip(), buffer[m.end():].strip()
    return None, buffer


# ─── Routes ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_file(str(WEB_DIR / "index.html"))


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "provider": provider})


@app.route("/api/set_provider", methods=["POST"])
def set_provider():
    global provider
    data = request.get_json()
    new_provider = data.get("provider", "")
    if new_provider not in ("edge", "indicf5", "sarvam", "elevenlabs"):
        return jsonify({"error": f"Unknown provider: {new_provider}"}), 400
    provider = new_provider
    print(f"🔄 Switched TTS provider to: {provider}", flush=True)
    return jsonify({"provider": provider})


@app.route("/api/think", methods=["POST"])
def think():
    data = request.get_json()
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text"}), 400
    t0 = time.time()
    response = brain.think(text)
    return jsonify({"response": response, "time_ms": int((time.time() - t0) * 1000)})


@app.route("/api/tts", methods=["POST"])
def synthesize():
    data = request.get_json()
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text"}), 400
    t0 = time.time()
    temp_file = str(TEMP_DIR / f"tts_{uuid.uuid4().hex}.wav")
    try:
        dur = tts_generate(text, temp_file)
        print(f"TTS: {dur:.1f}s audio in {time.time()-t0:.1f}s")
        return send_file(temp_file, mimetype="audio/wav")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stt", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio"}), 400
    temp_path = str(TEMP_DIR / f"stt_{uuid.uuid4().hex}.wav")
    request.files["audio"].save(temp_path)
    try:
        t0 = time.time()
        text = stt_transcribe(temp_path)
        return jsonify({"text": text, "time_ms": int((time.time() - t0) * 1000)})
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text"}), 400

    t0 = time.time()
    response_text = brain.think(text)
    think_ms = int((time.time() - t0) * 1000)
    display_text = strip_emotion_tags(response_text)

    if data.get("skip_tts", False):
        return jsonify({"response": display_text, "think_ms": think_ms, "audio": None, "tts_ms": 0})

    t1 = time.time()
    temp_file = str(TEMP_DIR / f"chat_{uuid.uuid4().hex}.wav")
    try:
        tts_generate(response_text, temp_file)
        tts_ms = int((time.time() - t1) * 1000)
        with open(temp_file, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode()
        os.unlink(temp_file)
        return jsonify({
            "response": display_text, "think_ms": think_ms, "tts_ms": tts_ms,
            "audio": "data:audio/wav;base64," + audio_b64,
        })
    except Exception as e:
        return jsonify({"response": display_text, "think_ms": think_ms, "tts_ms": 0, "audio": None, "error": str(e)})


@app.route("/api/chat_stream", methods=["POST"])
def chat_stream():
    """Streaming LLM → sentence detect → WebSocket TTS streaming.
    
    Pipeline:
    1. LLM streams tokens → accumulate until sentence boundary
    2. Fire Sarvam WebSocket TTS (streams audio chunks in ~0.8s)
    3. Send concatenated audio as SSE event
    4. Continue with next sentence while frontend plays current
    """
    data = request.get_json()
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "No text"}), 400

    def generate():
        t0 = time.time()
        buffer = ""
        chunk_index = 0
        full_response = ""
        text_sent = False

        def process_tts_chunk(chunk_text, idx):
            """Generate TTS for a text chunk and yield SSE audio event."""
            t1 = time.time()
            try:
                # Strip emojis for providers that can't handle them
                tts_text = strip_emojis(strip_emotion_tags(chunk_text)) if provider == "sarvam" else chunk_text
                if not tts_text:
                    # Nothing speakable — return text-only event, no audio
                    return json.dumps({
                        "type": "audio", "index": idx,
                        "text": strip_emotion_tags(chunk_text),
                        "tts_ms": 0, "audio": "",
                    })
                if provider == "sarvam":
                    audio_b64 = sarvam_tts_ws_stream(tts_text)
                    mime = "audio/wav"
                elif provider == "edge":
                    audio_b64 = _edge_tts_stream(chunk_text)
                    mime = "audio/mpeg"
                elif provider == "indicf5":
                    audio_b64 = _indicf5_tts_stream(chunk_text)
                    mime = "audio/wav"
                else:
                    temp_file = str(TEMP_DIR / f"chunk_{uuid.uuid4().hex}.mp3")
                    _elevenlabs_tts(chunk_text, temp_file)
                    with open(temp_file, "rb") as f:
                        audio_b64 = base64.b64encode(f.read()).decode()
                    os.unlink(temp_file)
                    mime = "audio/mpeg"

                tts_ms = int((time.time() - t1) * 1000)
                return json.dumps({
                    "type": "audio", "index": idx,
                    "text": strip_emotion_tags(chunk_text),
                    "tts_ms": tts_ms,
                    "audio": f"data:{mime};base64," + audio_b64,
                })
            except Exception as e:
                return json.dumps({
                    "type": "error", "index": idx,
                    "text": strip_emotion_tags(chunk_text),
                    "error": str(e),
                })

        for delta in brain.think_stream(text):
            full_response += delta
            buffer += delta

            chunk_text, buffer = try_extract_chunk(buffer)
            if chunk_text:
                if not text_sent:
                    think_ms = int((time.time() - t0) * 1000)
                    yield f"data: {json.dumps({'type': 'text', 'response': strip_emotion_tags(chunk_text), 'think_ms': think_ms, 'partial': True})}\n\n"
                    text_sent = True

                yield f"data: {process_tts_chunk(chunk_text, chunk_index)}\n\n"
                chunk_index += 1

        # Remaining buffer
        if buffer.strip():
            if not text_sent:
                think_ms = int((time.time() - t0) * 1000)
                yield f"data: {json.dumps({'type': 'text', 'response': strip_emotion_tags(buffer.strip()), 'think_ms': think_ms, 'partial': True})}\n\n"
                text_sent = True

            yield f"data: {process_tts_chunk(buffer.strip(), chunk_index)}\n\n"

        # Full text + done
        yield f"data: {json.dumps({'type': 'fulltext', 'response': strip_emotion_tags(full_response)})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                 "Access-Control-Allow-Origin": "*"},
    )


if __name__ == "__main__":
    init_models()
    app.run(host="0.0.0.0", port=5250, debug=False)
