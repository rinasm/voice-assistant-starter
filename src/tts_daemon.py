"""Persistent TTS daemon — loads model once, accepts requests via stdin/stdout JSON protocol."""
import sys
import os
import json
import time
import uuid
import tempfile
import numpy as np
import soundfile as sf

def main():
    # Redirect stdout to stderr during loading so library prints don't corrupt our JSON protocol
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    import torch
    from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process, preprocess_ref_audio_text
    from f5_tts.model import DiT
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    device = torch.device('cpu')

    # Load vocoder
    sys.stderr.write("Loading vocoder...\n")
    vocoder = load_vocoder(vocoder_name='vocos', is_local=False, device=device)

    # Load model
    sys.stderr.write("Loading IndicF5 model...\n")
    vocab_path = hf_hub_download('ai4bharat/IndicF5', filename='checkpoints/vocab.txt')
    model = load_model(DiT,
        dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
        mel_spec_type='vocos', vocab_file=vocab_path, device=device)

    # Load fine-tuned weights
    safetensors_path = hf_hub_download('ai4bharat/IndicF5', filename='model.safetensors')
    sd = load_file(safetensors_path, device='cpu')
    fixed = {k[len('ema_model._orig_mod.'):]: v for k, v in sd.items() if k.startswith('ema_model._orig_mod.')}
    model.load_state_dict(fixed, strict=False)
    del sd, fixed

    # Restore real stdout for JSON protocol
    sys.stdout = real_stdout

    # Signal ready
    sys.stderr.write("TTS daemon ready!\n")
    sys.stdout.write(json.dumps({"status": "ready"}) + "\n")
    sys.stdout.flush()

    # Preprocess cache for ref audio
    ref_cache = {}

    # Main loop: read JSON requests from stdin, write JSON responses to stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(json.dumps({"error": "invalid json"}) + "\n")
            sys.stdout.flush()
            continue

        text = req.get("text", "")
        output_path = req.get("output_path", "")
        ref_audio_path = req.get("ref_audio", "")
        ref_text = req.get("ref_text", "")

        if not text or not output_path:
            sys.stdout.write(json.dumps({"error": "missing text or output_path"}) + "\n")
            sys.stdout.flush()
            continue

        try:
            # Cache preprocessed ref audio
            cache_key = ref_audio_path + "|" + ref_text
            if cache_key not in ref_cache:
                ref_cache[cache_key] = preprocess_ref_audio_text(ref_audio_path, ref_text)
            ref_audio_p, ref_text_p = ref_cache[cache_key]

            t0 = time.time()
            audio, sr, _ = infer_process(ref_audio_p, ref_text_p, text,
                model, vocoder, mel_spec_type='vocos', speed=1.0, device=device,
                nfe_step=8)
            elapsed = time.time() - t0

            # Normalize
            peak = np.abs(audio).max()
            if peak > 0:
                audio = audio * (0.7 / peak)

            sf.write(output_path, audio, samplerate=24000)
            duration = len(audio) / 24000

            sys.stdout.write(json.dumps({
                "status": "ok",
                "duration": round(duration, 2),
                "elapsed": round(elapsed, 2),
                "output_path": output_path
            }) + "\n")
            sys.stdout.flush()

        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
