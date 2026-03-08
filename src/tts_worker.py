"""TTS worker using PyTorch IndicF5 (correct weights, ~15s for short text)."""
import sys
import os
import time
import numpy as np
import soundfile as sf
from pathlib import Path

def main():
    text = sys.argv[1]
    output_path = sys.argv[2]
    ref_audio_path = sys.argv[3]
    ref_text = sys.argv[4] if len(sys.argv) > 4 else ""

    import torch
    from f5_tts.infer.utils_infer import load_model, load_vocoder, infer_process, preprocess_ref_audio_text
    from f5_tts.model import DiT
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    device = torch.device('cpu')

    # Load vocoder
    vocoder = load_vocoder(vocoder_name='vocos', is_local=False, device=device)

    # Load model architecture
    vocab_path = hf_hub_download('ai4bharat/IndicF5', filename='checkpoints/vocab.txt')
    model = load_model(DiT,
        dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
        mel_spec_type='vocos', vocab_file=vocab_path, device=device)

    # Load IndicF5 fine-tuned weights
    safetensors_path = hf_hub_download('ai4bharat/IndicF5', filename='model.safetensors')
    sd = load_file(safetensors_path, device='cpu')
    fixed = {k[len('ema_model._orig_mod.'):]: v for k, v in sd.items() if k.startswith('ema_model._orig_mod.')}
    model.load_state_dict(fixed, strict=False)
    del sd, fixed

    # Preprocess ref audio
    ref_audio_p, ref_text_p = preprocess_ref_audio_text(ref_audio_path, ref_text)

    # Generate with 8 steps (fastest, ~15s)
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
    print(f"OK {len(audio)/24000:.1f}s in {elapsed:.1f}s")

if __name__ == "__main__":
    main()
