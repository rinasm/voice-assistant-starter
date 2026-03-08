"""TTS module using AI4Bharat IndicF5 (direct f5_tts loading, no transformers wrapper)."""

import numpy as np
import soundfile as sf
import io
from pathlib import Path


class IndicF5TTS:
    """Text-to-Speech using IndicF5 (voice cloning via reference audio)."""
    
    def __init__(self, config: dict):
        self.model_name = config["tts"]["model"]
        self.ref_audio = config["tts"].get("ref_audio", "")
        self.ref_text = config["tts"].get("ref_text", "")
        self.sample_rate = config["tts"].get("sample_rate", 24000)
        self.speed = config["tts"].get("speed", 1.0)
        self.device = config.get("device", "cpu")
        self.ema_model = None
        self.vocoder = None
    
    def load(self):
        """Load the IndicF5 model directly via f5_tts."""
        import torch
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        from f5_tts.model import DiT
        from huggingface_hub import hf_hub_download
        
        device = torch.device(self.device)
        
        print(f"🔊 Loading TTS vocoder (Vocos)...")
        self.vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)
        
        print(f"🔊 Loading TTS model: {self.model_name}")
        vocab_path = hf_hub_download(self.model_name, filename="checkpoints/vocab.txt")
        
        self.ema_model = load_model(
            DiT,
            dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4),
            mel_spec_type="vocos",
            vocab_file=vocab_path,
            device=device,
        )
        print("✅ TTS ready")
    
    def synthesize(self, text: str, ref_audio: str = None, ref_text: str = None) -> np.ndarray:
        """Convert text to speech audio.
        
        Args:
            text: Text to speak
            ref_audio: Path to reference audio (for voice cloning). Uses default if None.
            ref_text: Transcript of reference audio. Uses default if None.
        
        Returns:
            numpy array of audio samples (24kHz, float32)
        """
        from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
        from pydub import AudioSegment, silence
        
        if self.ema_model is None:
            raise RuntimeError("TTS model not loaded. Call load() first.")
        
        ref_audio_path = ref_audio or self.ref_audio
        ref_text_str = ref_text or self.ref_text
        
        if not ref_audio_path or not Path(ref_audio_path).exists():
            raise FileNotFoundError(
                f"Reference audio not found: {ref_audio_path}. "
                "IndicF5 requires a reference audio clip for voice cloning."
            )
        
        # Preprocess reference
        ref_audio_processed, ref_text_processed = preprocess_ref_audio_text(
            ref_audio_path, ref_text_str
        )
        
        # Inference
        audio, final_sample_rate, _ = infer_process(
            ref_audio_processed,
            ref_text_processed,
            text,
            self.ema_model,
            self.vocoder,
            mel_spec_type="vocos",
            speed=self.speed,
            device=self.device,
        )
        
        # Remove silence and normalize
        buffer = io.BytesIO()
        sf.write(buffer, audio, samplerate=24000, format="WAV")
        buffer.seek(0)
        audio_segment = AudioSegment.from_file(buffer, format="wav")
        
        non_silent_segs = silence.split_on_silence(
            audio_segment, min_silence_len=1000, silence_thresh=-50,
            keep_silence=500, seek_step=10,
        )
        if non_silent_segs:
            audio_segment = sum(non_silent_segs, AudioSegment.silent(duration=0))
        
        # Normalize loudness
        target_dBFS = -20.0
        change_in_dBFS = target_dBFS - audio_segment.dBFS
        audio_segment = audio_segment.apply_gain(change_in_dBFS)
        
        result = np.array(audio_segment.get_array_of_samples(), dtype=np.float32)
        # Normalize to [-1, 1]
        if result.max() > 1.0:
            result = result / 32768.0
        
        return result
    
    def synthesize_to_file(self, text: str, output_path: str, **kwargs) -> str:
        """Synthesize and save to WAV file."""
        audio = self.synthesize(text, **kwargs)
        sf.write(output_path, audio, self.sample_rate)
        return output_path
