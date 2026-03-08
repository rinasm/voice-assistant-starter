"""STT module using AI4Bharat IndicConformer."""

import torch
import numpy as np
import soundfile as sf
import tempfile
import os


class IndicConformerSTT:
    """Speech-to-Text using IndicConformer (Hybrid CTC-RNNT)."""
    
    def __init__(self, config: dict):
        self.model_name = config["stt"]["model"]
        self.decoder = config["stt"].get("decoder", "ctc")
        self.language = config["stt"].get("language", "en")
        self.sample_rate = config["stt"].get("sample_rate", 16000)
        self.device = config.get("device", "cpu")
        self.model = None
    
    def load(self):
        """Load the IndicConformer model."""
        import nemo.collections.asr as nemo_asr
        import glob
        
        print(f"🎤 Loading STT model: {self.model_name}")
        
        # Try loading from cached .nemo file first (handles gated repo issues)
        cache_pattern = os.path.expanduser(
            f"~/.cache/torch/NeMo/*/hf_hub_cache/{self.model_name}/**/*.nemo"
        )
        nemo_files = glob.glob(cache_pattern, recursive=True)
        
        if nemo_files:
            print(f"  Loading from cache: {nemo_files[0]}")
            self.model = nemo_asr.models.ASRModel.restore_from(
                nemo_files[0], map_location=self.device
            )
        else:
            self.model = nemo_asr.models.ASRModel.from_pretrained(self.model_name)
        
        self.model.freeze()
        
        device = torch.device(self.device)
        self.model = self.model.to(device)
        self.model.cur_decoder = self.decoder
        print(f"✅ STT ready (decoder={self.decoder}, lang={self.language})")
    
    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio array to text.
        
        Args:
            audio: numpy array of audio samples (16kHz, mono, int16 or float32)
        
        Returns:
            Transcribed text string
        """
        if self.model is None:
            raise RuntimeError("STT model not loaded. Call load() first.")
        
        # Ensure float32 for saving
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        else:
            audio_float = audio.astype(np.float32)
        
        # Write to temp file (NeMo expects file paths)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio_float, self.sample_rate)
            tmp_path = f.name
        
        try:
            result = self.model.transcribe(
                [tmp_path], 
                batch_size=1, 
                language_id=self.language
            )
            text = self._extract_text(result)
            return text
        finally:
            os.unlink(tmp_path)
    
    def _extract_text(self, result) -> str:
        """Extract clean text from NeMo transcribe result.
        
        NeMo hybrid models return tuple: ([ctc_texts], [rnnt_texts])
        Regular models return list: [text]
        """
        # Tuple of lists (hybrid model) — take first result from first list
        if isinstance(result, tuple):
            result = result[0]
        # List of strings
        if isinstance(result, list) and len(result) > 0:
            result = result[0]
        return str(result).strip()
    
    def transcribe_file(self, path: str) -> str:
        """Transcribe an audio file directly."""
        if self.model is None:
            raise RuntimeError("STT model not loaded. Call load() first.")
        
        result = self.model.transcribe(
            [path],
            batch_size=1,
            language_id=self.language
        )
        return self._extract_text(result)
