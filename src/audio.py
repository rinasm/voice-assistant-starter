"""Audio I/O module — mic capture with VAD and speaker playback."""

import numpy as np
import sounddevice as sd
import webrtcvad
import collections
import struct


class AudioCapture:
    """Microphone capture with Voice Activity Detection (WebRTC VAD)."""
    
    def __init__(self, config: dict):
        audio_cfg = config["audio"]
        self.sample_rate = audio_cfg.get("sample_rate", 16000)
        self.channels = audio_cfg.get("channels", 1)
        self.vad_aggressiveness = audio_cfg.get("vad_aggressiveness", 2)
        self.silence_threshold_ms = audio_cfg.get("silence_threshold_ms", 800)
        self.chunk_duration_ms = audio_cfg.get("chunk_duration_ms", 30)
        
        self.vad = webrtcvad.Vad(self.vad_aggressiveness)
        self.chunk_size = int(self.sample_rate * self.chunk_duration_ms / 1000)
    
    def record_utterance(self) -> np.ndarray | None:
        """Record a single utterance from the microphone.
        
        Listens for speech, records until silence is detected,
        then returns the audio as a numpy array.
        
        Returns:
            numpy array (int16, 16kHz mono) or None if nothing captured
        """
        print("🎤 Listening...", flush=True)
        
        # Ring buffer for pre-speech padding
        num_padding_chunks = int(300 / self.chunk_duration_ms)  # 300ms padding
        ring_buffer = collections.deque(maxlen=num_padding_chunks)
        
        triggered = False
        voiced_frames = []
        silence_chunks = 0
        silence_chunks_threshold = int(self.silence_threshold_ms / self.chunk_duration_ms)
        
        # Open audio stream
        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            blocksize=self.chunk_size
        )
        
        with stream:
            while True:
                data, _ = stream.read(self.chunk_size)
                chunk = data[:, 0] if data.ndim > 1 else data
                chunk = chunk.flatten()
                
                # Convert to bytes for VAD
                raw = struct.pack(f"{len(chunk)}h", *chunk.astype(np.int16))
                is_speech = self.vad.is_speech(raw, self.sample_rate)
                
                if not triggered:
                    ring_buffer.append(chunk.copy())
                    if is_speech:
                        triggered = True
                        # Include pre-speech buffer
                        voiced_frames.extend(ring_buffer)
                        ring_buffer.clear()
                        print("🗣️  Speaking detected...", flush=True)
                else:
                    voiced_frames.append(chunk.copy())
                    if not is_speech:
                        silence_chunks += 1
                        if silence_chunks >= silence_chunks_threshold:
                            print("✂️  End of utterance", flush=True)
                            break
                    else:
                        silence_chunks = 0
        
        if voiced_frames:
            return np.concatenate(voiced_frames)
        return None


class AudioPlayer:
    """Play audio through speakers."""
    
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
    
    def play(self, audio: np.ndarray, blocking: bool = True):
        """Play audio array through default output device."""
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        # Normalize if needed
        peak = np.abs(audio).max()
        if peak > 1.0:
            audio = audio / peak
        
        sd.play(audio, samplerate=self.sample_rate)
        if blocking:
            sd.wait()
    
    def stop(self):
        """Stop any currently playing audio."""
        sd.stop()
