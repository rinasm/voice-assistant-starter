#!/usr/bin/env python3
"""Voice Assistant with local STT/TTS and Claude brain."""

import sys
import signal
import argparse
from pathlib import Path

from config import load_config
from stt import IndicConformerSTT
from brain import ClaudeBrain
from tts import IndicF5TTS
from audio import AudioCapture, AudioPlayer


def main():
    parser = argparse.ArgumentParser(description="Voice Assistant")
    parser.add_argument("--config", type=str, help="Path to config YAML")
    parser.add_argument("--device", type=str, help="Device: cpu, cuda, mps")
    parser.add_argument("--text", action="store_true", help="Text-only mode (no mic/speaker)")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    
    print("=" * 50)
    print("🔥 Voice Assistant")
    print("=" * 50)
    
    # Initialize components
    stt = IndicConformerSTT(config)
    brain = ClaudeBrain(config)
    tts = IndicF5TTS(config)
    
    # Load models
    brain.load()
    
    if not args.text:
        stt.load()
        tts.load()
        mic = AudioCapture(config)
        speaker = AudioPlayer(sample_rate=config["tts"].get("sample_rate", 24000))
    
    # Graceful shutdown
    def shutdown(sig, frame):
        print("\n👋 Goodbye!")
        sys.exit(0)
    signal.signal(signal.SIGINT, shutdown)
    
    print("\n🎙️  Ready! Start speaking (Ctrl+C to quit)\n")
    
    # Main loop
    while True:
        try:
            if args.text:
                # Text mode for testing without audio hardware
                user_text = input("You: ").strip()
                if not user_text:
                    continue
                if user_text.lower() in ("quit", "exit", "bye"):
                    print("👋 Goodbye!")
                    break
            else:
                # Voice mode
                audio = mic.record_utterance()
                if audio is None or len(audio) < 1600:  # < 100ms
                    continue
                
                # STT
                print("💭 Transcribing...", flush=True)
                user_text = stt.transcribe(audio)
                if not user_text:
                    continue
                print(f"📝 You: {user_text}")
            
            # Brain
            print("🧠 Thinking...", flush=True)
            response = brain.think(user_text)
            print(f"🤖 Assistant: {response}")
            
            if not args.text:
                # TTS
                print("🔊 Speaking...", flush=True)
                speech = tts.synthesize(response)
                speaker.play(speech)
            
            print()
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            continue


if __name__ == "__main__":
    main()
