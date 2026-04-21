import sys
import os

try:
    import mediapipe as mp
    print(f"--- DEBUG INFO ---")
    print(f"Python Version: {sys.version}")
    print(f"MediaPipe File: {mp.__file__}")
    print(f"MediaPipe Version: {getattr(mp, '__version__', 'N/A')}")
    print(f"Attributes: {dir(mp)}")
    print(f"Solutions present: {'solutions' in dir(mp)}")
except ImportError as e:
    print(f"ERRORE: MediaPipe non trovato! {e}")
except Exception as e:
    print(f"ERRORE IMPREVISTO: {e}")