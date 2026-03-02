"""
Speech Emotion Recognition using Fine-tuned Wav2Vec 2.0
Author: Nikhil E
"""
import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
import torchaudio
import numpy as np

EMOTIONS = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
MODEL_DIR = "./emotion-wav2vec2"

processor = Wav2Vec2Processor.from_pretrained(MODEL_DIR)
model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

def predict_emotion(audio_path: str) -> dict:
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    inputs = processor(
        waveform.squeeze().numpy(), sampling_rate=16000,
        return_tensors="pt", padding=True
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    pred_idx = probs.argmax().item()
    return {
        "emotion": EMOTIONS[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "all_scores": {e: round(float(p), 4) for e, p in zip(EMOTIONS, probs)}
    }

def predict_stream_chunk(waveform_chunk: np.ndarray, sr: int = 16000) -> dict:
    """For live call centre streaming — process 3-second chunks."""
    inputs = processor(waveform_chunk, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    return {"emotion": EMOTIONS[probs.argmax().item()], "confidence": float(probs.max())}

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = predict_emotion(sys.argv[1])
        print(f"Detected emotion: {result['emotion']} ({result['confidence']*100:.1f}% confidence)")
    else:
        print("Usage: python model.py path/to/audio.wav")
