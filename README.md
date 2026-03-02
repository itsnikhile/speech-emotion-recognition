# 🗣️ Speech Emotion Recognition (Wav2Vec 2.0)

> Classifying human emotions from raw audio — for real-time call centre quality monitoring.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=flat-square)

## 🎯 Problem
A call centre wanted to automatically flag calls where customers became distressed — enabling supervisors to intervene in real time. Manual monitoring covered <5% of calls.

## 📊 Results
| Metric | Value |
|---|---|
| Accuracy | **79%** (8-class) |
| Inference (distilled) | **42ms** |
| Emotion Classes | **8** |

## 🚀 Setup
```bash
pip install -r requirements.txt
python model.py path/to/audio.wav
```

## 🛠️ Tech Stack
`PyTorch` `wav2vec2` `torchaudio` `HuggingFace` `FastAPI`

*Built by Nikhil E*
