# Composants tiers

VoxBridge est sous licence MIT. Il s'appuie sur les composants suivants, qui gardent leur propre licence.

| Composant | Rôle | Licence |
| --- | --- | --- |
| [Nemotron Speech Streaming EN 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) (NVIDIA) | Modèle de reconnaissance, téléchargé au premier lancement | NVIDIA Open Model License |
| [Hy-MT2 1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF) (Tencent) | Modèle de traduction, téléchargé au premier lancement | Apache 2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Exécution du modèle de traduction, livré avec l'application | MIT |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Exécution du modèle de reconnaissance | Apache 2.0 |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) | Capture du son de Windows | MIT |
| [python-soxr](https://github.com/dofuuz/python-soxr) | Conversion à 16 kHz | LGPL 2.1 |
| [Bricolage Grotesque](https://github.com/ateliertriay/bricolage), dans `voxbridge/assets/fonts` | Police des titres et des sous-titres | SIL Open Font License 1.1, texte dans `OFL.txt` |
| [Qt et PySide6](https://doc.qt.io/qtforpython-6/) | Interface | LGPL 3 |

`tests/jfk.wav` est un extrait du discours d'investiture de John F. Kennedy (1961), dans le domaine public.
