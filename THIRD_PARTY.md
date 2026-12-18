# Composants tiers

VoxBridge est sous licence MIT. Il s'appuie sur les composants suivants, qui gardent leur propre licence.

| Composant | Rôle | Licence |
| --- | --- | --- |
| [Nemotron Speech Streaming EN 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) (NVIDIA) | Modèle de reconnaissance, téléchargé au premier lancement | NVIDIA Open Model License |
| [Argos Translate](https://github.com/argosopentech/argos-translate), pack anglais vers français | Modèle de traduction, téléchargé au premier lancement | Voir le fichier README du pack |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Exécution du modèle de reconnaissance | Apache 2.0 |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | Exécution du modèle de traduction | MIT |
| [SentencePiece](https://github.com/google/sentencepiece) | Découpage en jetons | Apache 2.0 |
| [Sacremoses](https://github.com/hplt-project/sacremoses) | Découpage en jetons | MIT |
| [subword-nmt](https://github.com/rsennrich/subword-nmt), dans `voxbridge/_apply_bpe.py` | Découpage en jetons | MIT, texte dans le fichier |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) | Capture du son de Windows | MIT |
| [python-soxr](https://github.com/dofuuz/python-soxr) | Conversion à 16 kHz | LGPL 2.1 |
| [Bricolage Grotesque](https://github.com/ateliertriay/bricolage), dans `voxbridge/assets/fonts` | Police des titres et des sous-titres | SIL Open Font License 1.1, texte dans `OFL.txt` |
| [Qt et PySide6](https://doc.qt.io/qtforpython-6/) | Interface | LGPL 3 |

`tests/jfk.wav` est un extrait du discours d'investiture de John F. Kennedy (1961), dans le domaine public.
