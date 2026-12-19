<p align="center"><img src="voxbridge/assets/icon.png" width="88" alt=""></p>
<h1 align="center">VoxBridge</h1>
<p align="center">Sous-titre et traduit en français l'anglais qui sort de ton PC, en direct et sans Internet.</p>
<p align="center">
  <a href="https://github.com/walid-smihi/VoxBridge/releases/latest"><img src="https://img.shields.io/github/v/release/walid-smihi/VoxBridge?label=version" alt="Dernière version"></a>
  <a href="https://github.com/walid-smihi/VoxBridge/actions/workflows/ci.yml"><img src="https://github.com/walid-smihi/VoxBridge/actions/workflows/ci.yml/badge.svg" alt="État des tests"></a>
</p>

![Fenêtre de VoxBridge avec l'historique traduit et la phrase en cours](docs/main.png)

Vidéo, appel, stream, jeu : VoxBridge écoute la sortie audio de Windows, quelle que soit l'application. Le texte apparaît pendant que la personne parle. Le son est traité sur ton PC et n'est envoyé nulle part.

## Installer

1. Télécharge `VoxBridge-windows-x64.zip` depuis la [dernière version](https://github.com/walid-smihi/VoxBridge/releases/latest).
2. Décompresse l'archive et lance `VoxBridge.exe`.
3. Au premier lancement, clique sur **Télécharger les modèles** (environ 1,6 Go).

Il faut Windows 10 ou 11 en 64 bits et environ 3 Go de mémoire libre. Une carte graphique accélère la traduction, mais n'est pas nécessaire.

L'exécutable n'est pas signé : Windows peut afficher un avertissement SmartScreen. Le fichier `.sha256` de la release permet de vérifier l'archive.

**Smart App Control (Windows 11) :** s'il est actif, il bloque `VoxBridge.exe`, parce qu'une application non signée et encore inconnue de Microsoft ne peut pas être autorisée au cas par cas. En attendant une version signée ([#1](https://github.com/walid-smihi/VoxBridge/issues/1)), lance VoxBridge depuis le code source (voir [Développer](#développer)).

## Utiliser

Choisis **Son du PC** ou **Micro**, puis **Démarrer**.

**Mode réduit** (Ctrl+M) remplace la fenêtre par des sous-titres flottants, au-dessus des autres fenêtres. Le fond s'adapte à la longueur du texte et les commandes n'apparaissent qu'au survol.

- Glisse les sous-titres pour les déplacer, étire leurs bords pour changer la largeur maximale et utilise la molette pour la taille du texte.
- L'épingle les garde au premier plan.
- Le mode transparent retire le fond, avec l'opacité de ton choix. Un contour garde le texte lisible sur une image claire.

![Sous-titres flottants en mode réduit, sur fond opaque puis transparent](docs/overlay.png)

Les **Réglages** (Ctrl+,) regroupent la source, le micro, la traduction et l'apparence des sous-titres flottants.

En ligne de commande, depuis les sources :

```powershell
voxbridge listen                      # son du PC
voxbridge listen --mic                # micro par défaut
voxbridge listen --no-translation     # anglais seulement
voxbridge file reunion.wav            # fichier WAV 16 bits
```

## Comment ça marche

```mermaid
flowchart LR
    A[Son de Windows<br>WASAPI] -->|file d'attente| B[Nemotron Streaming<br>anglais, mot par mot]
    B --> C[Découpage<br>en phrases]
    C --> D[Hy-MT2 via llama.cpp<br>phrase par phrase]
    D --> E[Fenêtre ou<br>sous-titres flottants]
```

- **La capture ne s'arrête jamais.** Elle a son propre thread et remplit une file d'attente. Si le calcul prend du retard, il le rattrape sans perdre de son.
- **L'audio n'est jamais découpé.** Le modèle reçoit un flux continu et garde son contexte. Seul le texte est coupé en phrases. Couper l'audio à chaque pause faisait disparaître des mots au début des phrases.
- **Le texte ne se réécrit pas.** L'anglais s'affiche pendant qu'on parle ; chaque phrase terminée est traduite une seule fois, entière. Les bégaiements sont retirés avant.
- **Le silence est reconstitué.** Windows n'envoie aucune donnée quand rien ne joue. Sans ce silence, la dernière phrase resterait bloquée dans le modèle.

### Choix du modèle de traduction

Quatre modèles ont été comparés sur 40 phrases orales pleines d'expressions et 150 phrases de presse ([banc d'essai](https://github.com/walid-smihi/VoxBridge/tree/bench/traduction/bench)). COMET mesure la fidélité du sens, sur 100.

| Modèle | Oral | Presse | Temps par phrase (4 cœurs) |
| --- | --- | --- | --- |
| TranslateGemma 4B | 82,7 | 86,4 | 2,0 s |
| **Hy-MT2 1.8B** (retenu) | 81,2 | 85,3 | 0,56 s |
| Opus-MT tc-big | 69,9 | 84,2 | 0,15 s |
| Argos 1.9 (version 1) | 68,6 | 82,1 | 0,09 s |

Donner la phrase précédente en contexte à Hy-MT2 a aussi été essayé : pas de gain (78,9 à l'oral), pour un temps de réponse doublé. Chaque phrase est donc traduite seule.

### Mesures

Même enregistrement de 36 secondes joué en temps réel sur une machine virtuelle à 2 cœurs, sans carte graphique :

| | 0.1 (Whisper small) | 1.0 (Nemotron) |
| --- | --- | --- |
| Son perdu | 22 s | 0 s |
| Premier texte affiché après le début de l'écoute | 7,7 s | 1,6 s |

Avec un modèle Whisper plus petit ou une carte graphique, la version 0.1 perdait moins de son, mais elle en perdait toujours pendant le calcul.

## Limites

- Anglais vers français uniquement.
- Bloqué par Smart App Control sur Windows 11 tant que l'application n'est pas signée ([#1](https://github.com/walid-smihi/VoxBridge/issues/1)).
- Le français arrive à la fin de chaque phrase : environ une demi-seconde après sur un processeur récent, moins avec une carte graphique.
- Le modèle se trompe encore sur certaines tournures très orales (« before we go live »).
- Les voix qui se chevauchent sont mélangées dans le même sous-titre.

## En cas de problème

- **Les barres de niveau restent plates :** aucun son n'arrive. Vérifie que la lecture sort bien sur la sortie par défaut de Windows.
- **Le bas de la fenêtre indique du retard :** le processeur est trop chargé. Le texte arrive plus tard, mais rien n'est perdu.
- **Autre chose :** joins `%LOCALAPPDATA%\VoxBridge\voxbridge.log` à un [ticket](https://github.com/walid-smihi/VoxBridge/issues). Ce journal ne contient pas ce qui est dit.

## Développer

```powershell
git clone https://github.com/walid-smihi/VoxBridge
cd VoxBridge
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
# Traduction : décompresser llama-b12000-bin-win-cpu-x64.zip et llama-b12000-bin-win-vulkan-x64.zip
# (https://github.com/ggml-org/llama.cpp/releases/tag/b12000) ensemble dans packaging\engine
voxbridge setup     # télécharge les modèles
voxbridge           # ouvre la fenêtre
pytest
```

Pour publier une version : mettre à jour `voxbridge/__init__.py` et `CHANGELOG.md`, puis pousser un tag `vX.Y.Z`, ou lancer le workflow Release avec « Publier » coché. GitHub Actions construit l'exécutable, lui fait transcrire et traduire un vrai enregistrement, et ne publie la release que si le résultat est correct.

## Licence

[MIT](LICENSE). Les modèles et bibliothèques ont leurs propres licences, listées dans [THIRD_PARTY.md](THIRD_PARTY.md).
