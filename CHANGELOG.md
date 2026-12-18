# Journal des versions

## [1.0.0] - 2026-12-17

Réécriture complète. La version précédente cessait d'écouter pendant que Whisper calculait, et perdait donc une partie de ce qui était dit.

### Nouveau

- Le texte s'affiche pendant que la personne parle, et plus seulement à la fin de la phrase.
- Sous-titres flottants par-dessus les autres fenêtres.
- Exécutable Windows : ni Python, ni ffmpeg, ni CMake à installer.
- Téléchargement des modèles depuis l'application, avec vérification des fichiers.
- Nouvelle interface, avec un indicateur de niveau sonore et l'enregistrement en fichier texte.

### Modifié

- Nemotron Speech Streaming remplace whisper.cpp. Il est conçu pour le direct et tourne sur le processeur.
- Commande unique `voxbridge`, à la place de `transcriptor.py` et `traductor.py`.

### Corrigé

- Son perdu pendant la transcription.
- Texte anglais affiché comme une traduction quand le pack français n'était pas installé. Il est maintenant téléchargé au premier lancement.
- Bouton Stop sans effet quand le PC ne jouait aucun son.
- Mots répétés ou coupés toutes les trois secondes.
- Écoute bloquée après un changement de sortie audio ou un casque débranché.

## [0.1.0] - 2026

Première version : whisper.cpp, interface Tkinter et scripts en ligne de commande.
