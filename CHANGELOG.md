# Journal des versions

## [1.0.1] - 2026-12-18

### Corrigé

- Mode réduit : à la première ouverture, les sous-titres flottants s'affichaient écrasés sur 120 pixels de large, avec un mot par ligne.

## [1.0.0] - 2026-12-18

Réécriture complète. La version précédente cessait d'écouter pendant que Whisper calculait, et perdait donc une partie de ce qui était dit.

### Nouveau

- Le texte s'affiche pendant que la personne parle, et plus seulement à la fin de la phrase.
- Mode réduit : sous-titres flottants au premier plan, dont le fond s'adapte au texte, avec Démarrer et Arrêter au survol.
- Mode transparent, avec une opacité réglable et un contour qui garde le texte lisible.
- Fenêtre de réglages : source, micro, traduction et apparence des sous-titres.
- Exécutable Windows : ni Python, ni ffmpeg, ni CMake à installer.
- Téléchargement des modèles depuis l'application, avec vérification des fichiers.
- Nouvelle identité visuelle : l'anglais en cyan, le français en ambre, une onde sonore en arche qui réagit au son, et la police Bricolage Grotesque.
- État de l'écoute toujours visible et enregistrement de l'historique en fichier texte.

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
