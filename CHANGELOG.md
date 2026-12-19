# Journal des versions

## [2.0.0] - 2026-12-19

### Modifié

- Nouveau modèle de traduction : Hy-MT2 1.8B (Tencent). Il traduit le sens des expressions au lieu de traduire mot à mot : « it's raining cats and dogs » donne « il pleut à verse », et non plus « il pleut des chats et des chiens ». Sur 40 phrases orales, sa fidélité mesurée (COMET) passe de 68,6 à 81,2 sur 100.
- Chaque phrase est traduite entière, une seule fois. L'anglais s'affiche pendant qu'on parle, et le français suit à la fin de chaque phrase, sans jamais être réécrit.
- La traduction utilise la carte graphique quand il y en a une (réglable), sinon le processeur.
- Trois modes : anglais, français seul, ou les deux (le français, avec l'anglais en direct au-dessus). Ils se changent à tout moment, même pendant l'écoute, depuis la barre du haut ou les sous-titres flottants (EN / FR / EN+FR). Le traducteur se charge alors en arrière-plan, sans couper les sous-titres.
- Sous-titres flottants : quand une nouvelle phrase arrive, la précédente monte d'un seul mouvement à la ligne du dessus, pour qu'on puisse finir de la lire sans la chercher.
- Sous-titres flottants : les boutons sont en bas et ne bougent plus sous la souris. Pendant le survol, la largeur est figée et le texte grandit vers le haut.
- Le téléchargement du premier lancement passe à environ 1,6 Go. L'ancien pack de traduction est supprimé.

## [1.0.1] - 2026-12-18

### Modifié

- La traduction en direct avance par morceaux de phrase, traduits une seule fois. Le français ne fait plus que s'allonger, au lieu d'être réécrit à chaque mot.
- Les hésitations (« uh », « um »), les faux départs et les répétitions accidentelles (« I I think ») sont retirés. Les répétitions voulues (« very very », « no, no, no », « Run! Run! ») sont gardées.
- Le dernier mot n'apparaît qu'une fois complet.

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
