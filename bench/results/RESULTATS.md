# Banc d'essai de la traduction

Machine : runner GitHub, 4 cœurs, sans carte graphique. COMET : wmt22-comet-da (sur 100).

| Système | COMET oral | COMET presse | chrF oral | chrF presse | ms/phrase (oral) |
| --- | --- | --- | --- | --- | --- |
| TranslateGemma 4B (Q4_K_M) | 82.7 | 86.4 | 53.4 | 59.5 | 1989 |
| Hy-MT2 1.8B (Q4_K_M) | 81.2 | 85.3 | 48.6 | 57.7 | 557 |
| Opus-MT (opus-mt-tc-big-en-fr, int8) | 69.9 | 84.2 | 53.1 | 63.5 | 150 |
| Argos Translate 1.9 (actuel) | 68.6 | 82.1 | 50.1 | 62.1 | 85 |

## Phrases orales, côte à côte

**I'm not gonna lie, that wasn't my cup of tea.**
- Référence : Je ne vais pas mentir, ce n'était pas trop mon truc.
- Argos Translate 1.9 (actuel) : Je ne vais pas mentir, ce n'était pas ma tasse de thé.
- Hy-MT2 1.8B (Q4_K_M) : Je ne vais pas mentir, ce n’était pas mon truc.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je ne vais pas mentir, ce n'était pas ma tasse de thé.
- TranslateGemma 4B (Q4_K_M) : Je dois être honnête, ce n'était pas vraiment ce que j'attendais.

**Break a leg tonight, you're gonna crush it.**
- Référence : Merde pour ce soir, tu vas tout déchirer.
- Argos Translate 1.9 (actuel) : Ce soir, casse une jambe, tu vas l'écraser.
- Hy-MT2 1.8B (Q4_K_M) : Bonne chance ce soir, tu vas réussir.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Brisez une jambe ce soir, vous allez l'écraser.
- TranslateGemma 4B (Q4_K_M) : Bonne chance pour votre représentation ce soir, vous allez être formidable.

**We'll cross that bridge when we come to it.**
- Référence : On verra ça le moment venu.
- Argos Translate 1.9 (actuel) : Nous traverserons ce pont quand nous y arriverons.
- Hy-MT2 1.8B (Q4_K_M) : Nous passerons par cette question lorsque nous en arriverons là.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous traverserons ce pont quand nous y arriverons.
- TranslateGemma 4B (Q4_K_M) : Nous verrons comment gérer cette situation au moment opportun.

**Honestly, it costs an arm and a leg.**
- Référence : Franchement, ça coûte un bras.
- Argos Translate 1.9 (actuel) : Honnêtement, ça coûte un bras et une jambe.
- Hy-MT2 1.8B (Q4_K_M) : Honnêtement, c’est très cher.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Honnêtement, cela coûte un bras et une jambe.
- TranslateGemma 4B (Q4_K_M) : Pour être honnête, c'est extrêmement cher.

**Let's call it a day, everyone's exhausted.**
- Référence : On s'arrête là pour aujourd'hui, tout le monde est épuisé.
- Argos Translate 1.9 (actuel) : C'est un jour, tout le monde est épuisé.
- Hy-MT2 1.8B (Q4_K_M) : Finissons-en, tout le monde est épuisé.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Appelons ça un jour, tout le monde est épuisé.
- TranslateGemma 4B (Q4_K_M) : Arrêtons pour aujourd'hui, tout le monde est fatigué.

**He totally spilled the beans about the launch.**
- Référence : Il a complètement vendu la mèche pour le lancement.
- Argos Translate 1.9 (actuel) : Il a complètement renversé les haricots au sujet du lancement.
- Hy-MT2 1.8B (Q4_K_M) : Il a révélé tout ce qu’il savait au sujet du lancement.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il a complètement renversé les haricots sur le lancement.
- TranslateGemma 4B (Q4_K_M) : Il a complètement révélé les détails de la sortie.

**Don't worry, it's a piece of cake.**
- Référence : Ne t'inquiète pas, c'est du gâteau.
- Argos Translate 1.9 (actuel) : Ne t'inquiète pas, c'est un morceau de gâteau.
- Hy-MT2 1.8B (Q4_K_M) : Ne vous inquiétez pas, c’est une tâche facile.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ne vous inquiétez pas, c'est un morceau de gâteau.
- TranslateGemma 4B (Q4_K_M) : Ne vous inquiétez pas, c'est très facile.

**I'm feeling a bit under the weather today.**
- Référence : Je ne me sens pas très bien aujourd'hui.
- Argos Translate 1.9 (actuel) : Je me sens un peu sous la météo.
- Hy-MT2 1.8B (Q4_K_M) : Je me sens un peu malade aujourd’hui.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je me sens un peu sous la météo aujourd'hui.
- TranslateGemma 4B (Q4_K_M) : Je ne me sens pas très bien aujourd'hui.

**She hit the nail on the head with that comment.**
- Référence : Elle a mis le doigt dessus avec cette remarque.
- Argos Translate 1.9 (actuel) : Elle a frappé le clou sur la tête avec ce commentaire.
- Hy-MT2 1.8B (Q4_K_M) : Elle a dit exactement ce qu’il fallait avec ce commentaire.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Elle frappa le clou sur la tête avec ce commentaire.
- TranslateGemma 4B (Q4_K_M) : Elle a tout résumé avec cette remarque.

**That's the last straw, I'm out of here.**
- Référence : C'est la goutte d'eau qui fait déborder le vase, je m'en vais.
- Argos Translate 1.9 (actuel) : C'est la dernière paille, je m'en vais.
- Hy-MT2 1.8B (Q4_K_M) : C’est la dernière goutte d’eau qui fait déborder le vase : je m’en vais.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est la dernière goutte, je m'en vais.
- TranslateGemma 4B (Q4_K_M) : C'est la goutte d'eau, je quitte les lieux.

**Hang on a sec, let me pull up the numbers.**
- Référence : Attends une seconde, je sors les chiffres.
- Argos Translate 1.9 (actuel) : Attendez une seconde, laissez-moi relever les chiffres.
- Hy-MT2 1.8B (Q4_K_M) : Attendez un instant, laissez-moi afficher les chiffres.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Attendez une seconde, laissez-moi tirer les chiffres.
- TranslateGemma 4B (Q4_K_M) : Attendez une seconde, laissez-moi consulter les chiffres.

**So basically, what we're gonna do is swap out the old board.**
- Référence : Donc en gros, ce qu'on va faire, c'est remplacer l'ancienne carte.
- Argos Translate 1.9 (actuel) : Donc en gros, ce qu'on va faire c'est échanger l'ancienne planche.
- Hy-MT2 1.8B (Q4_K_M) : En fait, ce que nous allons faire, c’est remplacer le vieux panneau.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Donc, en gros, ce qu'on va faire, c'est d'échanger l'ancienne planche.
- TranslateGemma 4B (Q4_K_M) : Donc, en substance, ce que nous allons faire, c'est remplacer la vieille carte.

**It's not rocket science, you just plug it in.**
- Référence : Ce n'est pas sorcier, il suffit de le brancher.
- Argos Translate 1.9 (actuel) : Ce n'est pas de la science des fusées, tu le branches.
- Hy-MT2 1.8B (Q4_K_M) : Ce n’est pas une science-fiction : il suffit de le connecter.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ce n'est pas de la science-fiction, il suffit de le brancher.
- TranslateGemma 4B (Q4_K_M) : Ce n'est pas de la science, il suffit de le brancher.

**I'll give you a heads-up before we go live.**
- Référence : Je te préviens avant qu'on passe en direct.
- Argos Translate 1.9 (actuel) : Je vous préviens avant qu'on parte vivre.
- Hy-MT2 1.8B (Q4_K_M) : Je vous envoie un avertissement avant que nous commencions à vivre.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je te préviens avant qu'on vive.
- TranslateGemma 4B (Q4_K_M) : Je vous donnerai un avertissement avant que nous ne commencions.

**You guys rock, thanks for sticking around.**
- Référence : Vous êtes géniaux, merci d'être restés.
- Argos Translate 1.9 (actuel) : Vous êtes rock, merci de rester là.
- Hy-MT2 1.8B (Q4_K_M) : Vous êtes formidables, merci de rester.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Les gars rock, merci d'être restés.
- TranslateGemma 4B (Q4_K_M) : Vous êtes géniaux, merci d'avoir participé.

**Smash that like button if you learned something.**
- Référence : Lâchez un like si vous avez appris quelque chose.
- Argos Translate 1.9 (actuel) : Frappe ça comme un bouton si tu as appris quelque chose.
- Hy-MT2 1.8B (Q4_K_M) : Cliquez sur le bouton « Like » si vous avez appris quelque chose.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Brisez ce bouton si vous avez appris quelque chose.
- TranslateGemma 4B (Q4_K_M) : Appuyez sur le bouton "J'aime" si vous avez appris quelque chose.

**We're on the same page, right?**
- Référence : On est d'accord, n'est-ce pas ?
- Argos Translate 1.9 (actuel) : On est sur la même page, non ?
- Hy-MT2 1.8B (Q4_K_M) : Nous sommes d’accord, n’est-ce pas ?
- Opus-MT (opus-mt-tc-big-en-fr, int8) : On est sur la même longueur d'onde, non ?
- TranslateGemma 4B (Q4_K_M) : Nous sommes donc d'accord, n'est-ce pas ?

**Let me know what you think down in the comments.**
- Référence : Dites-moi ce que vous en pensez dans les commentaires.
- Argos Translate 1.9 (actuel) : Dites-moi ce que vous pensez dans les commentaires.
- Hy-MT2 1.8B (Q4_K_M) : Dites-moi ce que vous en pensez dans les commentaires.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Dites-moi ce que vous pensez dans les commentaires.
- TranslateGemma 4B (Q4_K_M) : N'hésitez pas à me faire part de vos commentaires ci-dessous.

**That's a whole other can of worms.**
- Référence : Ça, c'est une tout autre histoire.
- Argos Translate 1.9 (actuel) : C'est une autre boîte de vers.
- Hy-MT2 1.8B (Q4_K_M) : C’est une autre série de problèmes.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est une autre boîte de vers.
- TranslateGemma 4B (Q4_K_M) : Cela ouvre une nouvelle série de complications.

**I could go on and on about this, but let's move on.**
- Référence : Je pourrais en parler pendant des heures, mais passons à la suite.
- Argos Translate 1.9 (actuel) : Je pourrais continuer, mais passons à autre chose.
- Hy-MT2 1.8B (Q4_K_M) : Je pourrais continuer indéfiniment sur ce sujet, mais continuons plutôt.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je pourrais continuer encore et encore, mais passons à autre chose.
- TranslateGemma 4B (Q4_K_M) : Je pourrais continuer pendant des heures, mais passons à autre chose.

**The update kind of broke everything, to be fair.**
- Référence : Pour être honnête, la mise à jour a un peu tout cassé.
- Argos Translate 1.9 (actuel) : La mise à jour a tout cassé, pour être juste.
- Hy-MT2 1.8B (Q4_K_M) : Pour être honnête, cette mise à jour a tout bouleversé.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : La mise à jour a tout cassé, pour être juste.
- TranslateGemma 4B (Q4_K_M) : La mise à jour a, en fait, causé de nombreux problèmes.

**He's been working on it around the clock.**
- Référence : Il y travaille jour et nuit.
- Argos Translate 1.9 (actuel) : Il y travaille 24 heures sur 24.
- Hy-MT2 1.8B (Q4_K_M) : Il travaille dessus 24 heures sur 24.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il y travaille sans arrêt.
- TranslateGemma 4B (Q4_K_M) : Il y travaille sans relâche.

**I'm on the fence about buying the new model.**
- Référence : J'hésite encore à acheter le nouveau modèle.
- Argos Translate 1.9 (actuel) : Je suis sur la clôture pour acheter le nouveau modèle.
- Hy-MT2 1.8B (Q4_K_M) : Je suis indécis quant à l’achat du nouveau modèle.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je suis sur le point d'acheter le nouveau modèle.
- TranslateGemma 4B (Q4_K_M) : Je suis hésitant(e) quant à l'achat du nouveau modèle.

**We're running out of time, so I'll keep it short.**
- Référence : On manque de temps, donc je vais faire court.
- Argos Translate 1.9 (actuel) : Nous manquons de temps, donc je vais le garder court.
- Hy-MT2 1.8B (Q4_K_M) : Nous manquons de temps, donc je vais être bref.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous manquons de temps, alors je vais le garder court.
- TranslateGemma 4B (Q4_K_M) : Le temps presse, donc je vais être bref.

**It turned out way better than I expected.**
- Référence : Le résultat est bien meilleur que ce que j'attendais.
- Argos Translate 1.9 (actuel) : Ça s'est avéré bien mieux que prévu.
- Hy-MT2 1.8B (Q4_K_M) : Il s’est avéré bien meilleur que je l’imaginais.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il s'est avéré mieux que je m'y attendais.
- TranslateGemma 4B (Q4_K_M) : Cela s'est avéré bien mieux que ce que j'attendais.

**Long story short, the server went down overnight.**
- Référence : Pour faire court, le serveur est tombé pendant la nuit.
- Argos Translate 1.9 (actuel) : Bref, le serveur est descendu du jour au lendemain.
- Hy-MT2 1.8B (Q4_K_M) : En bref, le serveur est tombé en panne pendant la nuit.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Longue histoire courte, le serveur est tombé en panne du jour au lendemain.
- TranslateGemma 4B (Q4_K_M) : Pour faire simple, le serveur a cessé de fonctionner pendant la nuit.

**Don't beat around the bush, just tell me.**
- Référence : Ne tourne pas autour du pot, dis-le-moi.
- Argos Translate 1.9 (actuel) : Ne vous battez pas autour du buisson, dites-le-moi.
- Hy-MT2 1.8B (Q4_K_M) : Ne tournez pas autour du pot, dites-moi simplement.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ne tournez pas autour du pot, dites-le-moi.
- TranslateGemma 4B (Q4_K_M) : Ne tournons pas autour du pot, dites-moi simplement.

**It's a game changer for small teams.**
- Référence : Ça change complètement la donne pour les petites équipes.
- Argos Translate 1.9 (actuel) : C'est un changement de jeu pour les petites équipes.
- Hy-MT2 1.8B (Q4_K_M) : C’est un changement majeur pour les petites équipes.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est un changeur de jeu pour les petites équipes.
- TranslateGemma 4B (Q4_K_M) : Cela représente une avancée majeure pour les petites équipes.

**I've got a lot on my plate this week.**
- Référence : J'ai beaucoup de choses à gérer cette semaine.
- Argos Translate 1.9 (actuel) : J'ai beaucoup à manger cette semaine.
- Hy-MT2 1.8B (Q4_K_M) : J’ai beaucoup de choses à faire cette semaine.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : J'ai beaucoup dans mon assiette cette semaine.
- TranslateGemma 4B (Q4_K_M) : J'ai beaucoup de travail cette semaine.

**Can you walk me through how this works?**
- Référence : Tu peux m'expliquer comment ça marche, étape par étape ?
- Argos Translate 1.9 (actuel) : Pouvez-vous m'expliquer comment ça marche ?
- Hy-MT2 1.8B (Q4_K_M) : Pouvez-vous m’expliquer comment cela fonctionne ?
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Pouvez-vous m'expliquer comment cela fonctionne ?
- TranslateGemma 4B (Q4_K_M) : Pouvez-vous m'expliquer comment cela fonctionne ?

**Keep an eye on the temperature while it charges.**
- Référence : Surveille la température pendant que ça charge.
- Argos Translate 1.9 (actuel) : Gardez un œil sur la température pendant qu'elle charge.
- Hy-MT2 1.8B (Q4_K_M) : Faites attention à la température pendant qu’il se charge.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Gardez un œil sur la température pendant qu'il se charge.
- TranslateGemma 4B (Q4_K_M) : Surveillez la température pendant la charge.

**That ship has sailed, we can't change it now.**
- Référence : C'est trop tard, on ne peut plus le changer maintenant.
- Argos Translate 1.9 (actuel) : Ce vaisseau a navigué, nous ne pouvons pas le changer maintenant.
- Hy-MT2 1.8B (Q4_K_M) : Ce navire est parti, nous ne pouvons pas le changer maintenant.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ce bateau a navigué, nous ne pouvons pas le changer maintenant.
- TranslateGemma 4B (Q4_K_M) : Ce n'est plus possible, nous ne pouvons plus rien faire.

**We nailed it on the first try.**
- Référence : On a réussi du premier coup.
- Argos Translate 1.9 (actuel) : On l'a cloué au premier essai.
- Hy-MT2 1.8B (Q4_K_M) : Nous avons réussi à le faire en une seule tentative.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous l'avons essayé dès le premier essai.
- TranslateGemma 4B (Q4_K_M) : Nous avons réussi du premier coup.

**To be honest, I dropped the ball on that one.**
- Référence : Pour être honnête, j'ai raté le coche sur ce coup-là.
- Argos Translate 1.9 (actuel) : Pour être honnête, j'ai laissé tomber le ballon.
- Hy-MT2 1.8B (Q4_K_M) : Pour être honnête, j’ai raté dans cette affaire.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Pour être honnête, j'ai laissé tomber la balle sur celui-là.
- TranslateGemma 4B (Q4_K_M) : Pour être honnête, j'ai manqué cette occasion.

**I'm gonna go out on a limb and say it'll work.**
- Référence : Je vais prendre un risque et dire que ça va marcher.
- Argos Translate 1.9 (actuel) : Je vais sortir avec un membre et dire que ça marchera.
- Hy-MT2 1.8B (Q4_K_M) : Je vais prendre un risque et dire que ça fonctionnera.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je vais sortir sur un membre et dire que ça va marcher.
- TranslateGemma 4B (Q4_K_M) : Je vais prendre le risque de dire que ça fonctionnera.

**Let's touch base next week about the budget.**
- Référence : Faisons le point la semaine prochaine sur le budget.
- Argos Translate 1.9 (actuel) : Touchons la base la semaine prochaine au sujet du budget.
- Hy-MT2 1.8B (Q4_K_M) : Discutons du budget la semaine prochaine.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Touchons la base la semaine prochaine sur le budget.
- TranslateGemma 4B (Q4_K_M) : Parlons-en la semaine prochaine concernant le budget.

**The battery life is through the roof.**
- Référence : L'autonomie de la batterie est exceptionnelle.
- Argos Translate 1.9 (actuel) : La durée de vie de la batterie passe par le toit.
- Hy-MT2 1.8B (Q4_K_M) : La durée de vie de la batterie est excellente.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : La durée de vie de la batterie passe par le toit.
- TranslateGemma 4B (Q4_K_M) : L'autonomie de la batterie est exceptionnelle.

**It's raining cats and dogs out there.**
- Référence : Il pleut des cordes dehors.
- Argos Translate 1.9 (actuel) : Il pleut des chats et des chiens dehors.
- Hy-MT2 1.8B (Q4_K_M) : Il pleut à verse dehors.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il pleut des chats et des chiens.
- TranslateGemma 4B (Q4_K_M) : Il pleut des cordes dehors.

**I'll take it with a grain of salt.**
- Référence : Je vais prendre ça avec des pincettes.
- Argos Translate 1.9 (actuel) : Je le prends avec un grain de sel.
- Hy-MT2 1.8B (Q4_K_M) : Je le prendrai avec prudence.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je vais le prendre avec un grain de sel.
- TranslateGemma 4B (Q4_K_M) : Je prendrai cette information avec prudence.

**Bear with me, this part is a bit tricky.**
- Référence : Soyez patients, cette partie est un peu délicate.
- Argos Translate 1.9 (actuel) : Cette partie est un peu délicate.
- Hy-MT2 1.8B (Q4_K_M) : Attendez un instant, cette partie est un peu difficile.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Soutenez-moi, cette partie est un peu délicate.
- TranslateGemma 4B (Q4_K_M) : Soyez patient, cette partie est un peu délicate.
