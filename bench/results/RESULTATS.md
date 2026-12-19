# Banc d'essai de la traduction

Machine : runner GitHub, 4 cœurs, sans carte graphique. COMET : wmt22-comet-da (sur 100).

| Système | COMET oral | COMET presse | chrF oral | chrF presse | ms/phrase (oral) |
| --- | --- | --- | --- | --- | --- |
| Opus-MT (opus-mt-tc-big-en-fr, int8) | 69.5 | 84.2 | 53.5 | 63.8 | 144 |

## Phrases orales, côte à côte

**I'm not gonna lie, that wasn't my cup of tea.**
- Référence : Je ne vais pas mentir, ce n'était pas trop mon truc.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je ne vais pas mentir, ce n'était pas ma tasse de thé.

**Break a leg tonight, you're gonna crush it.**
- Référence : Merde pour ce soir, tu vas tout déchirer.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Casse une jambe ce soir, tu vas l'écraser.

**We'll cross that bridge when we come to it.**
- Référence : On verra ça le moment venu.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous traverserons ce pont quand nous y arriverons.

**Honestly, it costs an arm and a leg.**
- Référence : Franchement, ça coûte un bras.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Honnêtement, cela coûte un bras et une jambe.

**Let's call it a day, everyone's exhausted.**
- Référence : On s'arrête là pour aujourd'hui, tout le monde est épuisé.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Appelons-le un jour, tout le monde est épuisé.

**He totally spilled the beans about the launch.**
- Référence : Il a complètement vendu la mèche pour le lancement.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il a complètement renversé les haricots sur le lancement.

**Don't worry, it's a piece of cake.**
- Référence : Ne t'inquiète pas, c'est du gâteau.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ne vous inquiétez pas, c'est un morceau de gâteau.

**I'm feeling a bit under the weather today.**
- Référence : Je ne me sens pas très bien aujourd'hui.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je me sens un peu sous la météo aujourd'hui.

**She hit the nail on the head with that comment.**
- Référence : Elle a mis le doigt dessus avec cette remarque.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Elle frappa un clou sur la tête avec ce commentaire.

**That's the last straw, I'm out of here.**
- Référence : C'est la goutte d'eau qui fait déborder le vase, je m'en vais.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est la dernière goutte, je m'en vais.

**Hang on a sec, let me pull up the numbers.**
- Référence : Attends une seconde, je sors les chiffres.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Attendez une seconde, laissez-moi tirer les chiffres.

**So basically, what we're gonna do is swap out the old board.**
- Référence : Donc en gros, ce qu'on va faire, c'est remplacer l'ancienne carte.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Donc, en gros, ce qu'on va faire, c'est d'échanger l'ancienne planche.

**It's not rocket science, you just plug it in.**
- Référence : Ce n'est pas sorcier, il suffit de le brancher.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ce n'est pas de la science-fiction, il suffit de le brancher.

**I'll give you a heads-up before we go live.**
- Référence : Je te préviens avant qu'on passe en direct.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je te préviens avant qu'on vive.

**You guys rock, thanks for sticking around.**
- Référence : Vous êtes géniaux, merci d'être restés.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Les gars rock, merci d'être restés.

**Smash that like button if you learned something.**
- Référence : Lâchez un like si vous avez appris quelque chose.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Brisez ce bouton si vous avez appris quelque chose.

**We're on the same page, right?**
- Référence : On est d'accord, n'est-ce pas ?
- Opus-MT (opus-mt-tc-big-en-fr, int8) : On est sur la même longueur d'onde, non ?

**Let me know what you think down in the comments.**
- Référence : Dites-moi ce que vous en pensez dans les commentaires.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Dites-moi ce que vous pensez dans les commentaires.

**That's a whole other can of worms.**
- Référence : Ça, c'est une tout autre histoire.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est une autre boîte de vers.

**I could go on and on about this, but let's move on.**
- Référence : Je pourrais en parler pendant des heures, mais passons à la suite.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je pourrais continuer encore et encore, mais passons à autre chose.

**The update kind of broke everything, to be fair.**
- Référence : Pour être honnête, la mise à jour a un peu tout cassé.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : La mise à jour a tout cassé, pour être juste.

**He's been working on it around the clock.**
- Référence : Il y travaille jour et nuit.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il y travaille sans arrêt.

**I'm on the fence about buying the new model.**
- Référence : J'hésite encore à acheter le nouveau modèle.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je suis sur le point d'acheter le nouveau modèle.

**We're running out of time, so I'll keep it short.**
- Référence : On manque de temps, donc je vais faire court.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous manquons de temps, alors je vais le garder court.

**It turned out way better than I expected.**
- Référence : Le résultat est bien meilleur que ce que j'attendais.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il s'est avéré bien mieux que je m'y attendais.

**Long story short, the server went down overnight.**
- Référence : Pour faire court, le serveur est tombé pendant la nuit.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Longue histoire courte, le serveur est tombé en panne du jour au lendemain.

**Don't beat around the bush, just tell me.**
- Référence : Ne tourne pas autour du pot, dis-le-moi.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ne tournez pas autour du pot, dites-le-moi.

**It's a game changer for small teams.**
- Référence : Ça change complètement la donne pour les petites équipes.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : C'est un changeur de jeu pour les petites équipes.

**I've got a lot on my plate this week.**
- Référence : J'ai beaucoup de choses à gérer cette semaine.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : J'ai beaucoup dans mon assiette cette semaine.

**Can you walk me through how this works?**
- Référence : Tu peux m'expliquer comment ça marche, étape par étape ?
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Pouvez-vous m'expliquer comment cela fonctionne ?

**Keep an eye on the temperature while it charges.**
- Référence : Surveille la température pendant que ça charge.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Gardez un œil sur la température pendant qu'il se charge.

**That ship has sailed, we can't change it now.**
- Référence : C'est trop tard, on ne peut plus le changer maintenant.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Ce bateau a navigué, nous ne pouvons pas le changer maintenant.

**We nailed it on the first try.**
- Référence : On a réussi du premier coup.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Nous l'avons essayé dès le premier essai.

**To be honest, I dropped the ball on that one.**
- Référence : Pour être honnête, j'ai raté le coche sur ce coup-là.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Pour être honnête, j'ai laissé tomber la balle sur celui-là.

**I'm gonna go out on a limb and say it'll work.**
- Référence : Je vais prendre un risque et dire que ça va marcher.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je vais sortir sur un membre et dire que ça va marcher.

**Let's touch base next week about the budget.**
- Référence : Faisons le point la semaine prochaine sur le budget.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Touchons la base la semaine prochaine sur le budget.

**The battery life is through the roof.**
- Référence : L'autonomie de la batterie est exceptionnelle.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : La durée de vie de la batterie passe par le toit.

**It's raining cats and dogs out there.**
- Référence : Il pleut des cordes dehors.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Il pleut des chats et des chiens.

**I'll take it with a grain of salt.**
- Référence : Je vais prendre ça avec des pincettes.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Je vais le prendre avec un grain de sel.

**Bear with me, this part is a bit tricky.**
- Référence : Soyez patients, cette partie est un peu délicate.
- Opus-MT (opus-mt-tc-big-en-fr, int8) : Soutenez-moi, cette partie est un peu délicate.
