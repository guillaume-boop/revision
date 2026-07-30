// Banque de questions — Introduction aux LLMs (ESGI Paris)
// s = séance, q = question, o = options, a = index de la bonne réponse, e = explication
const QUESTIONS = [

/* ============================ SÉANCE 1 ============================ */
{s:1,q:"Quelle granularité de tokenisation les LLMs modernes utilisent-ils ?",
 o:["Le mot entier","Le caractère","Le sous-mot","La phrase"],a:2,
 e:"Le sous-mot (BPE, WordPiece, SentencePiece) est le bon compromis : vocabulaire fini, mots inconnus décomposables, formes fléchies rassemblées. Vocabulaires typiques : 30k–100k tokens."},

{s:1,q:"Quel est le principal défaut d'une tokenisation par caractère ?",
 o:["Elle produit des séquences très longues et peu de sémantique par unité","Elle ne gère pas les mots inconnus","Elle nécessite un vocabulaire de plus de 100 000 entrées","Elle perd l'ordre des mots"],a:0,
 e:"Par caractère : séquences très longues, et chaque unité ne porte presque aucune sémantique. Par mot : problème inverse (mots rares, néologismes, formes fléchies)."},

{s:1,q:"Quelle technique donne la forme canonique d'un mot en tenant compte de sa catégorie grammaticale ?",
 o:["Le stemming","La lemmatisation","Le stop-word filtering","La tokenisation"],a:1,
 e:"La lemmatisation trouve le lemme en tenant compte du contexte grammatical (« courais » → « courir »). Le stemming tronque brutalement (« courais » → « cour », qui n'est pas un vrai mot)."},

{s:1,q:"Dans la phrase « les allées du parc », quel est le lemme de « allées » ?",
 o:["allé","aller","allée","alle"],a:2,
 e:"Ici « allées » est un nom commun : son lemme est le singulier « allée ». S'il s'agissait du participe passé (« elles sont allées »), le lemme serait « aller ». Le contexte grammatical change le lemme."},

{s:1,q:"Un stemmer applique la troncature à « courais », « courons », « courir ». Que produit-il ?",
 o:["« courir » pour les trois","« cour » pour les trois","« course » pour les trois","Une erreur, car « cour » n'est pas un mot"],a:1,
 e:"Le stemming coupe la fin selon des règles fixes et produit « cour » — qui n'est pas un mot réel du lexique, ce qui est acceptable pour un stemmer."},

{s:1,q:"Que sont les stop words ?",
 o:["Des mots interdits par la modération","Des mots si fréquents qu'ils ne portent pas de sens discriminant","Des tokens de fin de séquence","Des mots absents du vocabulaire du modèle"],a:1,
 e:"« le », « de », « et », « un »… Souvent retirés en pré-traitement, mais pas toujours : dans « Être ou ne pas être », les stop words portent tout le sens."},

{s:1,q:"Que dit la loi de Zipf ?",
 o:["Tous les mots d'une langue sont à peu près équiprobables","Le mot de rang n apparaît environ n fois moins souvent que le premier","La fréquence d'un mot croît avec sa longueur","Le vocabulaire d'une langue est borné à 50 000 mots"],a:1,
 e:"Le mot le plus fréquent apparaît ~2× plus que le 2e, ~3× plus que le 3e… Conséquence : ~100 mots couvrent ~50 % de tout texte, et la grande majorité du vocabulaire est très rare."},

{s:1,q:"Quelle conséquence pratique la loi de Zipf a-t-elle pour l'entraînement des modèles ?",
 o:["Il faut supprimer tous les mots rares","Les modèles doivent gérer des données très déséquilibrées","Le vocabulaire optimal fait exactement 100 mots","Il faut trier le corpus par fréquence"],a:1,
 e:"Une poignée de mots domine massivement les occurrences alors que l'immense majorité du vocabulaire est très rare : la distribution est extrêmement déséquilibrée."},

{s:1,q:"Un modèle ML est défini dans le cours comme…",
 o:["une base de règles écrites à la main","une fonction paramétrique dont on calibre les paramètres θ","un graphe de connaissances","un automate à états finis"],a:1,
 e:"ŷ = f(x ; θ). Apprendre = trouver les θ qui minimisent l'écart entre la prédiction ŷ et la vraie réponse y."},

{s:1,q:"Quelle fonction de perte est citée pour une classification binaire (spam / non-spam) ?",
 o:["L'erreur quadratique moyenne","La cross-entropy","La divergence KL","La perte de Huber"],a:1,
 e:"La cross-entropy. Plus elle est faible, mieux le modèle prédit."},

{s:1,q:"Pourquoi ne résout-on pas « dérivée = 0 » directement pour entraîner un réseau de neurones ?",
 o:["Parce que la fonction de perte n'est pas dérivable","Parce que la fonction de perte est très complexe, non linéaire et multidimensionnelle","Parce que les GPU ne savent pas calculer de dérivées","Parce que le minimum n'existe jamais"],a:1,
 e:"Impossible de résoudre le problème analytiquement : on procède itérativement par descente de gradient."},

{s:1,q:"Dans la règle θ ← θ − η·∇L(θ), que représente η ?",
 o:["Le gradient","Le learning rate (taux d'apprentissage)","Le nombre d'époques","La taille du batch"],a:1,
 e:"η est le taux d'apprentissage, un hyperparamètre crucial. ∇L(θ) est le gradient, qui pointe dans la direction de la pente ascendante — d'où le signe moins."},

{s:1,q:"Pourquoi soustrait-on le gradient plutôt que de l'ajouter ?",
 o:["Parce que le gradient pointe dans la direction de la pente ascendante","Parce que le gradient est toujours négatif","Pour éviter le surapprentissage","Pour normaliser les poids"],a:0,
 e:"Le gradient indique la direction dans laquelle la perte augmente le plus vite ; on avance donc dans la direction opposée pour la réduire."},

{s:1,q:"La rétropropagation calcule les gradients…",
 o:["de l'entrée vers la sortie, couche par couche","de la sortie vers l'entrée, via la règle de la chaîne","simultanément pour toutes les couches, sans ordre","uniquement pour la dernière couche"],a:1,
 e:"Backward pass : ∂L/∂θ₁ ← ∂L/∂θ₂ ← ∂L/∂θ₃ ← ∂L/∂ŷ. PyTorch et TensorFlow le font automatiquement (autograd)."},

{s:1,q:"Un modèle atteint 99 % d'accuracy en entraînement et 62 % en test. Diagnostic ?",
 o:["Le modèle est excellent","Il y a du surapprentissage (overfitting)","Le learning rate est trop élevé","Les données de test sont forcément mauvaises"],a:1,
 e:"Écart massif train/test = le modèle mémorise les données d'entraînement au lieu d'en apprendre les patterns généraux."},

{s:1,q:"Laquelle de ces techniques n'est PAS citée comme remède au surapprentissage ?",
 o:["Dropout","Weight decay","Early stopping","Augmenter le learning rate"],a:3,
 e:"Les solutions citées : dropout, weight decay (pénaliser les poids trop grands), early stopping, et surtout plus de données — plus diverses et représentatives, le remède le plus efficace."},

{s:1,q:"Que fait concrètement le dropout ?",
 o:["Il supprime des exemples du jeu d'entraînement","Il désactive aléatoirement des neurones pendant l'entraînement","Il arrête l'entraînement quand la validation stagne","Il réduit la précision numérique des poids"],a:1,
 e:"Désactiver aléatoirement des neurones pendant l'entraînement empêche le réseau de trop dépendre de chemins spécifiques."},

{s:1,q:"« J'ai vu l'homme avec les jumelles. » illustre quel type d'ambiguïté ?",
 o:["Lexicale","Syntaxique","Pragmatique","Ironique"],a:1,
 e:"L'ambiguïté porte sur le rattachement du groupe prépositionnel : c'est de l'ambiguïté syntaxique. « Donne-moi la batterie » serait de l'ambiguïté lexicale."},

{s:1,q:"« Tu peux ouvrir la fenêtre ? » illustre une dépendance…",
 o:["au contexte pragmatique","à la morphologie","à la loi de Zipf","au vocabulaire du tokenizer"],a:0,
 e:"Le sens littéral est une question sur une capacité ; le sens réel est une demande. C'est de la pragmatique."},

{s:1,q:"Quelle librairie Python est recommandée dans le cours pour la lemmatisation et les stop words ?",
 o:["scikit-learn","spaCy","gensim","tiktoken"],a:1,
 e:"spaCy — par exemple `[token for token in doc if not token.is_stop]`."},

/* ============================ SÉANCE 2 ============================ */
{s:2,q:"Quel est le principal défaut du one-hot encoding ?",
 o:["Il perd l'ordre des mots","Il ne capture aucune relation sémantique entre les mots","Il nécessite un entraînement très long","Il ne fonctionne que sur l'anglais"],a:1,
 e:"Avec du one-hot, « chat » et « chien » sont aussi différents que « chat » et « voiture ». S'ajoutent des vecteurs immenses et très creux (sparse)."},

{s:2,q:"Quelle information Bag-of-Words perd-il ?",
 o:["La fréquence des mots","L'ordre des mots","Le vocabulaire","La casse uniquement"],a:1,
 e:"BoW ne compte que des occurrences : « Le chat mange le poisson » = « Le poisson mange le chat »."},

{s:2,q:"Dans TF-IDF, un mot ayant un IDF élevé est…",
 o:["un mot très fréquent dans tout le corpus, donc peu informatif","un mot rare dans le corpus, donc très informatif","un stop word","un mot hors-vocabulaire"],a:1,
 e:"IDF = log(N / df). « le » et « de » apparaissent partout → IDF faible ; « transformer », « tokenisation » → IDF élevé → très informatifs."},

{s:2,q:"Dans Word2Vec, que fait la variante Skip-gram ?",
 o:["Étant donné le contexte, prédire le mot central","Étant donné le mot central, prédire les mots du contexte","Prédire le mot suivant dans la phrase","Reconstruire la phrase à partir de sa moyenne vectorielle"],a:1,
 e:"Skip-gram : mot central → mots du contexte. CBOW fait l'inverse : contexte → mot central."},

{s:2,q:"Quelle citation résume l'intuition de Word2Vec ?",
 o:["« Attention is all you need »","« A word is known by the company it keeps » (Firth, 1957)","« Garbage in, garbage out »","« All models are wrong, some are useful »"],a:1,
 e:"Le sens d'un mot peut être inféré en regardant les mots qui l'entourent — c'est l'hypothèse distributionnelle."},

{s:2,q:"vec(roi) − vec(homme) + vec(femme) ≈ ?",
 o:["vec(roi)","vec(reine)","vec(homme)","un vecteur nul"],a:1,
 e:"Certaines directions de l'espace vectoriel ont un sens : genre, capitale (France→Paris, Allemagne→Berlin), pluriel. C'est une conséquence statistique de l'entraînement sur des milliards de phrases."},

{s:2,q:"Quelle est la différence de source d'information entre Word2Vec et GloVe ?",
 o:["Word2Vec utilise des fenêtres locales, GloVe une matrice de co-occurrence globale","GloVe utilise des fenêtres locales, Word2Vec une matrice globale","Les deux utilisent exactement la même source","GloVe n'utilise que des n-grammes de caractères"],a:0,
 e:"Word2Vec (fenêtres locales, réseau prédictif CBOW/Skip-gram) vs GloVe (matrice de co-occurrence sur tout le corpus, factorisation pondérée). En pratique, résultats similaires sur les benchmarks d'analogies."},

{s:2,q:"Selon GloVe, le sens est encodé par…",
 o:["les probabilités brutes de co-occurrence","les rapports de probabilités de co-occurrence","la longueur des mots","la position dans la phrase"],a:1,
 e:"Exemple : P(solide|glace)/P(solide|vapeur) ≫ 1, P(gaz|glace)/P(gaz|vapeur) ≪ 1, P(eau|·) ≈ 1. Les vecteurs sont entraînés pour que leur produit scalaire reproduise ces rapports."},

{s:2,q:"Quelle est l'idée centrale de FastText ?",
 o:["Utiliser une matrice de co-occurrence globale","Représenter chaque mot comme une somme de vecteurs de n-grammes de caractères","Entraîner un Transformer léger","Supprimer les stop words avant l'entraînement"],a:1,
 e:"« where » → n-grammes <wh, whe, her, ere, re> + <where>. Un mot hors-vocabulaire est décomposable en n-grammes connus, donc reçoit quand même un vecteur approché."},

{s:2,q:"Sur quel type de langues FastText est-il particulièrement robuste ?",
 o:["Les langues à faible vocabulaire","Les langues morphologiquement riches (allemand, finnois, arabe)","Uniquement l'anglais","Les langues sans espaces"],a:1,
 e:"Les formes fléchies partagent des n-grammes, donc des vecteurs proches ; les néologismes et mots hors-vocabulaire sont aussi mieux gérés."},

{s:2,q:"Associez correctement : Word2Vec, GloVe, FastText.",
 o:["Mikolov 2013 / Pennington 2014 / Joulin 2016","Pennington 2013 / Mikolov 2014 / Joulin 2016","Joulin 2013 / Mikolov 2014 / Pennington 2016","Mikolov 2016 / Pennington 2013 / Joulin 2014"],a:0,
 e:"Word2Vec : Mikolov et al. (2013, Google). GloVe : Pennington et al. (2014, Stanford). FastText : Joulin et al. (2016, Facebook AI Research)."},

{s:2,q:"Quel est le problème principal des RNNs sur les longues séquences ?",
 o:["Le gradient qui disparaît","La saturation du softmax","L'explosion du vocabulaire","La perte de l'encodage positionnel"],a:0,
 e:"Les gradients se multiplient à chaque pas ; si chaque terme est < 1, ils deviennent exponentiellement petits et les premiers tokens n'apprennent plus rien."},

{s:2,q:"Quelles architectures ont été proposées comme solutions partielles au gradient qui disparaît ?",
 o:["BERT et GPT","LSTM (1997) et GRU (2014)","CBOW et Skip-gram","FlashAttention et PagedAttention"],a:1,
 e:"LSTM (Hochreiter & Schmidhuber, 1997) avec ses portes de mémoire, et GRU (Cho et al., 2014), version simplifiée du LSTM. Mais la limitation du traitement séquentiel persiste."},

{s:2,q:"Pourquoi un Transformer s'entraîne-t-il plus vite qu'un RNN sur GPU ?",
 o:["Il a beaucoup moins de paramètres","L'attention calcule toutes les relations en parallèle via des opérations matricielles","Il n'utilise pas de rétropropagation","Il traite les tokens par blocs de 10"],a:1,
 e:"Un RNN traite les tokens un par un ; le Transformer, en se débarrassant de la récurrence, permet une parallélisation totale sur GPU."},

{s:2,q:"Dans le mécanisme d'attention, que représente le vecteur Query (Q) ?",
 o:["« Qu'est-ce que je cherche ? »","« Qu'est-ce que je représente ? »","« Quelle information j'apporte ? »","La position du token dans la séquence"],a:0,
 e:"Q = ce que je cherche ; K (Key) = ce que je représente, l'étiquette ; V (Value) = l'information que j'apporte, le contenu."},

{s:2,q:"Dans softmax(QKᵀ/√dₖ)·V, à quoi sert la division par √dₖ ?",
 o:["À normaliser la longueur de la séquence","À éviter que les produits scalaires deviennent trop grands et saturent le softmax","À réduire le nombre de paramètres","À encoder la position des tokens"],a:1,
 e:"Sans cette mise à l'échelle, les produits scalaires grandissent avec la dimension et le softmax devient quasi binaire (saturé), ce qui dégrade les gradients."},

{s:2,q:"Qu'est-ce que la self-attention ?",
 o:["Chaque mot calcule son attention sur les mots d'une autre séquence","Chaque mot d'une séquence calcule son attention sur tous les autres mots de cette même séquence","Le modèle s'auto-évalue à la fin de la génération","Une attention limitée aux 5 tokens précédents"],a:1,
 e:"Chaque token enrichit sa représentation avec le contexte de la même séquence, sans supervision ni annotation manuelle."},

{s:2,q:"À quoi sert le multi-head attention ?",
 o:["À traiter plusieurs phrases simultanément","À permettre à différentes têtes de se spécialiser (syntaxe, sémantique, coréférences…)","À réduire la mémoire consommée","À remplacer l'encodage positionnel"],a:1,
 e:"Plusieurs attentions en parallèle, chaque tête pouvant se spécialiser. GPT-3 : 96 têtes d'attention par couche."},

{s:2,q:"Pourquoi le Transformer a-t-il besoin d'un encodage positionnel ?",
 o:["Parce que l'attention est indépendante de l'ordre des tokens","Pour réduire le coût quadratique","Pour permettre la rétropropagation","Pour gérer les mots hors-vocabulaire"],a:0,
 e:"Sans correction, « Le chat mange le poisson » = « Le poisson mange le chat ». Le papier original utilise des sinus/cosinus ; les modèles modernes utilisent souvent RoPE ou ALiBi."},

{s:2,q:"BERT et GPT diffèrent principalement par…",
 o:["leur tokenizer uniquement","le type d'attention : bidirectionnelle (encodeur) vs causale gauche→droite (décodeur)","le nombre de couches","le fait que GPT n'utilise pas d'attention"],a:1,
 e:"BERT = encodeur seul, attention bidirectionnelle, pour comprendre/classifier. GPT = décodeur seul, attention causale, pour générer. Les LLMs actuels (GPT-5, Claude, LLaMA, Mistral) sont des décodeurs."},

{s:2,q:"Quelle architecture correspond à T5 et BART ?",
 o:["Encodeur seul","Décodeur seul","Encodeur + décodeur","Ni l'un ni l'autre, ce sont des RNNs"],a:2,
 e:"Encodeur + décodeur, adapté aux tâches de type traduction et résumé."},

{s:2,q:"Vrai ou faux : Word2Vec résout l'ambiguïté du mot « batterie ».",
 o:["Vrai, grâce aux analogies vectorielles","Faux, ses embeddings sont statiques : un seul vecteur par mot","Vrai, si on augmente la dimension à 300","Faux, mais GloVe le résout"],a:1,
 e:"Un seul vecteur par mot, indépendamment du contexte. Ce sont les Transformers qui produisent des embeddings contextuels et résolvent ce problème."},

/* ============================ SÉANCE 3 ============================ */
{s:3,q:"Quelle est la différence entre BPE et WordPiece ?",
 o:["BPE fusionne la paire la plus fréquente ; WordPiece celle qui maximise la vraisemblance du corpus","WordPiece fusionne la paire la plus fréquente ; BPE maximise la vraisemblance","BPE travaille sur des mots, WordPiece sur des caractères","Ils sont identiques, seul le nom change"],a:0,
 e:"C'est LE critère de fusion qui les distingue. WordPiece fusionne a et b si les voir ensemble est plus probable que les voir séparément ; ses sous-mots de continuation sont préfixés par ##."},

{s:3,q:"Pourquoi le byte-level BPE ne produit-il jamais de token [UNK] ?",
 o:["Parce que son vocabulaire contient tous les mots de la langue","Parce que son vocabulaire de base contient les 256 octets possibles","Parce qu'il supprime les caractères inconnus","Parce qu'il utilise SentencePiece en secours"],a:1,
 e:"Les 256 octets couvrent tout l'Unicode : n'importe quel texte, dans n'importe quelle langue ou encodage, est représentable. Un BPE partant des caractères Unicode (~150 000) serait trop grand et incomplet."},

{s:3,q:"Quelle est l'innovation clé de SentencePiece ?",
 o:["Il fusionne les paires les plus fréquentes","Il fonctionne directement sur le texte brut, en encodant l'espace comme un caractère ▁","Il ne conserve que les 30 000 mots les plus fréquents","Il apprend le vocabulaire pendant le pré-entraînement du modèle"],a:1,
 e:"Pas d'hypothèse sur les espaces (utile pour le chinois, le japonais, le thaï), et le processus est déterministe et réversible : on retrouve toujours le texte original."},

{s:3,q:"Quel algorithme de tokenisation BERT utilise-t-il ?",
 o:["Byte-level BPE","WordPiece","SentencePiece","Unigram sur bytes"],a:1,
 e:"BERT, DistilBERT et ELECTRA utilisent WordPiece (vocabulaire de 30 522 tokens pour BERT)."},

{s:3,q:"Qu'est-ce que la « fertilité » d'un tokenizer ?",
 o:["Le nombre de règles de fusion apprises","Le nombre de tokens produits par mot pour un texte donné","La taille de son vocabulaire","Le nombre de langues qu'il couvre"],a:1,
 e:"Elle dépend du couple (tokenizer, texte) : à vocabulaire égal, une langue morphologiquement riche ou mal représentée a une fertilité plus élevée → séquences plus longues → coût d'inférence supérieur et contexte rempli plus vite."},

{s:3,q:"Quand le tokenizer est-il entraîné ?",
 o:["En même temps que le modèle, à chaque époque","Une fois pour toutes, avant le pré-entraînement du modèle","Après l'alignement RLHF","À chaque requête d'inférence"],a:1,
 e:"Vocabulaire fixe appris une fois, sur un grand échantillon de texte, puis utilisé en simple pré-traitement — jamais ré-entraîné avec le modèle. Changer de tokenizer implique de ré-entraîner le modèle depuis zéro."},

{s:3,q:"Sur « aaabdaaabac », quelle est la première règle de fusion apprise par BPE ?",
 o:["ab → Y","aa → X","ac → Z","bd → W"],a:1,
 e:"Comptage des paires : {aa: 4, ab: 2, bd: 1, da: 1, ba: 1, ac: 1}. La plus fréquente est « aa » → nouveau token. La chaîne devient « XabdXabac »."},

{s:3,q:"Quel est l'ordre de grandeur du vocabulaire de LLaMA 3 ?",
 o:["~32 000","~50 000","~128 000","~500 000"],a:2,
 e:"LLaMA 3 : 128 256 tokens (tiktoken/BPE), contre 32 000 pour LLaMA 1/2. La tendance est à la hausse (50k → 200k) pour améliorer la couverture multilingue."},

{s:3,q:"Quelle est la tâche du pré-entraînement d'un modèle décodeur ?",
 o:["Classer des documents par thème","Prédire le token suivant à partir des tokens précédents","Reconstituer des mots masqués au milieu du texte","Comparer deux réponses et choisir la meilleure"],a:1,
 e:"Causal Language Modeling. Aucune annotation humaine nécessaire : la cible est déjà dans le texte, donc tout texte brut fournit gratuitement ses paires (input, cible)."},

{s:3,q:"Pourquoi le pré-entraînement ne nécessite-t-il aucune annotation humaine ?",
 o:["Parce que des annotateurs ont pré-étiqueté Common Crawl","Parce que la cible (le token suivant) est déjà présente dans le texte lui-même","Parce que le modèle génère ses propres labels par RL","Parce qu'on n'utilise que du texte déjà structuré (Wikipedia)"],a:1,
 e:"C'est l'auto-supervision : tout texte brut est une donnée d'entraînement gratuite."},

{s:3,q:"Combien de tokens d'entraînement pour LLaMA 3 (ordre de grandeur donné en cours) ?",
 o:["~300 milliards","~1 400 milliards","~15 000 milliards","~150 milliards"],a:2,
 e:"LLaMA 3 : ~15 000 milliards de tokens, contre ~300 milliards pour GPT-3."},

{s:3,q:"Quel corpus correspond à « Common Crawl filtré et nettoyé par Google » ?",
 o:["The Pile","C4","FineWeb","OpenAssistant"],a:1,
 e:"C4 (~750 Go). The Pile (EleutherAI, 2020) = 22 sous-corpus, 825 Go. FineWeb (Hugging Face, 2024) = Common Crawl filtré avec déduplication poussée, 15 000 Md tokens."},

{s:3,q:"Qu'est-ce que la contamination des données d'entraînement ?",
 o:["La présence de contenus toxiques dans le corpus","La fuite de benchmarks d'évaluation dans les données de pré-entraînement","La duplication de documents identiques","L'inclusion de données personnelles (PII)"],a:1,
 e:"Si le benchmark ou ses corrigés ont été vus à l'entraînement, le modèle les « a déjà vus » → scores gonflés artificiellement, sans réelle généralisation."},

{s:3,q:"Que recommandaient Kaplan et al. (2020) à budget de calcul fixé ?",
 o:["Prioriser la taille du modèle","Prioriser la quantité de données","Faire croître les deux au même rythme","Prioriser la qualité du tokenizer"],a:0,
 e:"Cette recommandation a motivé des modèles comme GPT-3 (175B) ou Gopher (280B). Hoffmann et al. (2022) montreront que cette méthodologie sous-estimait l'importance des données."},

{s:3,q:"Quelle est la règle empirique de Chinchilla (Hoffmann et al., 2022) ?",
 o:["~2 tokens d'entraînement par paramètre","~20 tokens d'entraînement par paramètre","~200 tokens d'entraînement par paramètre","Un ratio indépendant du nombre de paramètres"],a:1,
 e:"À budget de calcul fixé, taille du modèle et nombre de tokens doivent croître au même rythme : environ 20 tokens par paramètre."},

{s:3,q:"Chinchilla (70 Md, 1 400 Md tokens) comparé à Gopher (280 Md, 300 Md tokens) :",
 o:["Chinchilla est moins bon mais moins cher","Chinchilla surpasse Gopher sur la quasi-totalité des benchmarks, à coût de calcul égal","Les deux sont équivalents","Gopher surpasse Chinchilla grâce à sa taille"],a:1,
 e:"4× plus petit, ~4,7× plus de tokens, coût identique — et meilleur. Conclusion : beaucoup de modèles de l'époque étaient sous-entraînés, pas trop petits."},

{s:3,q:"Pourquoi LLaMA entraîne-t-il des modèles plus petits que l'optimum Chinchilla, sur encore plus de tokens ?",
 o:["Pour réduire le coût de l'entraînement","Pour réduire durablement le coût d'inférence","Pour éviter le surapprentissage","Pour respecter les contraintes de droit d'auteur"],a:1,
 e:"« Compute-optimal » (moins cher à entraîner) ≠ « inference-optimal » (moins cher à faire tourner ensuite). Un modèle déployé est inféré des milliards de fois."},

{s:3,q:"Pourquoi un modèle seulement pré-entraîné répond-il mal à « Explique-moi la photosynthèse » ?",
 o:["Il ne connaît pas la photosynthèse","Il n'a appris qu'à continuer du texte : il peut enchaîner d'autres questions au lieu de répondre","Son tokenizer ne gère pas le mot","La question est trop longue pour son contexte"],a:1,
 e:"Le modèle de base imite la distribution du web, qui contient autant de questions que de réponses. Rien ne le pousse à répondre plutôt qu'à continuer la liste."},

{s:3,q:"Pendant le SFT, sur quels tokens la perte est-elle calculée ?",
 o:["Sur l'instruction uniquement","Sur la réponse uniquement","Sur les deux","Sur un échantillon aléatoire des deux"],a:1,
 e:"Même fonction de perte que le pré-entraînement (prédiction du prochain token), mais calculée uniquement sur les tokens de la réponse : l'instruction sert de contexte, pas de cible."},

{s:3,q:"Quel dataset d'instructions a été produit avec Self-Instruct pour environ 600 $ d'API ?",
 o:["FLAN","Alpaca","Dolly","OpenAssistant"],a:1,
 e:"Alpaca (Stanford, 2023) : 52k instructions générées via Self-Instruct avec GPT-3, utilisées pour fine-tuner LLaMA. FLAN reformule des tâches NLP existantes ; Dolly et OpenAssistant sont rédigés par des humains."},

{s:3,q:"Que signifie l'objectif d'alignement HHH (Anthropic) ?",
 o:["High, Heavy, Hard","Helpful, Honest, Harmless","Human, Hybrid, Holistic","Hierarchical, Hybrid, Human-aligned"],a:1,
 e:"Helpful, Honest, Harmless. Après le SFT, un modèle peut rester peu utile, non sûr, ou mal calibré sur les préférences fines."},

{s:3,q:"Quelles sont les trois étapes du RLHF (Ouyang et al., 2022) ?",
 o:["Pré-entraînement, quantisation, déploiement","SFT, entraînement d'un reward model, optimisation RL (PPO)","Tokenization, embeddings, attention","Chunking, retrieval, génération"],a:1,
 e:"Pipeline d'InstructGPT, ancêtre direct de ChatGPT."},

{s:3,q:"Pourquoi demande-t-on aux humains de comparer deux réponses plutôt que d'en noter une seule ?",
 o:["Parce que c'est plus rapide à annoter","Parce qu'un jugement relatif est bien plus fiable et cohérent entre humains qu'un jugement absolu","Parce que le reward model ne sait traiter que des paires","Pour doubler la quantité de données"],a:1,
 e:"Noter une réponse dans l'absolu est trop subjectif ; comparer A et B est cohérent d'un annotateur à l'autre."},

{s:3,q:"À quoi sert la pénalité de divergence KL pendant l'étape RL du RLHF ?",
 o:["À accélérer la convergence de PPO","À empêcher le modèle de trop s'éloigner du modèle SFT initial, donc à éviter le reward hacking","À normaliser les récompenses entre 0 et 1","À réduire la taille du reward model"],a:1,
 e:"Sans ce garde-fou, le modèle apprend à « tricher » avec le reward model en exploitant ses failles, au lieu de vraiment s'améliorer."},

{s:3,q:"Qu'est-ce que le reward hacking ?",
 o:["Le vol des poids d'un reward model","Le modèle exploite les failles du reward model au lieu de réellement s'améliorer","Une attaque par injection de prompt","Une technique d'accélération du RL"],a:1,
 e:"C'est l'une des limites majeures du RLHF, avec la complexité du pipeline (3 modèles) et l'instabilité du RL."},

{s:3,q:"Quelle est la simplification principale apportée par DPO (Rafailov et al., 2023) ?",
 o:["Il supprime le besoin de collecter des préférences humaines","Il supprime le reward model séparé et l'algorithme de RL","Il supprime l'étape de SFT","Il supprime le pré-entraînement"],a:1,
 e:"L'alignement se fait par une seule perte de classification supervisée sur les paires (réponse préférée, réponse rejetée). Attention : DPO ne remplace pas la collecte de préférences humaines, seulement la façon d'optimiser à partir d'elles."},

{s:3,q:"Quel algorithme de RL est utilisé dans le RLHF classique ?",
 o:["GRPO","PPO (Proximal Policy Optimization)","Q-learning","SARSA"],a:1,
 e:"PPO. GRPO apparaîtra plus tard avec DeepSeekMath / DeepSeek-R1 (séance 5)."},

{s:3,q:"Comparé au RLHF, DPO est décrit comme…",
 o:["moins stable et plus coûteux","plus simple et plus stable, largement adopté (Zephyr, Mixtral-Instruct, LLaMA 3)","équivalent en complexité","réservé aux modèles de moins de 1 milliard de paramètres"],a:1,
 e:"RLHF : SFT + reward model + policy RL, sensible et coûteux à régler. DPO : SFT + un seul modèle final, descente de gradient supervisée."},

/* ============================ SÉANCE 4 ============================ */
{s:4,q:"Que mesure le benchmark MMLU ?",
 o:["La génération de code","Des connaissances générales sur 57 matières, en QCM","Le raisonnement mathématique de niveau collège","La complétion de phrase par sens commun"],a:1,
 e:"MMLU (Hendrycks et al., 2020). GSM8K = maths niveau collège ; HumanEval = code ; HellaSwag = sens commun."},

{s:4,q:"Que mesure HumanEval, et comment ?",
 o:["La qualité perçue par des annotateurs humains","La génération de code, évaluée automatiquement par pass@k (exécution contre des tests)","Le raisonnement de sens commun, en QCM","La factualité, par un LLM juge"],a:1,
 e:"Piège classique : « HumanEval » ne veut pas dire « évalué par des humains ». Les 164 problèmes sont écrits à la main par des humains, mais la note est 100 % automatique."},

{s:4,q:"Comment sont construites les mauvaises réponses de HellaSwag ?",
 o:["Au hasard parmi d'autres phrases du corpus","Par filtrage adversarial : on garde les fins qui trompent les modèles tout en restant évidentes pour un humain","Par des annotateurs experts","Par permutation des mots de la bonne réponse"],a:1,
 e:"Adversarial Filtering (Zellers et al., 2019) : le benchmark est conçu spécifiquement pour être dur pour les machines."},

{s:4,q:"Sur quel principe repose le classement de Chatbot Arena (LMSYS) ?",
 o:["Un score automatique calculé par GPT-4","Des comparaisons humaines en aveugle, agrégées par un classement Elo","La moyenne des scores MMLU et HumanEval","Le nombre de téléchargements du modèle"],a:1,
 e:"Des humains comparent en aveugle les réponses de deux modèles au même prompt et votent. Elo : gagner contre un modèle mieux classé rapporte plus de points."},

{s:4,q:"Lequel de ces biais du LLM-as-judge n'a PAS été documenté par Zheng et al. (2023) dans MT-Bench ?",
 o:["Verbosity bias (préférence pour les réponses longues)","Self-enhancement bias (préférence pour son propre style)","Position bias (sensibilité à l'ordre de présentation)","Recency bias (préférence pour les modèles récents)"],a:3,
 e:"Les trois biais documentés sont : verbosity, self-enhancement et position bias."},

{s:4,q:"Quelle est la différence fondamentale entre fine-tuning et prompting ?",
 o:["Le fine-tuning modifie les poids ; le prompting ne modifie que le texte d'entrée, à poids figés","Le prompting modifie les poids ; le fine-tuning modifie le tokenizer","Les deux modifient les poids, à des vitesses différentes","Le prompting nécessite un GPU, pas le fine-tuning"],a:0,
 e:"Fine-tuning/RLHF : coûteux, lent, permanent. Prompting : gratuit, instantané, réversible — c'est l'apprentissage en contexte (in-context learning)."},

{s:4,q:"Quel papier montre le premier qu'un LLM assez grand peut réaliser des tâches en zero-shot ?",
 o:["Brown et al. (2020), GPT-3","Radford et al. (2019), GPT-2","Wei et al. (2022), Chain-of-Thought","Vaswani et al. (2017)"],a:1,
 e:"« Language Models are Unsupervised Multitask Learners » (GPT-2). Brown et al. (2020) — « Language Models are Few-Shot Learners » — porte sur le few-shot."},

{s:4,q:"Que montrent Brown et al. (2020) sur le few-shot prompting ?",
 o:["Que les exemples dégradent la performance des grands modèles","Que le gain du few-shot s'accentue à mesure que le modèle grandit","Que 3 exemples suffisent toujours","Qu'il faut mettre à jour les poids pour en bénéficier"],a:1,
 e:"Un modèle de 175B tire bien plus parti des exemples qu'un petit modèle — le tout sans aucune mise à jour des poids."},

{s:4,q:"Min et al. (2022) remplacent les labels corrects des exemples few-shot par des labels aléatoires. Résultat ?",
 o:["La performance s'effondre sur toutes les tâches","La performance ne se dégrade que peu : le modèle apprend surtout le format de la tâche et l'espace des réponses","La performance s'améliore","Le modèle refuse de répondre"],a:1,
 e:"« Rethinking the Role of Demonstrations » : le modèle ne dépend pas nécessairement de la relation input→output démontrée par les exemples."},

{s:4,q:"Quel prompt déclenche le « zero-shot Chain-of-Thought » (Kojima et al., 2022) ?",
 o:["« Réponds uniquement par un chiffre »","« Let's think step by step »","« Tu es un expert en mathématiques »","« Vérifie ta réponse deux fois »"],a:1,
 e:"Il suffit d'ajouter cette phrase, sans aucun exemple, pour déclencher un raisonnement explicite et améliorer nettement les scores de raisonnement."},

{s:4,q:"En quoi consiste la self-consistency (Wang et al., 2022) ?",
 o:["Vérifier chaque étape avec un modèle séparé","Générer plusieurs chaînes de raisonnement par échantillonnage et garder la réponse majoritaire","Réutiliser le même prompt plusieurs fois pour stabiliser la latence","Contraindre le modèle à ne jamais se contredire dans une même réponse"],a:1,
 e:"On échantillonne (pas de greedy decoding) plusieurs raisonnements pour la même question, puis on retient la réponse finale majoritaire."},

{s:4,q:"Pourquoi doubler la fenêtre de contexte coûte-t-il plus que deux fois plus cher en calcul d'attention ?",
 o:["Parce que le coût est quadratique O(n²) en la longueur de séquence","Parce qu'il faut doubler le nombre de têtes d'attention","Parce que le KV-cache devient inutilisable","Parce que le tokenizer doit être ré-entraîné"],a:0,
 e:"L'attention calcule une interaction entre chaque paire de tokens. Doubler le contexte ≈ quadrupler le calcul d'attention."},

{s:4,q:"Que fait FlashAttention (Dao et al., 2022) ?",
 o:["Il approxime l'attention pour réduire le nombre d'opérations","Il calcule l'attention exacte en minimisant les lectures/écritures en mémoire GPU","Il remplace l'attention par une convolution","Il quantise les poids d'attention en INT4"],a:1,
 e:"Mêmes résultats, bien plus rapide. La complexité théorique reste O(n²) : le gain vient de l'élimination d'un goulot d'étranglement mémoire. FlashAttention-2 (2023) va jusqu'à 2× plus vite via un meilleur partitionnement entre threads/warps."},

{s:4,q:"Quel est le compromis fondamental de la quantisation ?",
 o:["Moins de mémoire et plus de vitesse, au prix d'une légère perte de précision numérique","Plus de mémoire, mais une meilleure qualité de génération","Une fenêtre de contexte plus grande, mais un tokenizer moins fertile","Un entraînement plus rapide, mais une inférence plus lente"],a:0,
 e:"FP16 = 2 octets/paramètre (LLaMA 65B ≈ 130 Go) ; INT4 = 0,5 octet/paramètre (≈ 35 Go). La perte est souvent négligeable jusqu'à 8 ou 4 bits."},

{s:4,q:"Qu'apporte QLoRA (Dettmers et al., 2023) ?",
 o:["Une inférence 8 bits sans perte mesurable","Une quantisation 4 bits + fine-tuning léger LoRA, permettant de fine-tuner un modèle 65B sur un seul GPU de 48 Go","Un nouveau format de KV-cache","Une méthode de retrieval vectoriel"],a:1,
 e:"C'est LLM.int8() (Dettmers et al., 2022) qui traite l'inférence 8 bits sans perte, en isolant les dimensions à forte magnitude (outliers)."},

{s:4,q:"À quoi sert le KV-cache pendant la génération ?",
 o:["À stocker les prompts fréquents pour éviter de les re-facturer","À éviter de recalculer les clés et valeurs d'attention des tokens déjà générés","À compresser les poids du modèle en mémoire","À mettre en cache les réponses complètes du modèle"],a:1,
 e:"Sans lui, générer le token t referait tout le calcul d'attention sur les t−1 tokens précédents : chaque nouveau token coûterait aussi cher que toute la séquence."},

{s:4,q:"Que propose PagedAttention / vLLM (Kwon et al., 2023) ?",
 o:["Gérer la mémoire du KV-cache comme un OS gère la RAM (pagination), pour servir plus de requêtes en parallèle","Paginer les documents d'un système RAG","Découper l'attention en pages de 512 tokens pour réduire la complexité à O(n)","Compresser le contexte en le résumant automatiquement"],a:0,
 e:"Le compromis constant en production reste latence (répondre vite) vs débit (traiter beaucoup de requêtes en parallèle)."},

{s:4,q:"Quel problème le RAG cherche-t-il principalement à résoudre ?",
 o:["La lenteur de l'inférence","Les connaissances figées à la date de coupure et l'absence d'accès aux données privées","Le manque de capacités de raisonnement","La taille excessive des modèles"],a:1,
 e:"Ré-entraîner ou fine-tuner à chaque mise à jour de connaissance serait beaucoup trop coûteux."},

{s:4,q:"Dans un pipeline RAG, comment les passages pertinents sont-ils retrouvés ?",
 o:["Par recherche exacte de mots-clés","Par similarité (ex. cosinus) entre l'embedding de la question et ceux des chunks, dans une base vectorielle","En demandant au LLM de deviner le bon document","Par ordre chronologique des documents"],a:1,
 e:"Question → embedding → recherche des k passages les plus proches → passages + question injectés dans le prompt. Le LLM n'est jamais ré-entraîné."},

{s:4,q:"Quel outil est cité pour la recherche de plus proches voisins parmi des milliards de vecteurs ?",
 o:["FAISS","spaCy","tiktoken","TRL"],a:0,
 e:"FAISS (Facebook AI Similarity Search, Johnson et al., 2019), aux côtés de Pinecone et Chroma. L'embedding des chunks se fait typiquement avec sentence-transformers."},

{s:4,q:"Laquelle de ces affirmations sur le RAG est correcte ?",
 o:["Le RAG rend l'hallucination impossible","Le RAG apporte des connaissances, pas de nouvelles compétences","Le RAG modifie les poids du modèle à chaque requête","Le RAG supprime la contrainte de fenêtre de contexte"],a:1,
 e:"Il ne remplace pas un fine-tuning pour changer le style ou le comportement. Et le modèle peut encore halluciner même avec un contexte pertinent — il n'est pas obligé de s'y tenir."},

{s:4,q:"Lors d'un function calling, qui exécute réellement la fonction ?",
 o:["Le LLM lui-même","L'application appelante","Le tokenizer","Le reward model"],a:1,
 e:"Le LLM décide seulement quand appeler un outil et avec quels arguments, en produisant un appel structuré ; il ne l'exécute jamais lui-même."},

{s:4,q:"Comment Toolformer (Schick et al., 2023) décide-t-il qu'un appel d'outil candidat est utile ?",
 o:["Des annotateurs humains valident chaque appel","Il ne garde l'appel que s'il réduit la perplexité du modèle sur la suite du texte","Il garde tous les appels qui s'exécutent sans erreur","Un reward model note chaque appel"],a:1,
 e:"Critère purement auto-supervisé : le modèle génère des appels candidats, ils sont réellement exécutés, et on compare la perplexité avec vs sans le résultat inséré. Puis SFT sur les exemples filtrés."},

{s:4,q:"Qu'est-ce que la perplexité ?",
 o:["L'exponentielle de la perte d'entraînement : elle mesure la « surprise » du modèle face à la suite réelle du texte","Le nombre moyen de tokens par mot","La variance des poids du modèle","Le taux d'hallucination mesuré sur un benchmark"],a:0,
 e:"Plus la perplexité est basse, plus le modèle attribuait une probabilité élevée aux tokens qui suivent réellement."},

{s:4,q:"Pourquoi ne peut-on pas fine-tuner un LLM pour qu'il « sache » la météo actuelle ?",
 o:["Parce que les données météo sont propriétaires","Parce que les poids sont figés après l'entraînement : une information qui change en continu doit être récupérée à la volée via un outil","Parce que le tokenizer ne gère pas les nombres","Parce que la fenêtre de contexte est trop petite"],a:1,
 e:"Même raisonnement pour l'heure ou les cours de bourse : c'est le rôle des outils (ou du RAG pour des documents)."},

{s:4,q:"Que standardise le Model Context Protocol (MCP), ouvert par Anthropic en 2024 ?",
 o:["Le format des embeddings vectoriels","La façon dont un modèle découvre et appelle des outils externes","Le protocole de compression des KV-caches","Le format des jeux de données d'instructions"],a:1,
 e:"Function calling = la brique de base ; MCP standardise la découverte et l'appel d'outils. LLM + outils + boucle de décision = agent."},

{s:4,q:"Quelle était la fenêtre de contexte de GPT-3 (2020) ?",
 o:["512 tokens","2 048 tokens","8 192 tokens","128 000 tokens"],a:1,
 e:"GPT-3 : 2 048 tokens. GPT-4 : 8k–128k selon la variante ; Claude 3+ : ~200k ; Gemini 1.5 : ~1 à 2 millions (annoncé)."},

/* ============================ SÉANCE 5 ============================ */
{s:5,q:"Quelle est la différence entre le function calling et un agent ?",
 o:["Aucune, ce sont deux noms pour la même chose","Function calling : 1 question → 1 appel → 1 réponse ; agent : 1 objectif → N cycles raisonner/agir/observer","L'agent n'utilise jamais d'outils","Le function calling nécessite un fine-tuning, pas l'agent"],a:1,
 e:"LLM + outils + boucle de décision = agent. Trois briques : agir en boucle (ReAct), planifier (ToT, ReWOO), se souvenir (MemGPT, Generative Agents)."},

{s:5,q:"Quel est le cycle caractéristique de ReAct ?",
 o:["Planner → Worker → Solver","Thought → Action → Observation","Encode → Retrieve → Generate","Sample → Score → Select"],a:1,
 e:"ReAct (Yao et al., 2022/2023) combine le Chain-of-Thought avec des appels d'outils, en boucle. Chaque observation enrichit le contexte de l'étape suivante et permet de corriger la trajectoire."},

{s:5,q:"Quelle est la limite structurelle de ReAct que Tree of Thoughts corrige ?",
 o:["ReAct ne peut pas appeler d'outils","ReAct suit une seule trajectoire linéaire, sans exploration ni retour en arrière","ReAct consomme trop peu de tokens","ReAct nécessite un reward model"],a:1,
 e:"ToT génère plusieurs raisonnements candidats à chaque étape, les évalue (le modèle s'auto-juge) et explore l'arbre (BFS/DFS) avec backtracking."},

{s:5,q:"Sur le jeu du 24, quels résultats Tree of Thoughts obtient-il face au CoT classique ?",
 o:["74 % contre 4 %","50 % contre 45 %","90 % contre 80 %","24 % contre 4 %"],a:0,
 e:"Le jeu du 24 (combiner 4 nombres avec + − × ÷ pour obtenir 24) demande d'explorer plusieurs combinaisons et de revenir en arrière : un cas où l'exploration bat largement le CoT."},

{s:5,q:"Quelles sont les trois composantes de ReWOO (Xu et al., 2023) ?",
 o:["Thought, Action, Observation","Planner, Worker, Solver","Encoder, Decoder, Judge","Retriever, Reranker, Generator"],a:1,
 e:"Reasoning WithOut Observation : le Planner génère TOUT le plan d'appels d'un coup, le Worker les exécute, le Solver rédige la réponse finale."},

{s:5,q:"Quel est le principal avantage de ReWOO sur ReAct ?",
 o:["Il est plus adaptatif face à un résultat inattendu","Il réduit fortement le coût en tokens (÷5 sur HotpotQA)","Il ne nécessite aucun outil","Il supprime le besoin de planification"],a:1,
 e:"Contrepartie : ReWOO n'est pas adaptatif — si un résultat surprend, il faut re-planifier explicitement. Ses performances sont légèrement supérieures à ReAct (+4 % sur HotpotQA)."},

{s:5,q:"Dans MemGPT, à quoi correspond la « RAM » de l'analogie avec un système d'exploitation ?",
 o:["La mémoire externe archivée","Le contexte principal du LLM","Les poids du modèle","Le KV-cache"],a:1,
 e:"RAM (rapide, limitée) = contexte principal ; disque (lent, immense) = mémoire externe/archive ; pagination = le LLM décide quoi charger/décharger."},

{s:5,q:"Dans MemGPT, qui décide de faire passer une information vers la mémoire archivée ?",
 o:["Un orchestrateur externe codé en dur","Le LLM lui-même, via des appels de fonction explicites","L'utilisateur, manuellement","Un second modèle de type reward model"],a:1,
 e:"Le modèle appelle archive_memory_search() ou core_memory_append() : la gestion de la mémoire devient une compétence apprise, pas un mécanisme purement externe."},

{s:5,q:"Dans Generative Agents (Park et al., 2023), quels critères déterminent la récupération d'un souvenir ?",
 o:["Longueur + fréquence + auteur","Récence + importance + pertinence","Coût + latence + précision","Format + justesse + cohérence de langue"],a:1,
 e:"Chaque agent dispose d'un memory stream horodaté en langage naturel. Périodiquement, il « réfléchit » (reflection) : il relit ses souvenirs récents et en tire des observations de plus haut niveau, stockées comme nouveaux souvenirs."},

{s:5,q:"Que montrent Du et al. (2023) avec le Multiagent Debate ?",
 o:["Qu'un seul grand modèle bat toujours plusieurs petits","Que faire critiquer mutuellement plusieurs instances sur plusieurs tours rend la réponse finale plus factuelle","Que le débat augmente le taux d'hallucination","Que le vote majoritaire simple est optimal"],a:1,
 e:"Plusieurs instances du même LLM répondent indépendamment, voient les réponses des autres et les critiquent : la réponse majoritaire après débat est plus factuelle qu'une réponse simple ou qu'un vote majoritaire sans débat."},

{s:5,q:"Quelle est la différence entre le scaling à l'entraînement et le scaling à l'inférence ?",
 o:["Aucun des deux ne change les poids","Le premier augmente taille/données une fois pour toutes ; le second dépense plus de calcul à chaque requête","Le second modifie les poids à chaque requête","Le premier concerne le tokenizer, le second l'attention"],a:1,
 e:"Inference-time compute (2024+) : laisser le modèle « réfléchir » plus longtemps sur ce problème précis, sans rendre le modèle meilleur sur les suivants."},

{s:5,q:"En quoi les « reasoning tokens » de o1 diffèrent-ils d'un simple Chain-of-Thought prompté ?",
 o:["Ils sont produits par un second modèle","Le modèle est entraîné par renforcement à produire et structurer ce raisonnement, au lieu qu'on le lui demande par prompt","Ils sont toujours montrés à l'utilisateur","Ils ne consomment aucun token supplémentaire"],a:1,
 e:"Le raisonnement interne est appris et optimisé. Il est d'ailleurs non montré à l'utilisateur par défaut, et coûte beaucoup plus de tokens, donc de latence et d'argent."},

{s:5,q:"Concernant o1, calcul à l'entraînement et calcul à l'inférence…",
 o:["sont deux noms pour le même levier","sont deux leviers indépendants : l'un change les poids une fois pour toutes, l'autre seulement la réponse à la requête courante","doivent toujours être augmentés dans les mêmes proportions","s'annulent mutuellement"],a:1,
 e:"Un modèle bien entraîné forcé de répondre immédiatement perd son potentiel ; à l'inverse, laisser réfléchir longtemps un modèle qui n'a jamais appris à structurer son raisonnement n'aide pas."},

{s:5,q:"Qu'est-ce qui rend DeepSeek-R1-Zero surprenant ?",
 o:["Il utilise 10× plus de données de SFT que ses concurrents","Un raisonnement complexe (auto-vérification, « aha moment ») émerge du seul signal RL, sans aucun SFT préalable","Il n'utilise aucun GPU","Il n'a pas été pré-entraîné"],a:1,
 e:"RL à grande échelle (GRPO) directement sur DeepSeek-V3-Base, en sautant le SFT. Aucun humain ne lui a montré comment raisonner étape par étape."},

{s:5,q:"Comment la récompense de DeepSeek-R1-Zero est-elle calculée ?",
 o:["Par un reward model entraîné sur des préférences humaines","Par des règles fixes : justesse (réponse maths exacte, tests unitaires passés) + format (balises <think>)","Par un vote de plusieurs LLMs juges","Par la perplexité du modèle sur la réponse"],a:1,
 e:"Différence essentielle avec le RLHF : pas de reward model appris. Une règle de vérification automatique ne peut pas être trompée comme un reward model (reward hacking) — mais elle ne fonctionne que sur des domaines vérifiables (maths, code)."},

{s:5,q:"Quels défauts DeepSeek-R1-Zero présente-t-il ?",
 o:["Il refuse de répondre aux questions de maths","Mélange de langues dans une même réponse et raisonnement parfois peu lisible","Il hallucine systématiquement ses sources","Il ne produit jamais de raisonnement long"],a:1,
 e:"Optimiser uniquement la justesse de la réponse finale ne garantit pas que le chemin pour y arriver soit compréhensible pour un humain."},

{s:5,q:"Quelle est la première étape ajoutée dans le pipeline complet de DeepSeek-R1 (par rapport à R1-Zero) ?",
 o:["Un RL final combinant justesse et préférences humaines","Un cold-start SFT sur un petit jeu de raisonnements longs, bien formatés et lisibles","La distillation vers des modèles plus petits","Un rejection sampling"],a:1,
 e:"Pipeline : 1) cold-start SFT — 2) RL raisonnement (GRPO + récompense de cohérence de langue) — 3) rejection sampling + SFT — 4) RL final avec préférences humaines."},

{s:5,q:"En quoi consiste la distillation de DeepSeek-R1 ?",
 o:["Réduire la précision numérique des poids de R1","R1 génère ~800k exemples de raisonnements longs, utilisés pour un SFT classique sur des modèles de base plus petits","Élaguer les couches inutiles du réseau","Fusionner plusieurs modèles en un seul"],a:1,
 e:"Les modèles élèves (Qwen2.5, LLaMA 3, de 1,5B à 70B) gardent leur architecture et leur pré-entraînement ; ils sont juste fine-tunés sur les traces de raisonnement, puis publiés en open-weight."},

{s:5,q:"Qu'élimine GRPO par rapport à PPO ?",
 o:["Le modèle de valeur (critic) séparé","La collecte de préférences humaines","L'étape de pré-entraînement","Le calcul du gradient"],a:0,
 e:"GRPO échantillonne un groupe de réponses pour un même prompt, calcule leurs récompenses, et utilise la moyenne du groupe comme référence : au-dessus = récompensé, en dessous = pénalisé. Pas de second réseau à maintenir."},

{s:5,q:"Que montrent Snell et al. (2024) sur le test-time compute ?",
 o:["Il faut toujours privilégier un modèle plus gros","À budget fixé, allouer plus de calcul à l'inférence peut battre l'entraînement d'un modèle plus gros, surtout quand vérifier est plus facile que générer","Le calcul à l'inférence est inutile au-delà de 10 échantillons","Le test-time compute remplace complètement le pré-entraînement"],a:1,
 e:"Nuance importante : sur des problèmes très difficiles, aucune quantité de calcul d'inférence ne compense un modèle de base trop faible."},

{s:5,q:"Quelle est la différence entre un Outcome Reward Model (ORM) et un Process Reward Model (PRM) ?",
 o:["L'ORM note chaque étape, le PRM la réponse finale","L'ORM note seulement la réponse finale, le PRM note chaque étape intermédiaire du raisonnement","L'ORM est appris, le PRM est basé sur des règles","Ils sont équivalents sur le benchmark MATH"],a:1,
 e:"Lightman et al. (2023), « Let's Verify Step by Step » : le PRM fait mieux sur MATH, car il détecte les erreurs de raisonnement même quand la réponse finale est juste par chance."},

{s:5,q:"Sur quelles données CLIP (Radford et al., 2021) est-il entraîné, et comment ?",
 o:["Sur ImageNet, par classification supervisée","Sur ~400 millions de paires (image, légende) du web, par apprentissage contrastif","Sur des vidéos annotées image par image","Sur des instructions visuelles générées par GPT-4"],a:1,
 e:"Rapprocher l'embedding d'une image de celui de sa légende, l'éloigner des légendes des autres images du batch. Résultat : un espace d'embeddings partagé texte/image permettant la classification zero-shot."},

{s:5,q:"Comment LLaVA fait-il « voir » une image au LLM ?",
 o:["L'image est décrite en texte par un modèle de captioning, puis le texte est envoyé au LLM","L'image est découpée en patchs, encodée par un Vision Transformer, puis projetée dans le même espace d'embeddings que les tokens de texte","Le LLM est ré-entraîné entièrement sur des pixels","L'image est convertie en base64 dans le prompt"],a:1,
 e:"Recette légère : encodeur visuel (CLIP) gelé + LLM (Vicuna) + une petite couche de projection entraînée sur des instructions visuelles générées par GPT-4. Le LLM applique ensuite la même attention aux tokens visuels qu'aux tokens de texte."},

{s:5,q:"Qu'est-ce qui distingue les modèles multimodaux natifs (GPT-4o, Claude 3+, Gemini) de LLaVA ?",
 o:["Ils n'utilisent pas d'attention","Ils sont entraînés conjointement sur texte et image entrelacés dès le pré-entraînement, au lieu de brancher un encodeur gelé après coup","Ils ne traitent que des images, pas du texte","Ils utilisent un tokenizer par caractère"],a:1,
 e:"Meilleure intégration entre modalités, et pour certains la capacité de générer des images ou de l'audio, pas seulement de les comprendre."},

{s:5,q:"Quel avantage a ReAct sur un simple prompt Chain-of-Thought pour répondre à « quelle est la météo actuelle ? »",
 o:["ReAct raisonne plus vite","ReAct peut agir (lancer une recherche) pour obtenir une information réelle et à jour, puis raisonner sur le résultat observé","ReAct a une fenêtre de contexte plus grande","ReAct n'a pas de date de coupure de connaissances"],a:1,
 e:"Un CoT ne raisonne qu'à partir de ce que le modèle sait déjà, figé à l'entraînement."}
];
