# mini-llm-fables

Un mini modèle de langage, codé en PyTorch, qui apprend à écrire de fausses fables de La Fontaine.
C'est le code de la série « Coder un mini LLM » de Ctrl Alt Why.

Le modèle travaille lettre par lettre. Le modèle final compte 832 864 paramètres et s'entraîne en environ 15 minutes sur un processeur à 4 cœurs, sans carte graphique.

## Lancer le code

```bash
pip install torch
python minillm.py 8      # entraîne le modèle final et lui fait écrire une fable
python minillm.py all    # lance toutes les étapes, de l'épisode 2 à l'épisode 8
```

Les sorties de chaque étape sont enregistrées dans `outputs/`.

## Les étapes

| Étape | Épisode | Ce que fait le code |
| --- | --- | --- |
| 2 | Le texte devient des nombres | Chaque caractère reçoit un numéro |
| 3 | Le modèle le plus bête du monde | On compte quelle lettre suit quelle lettre |
| 4 | Apprendre au lieu de compter | Le même tableau, appris avec PyTorch |
| 5 | Chaque lettre sur une carte | Les embeddings |
| 6 | Le problème de la mémoire | Le modèle regarde les 8 lettres précédentes |
| 7 | L'attention | Une tête d'attention, 64 lettres de contexte |
| 8 | On empile et on entraîne | 4 blocs, 4 têtes, 128 lettres de contexte |

## Le texte

`data/fables.txt` contient les Fables de La Fontaine (domaine public), tirées de l'édition du Projet Gutenberg (eBook #56327). Elles ont été nettoyées avec `prepare.py`, qui retire la préface, les illustrations et la table.
