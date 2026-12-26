"""Ctrl Alt Why : un mini LLM qui écrit de fausses fables de La Fontaine.

Un seul fichier, découpé en étapes qui suivent les épisodes de la série.
Lancer une étape :  python minillm.py 3
Lancer tout     :  python minillm.py all
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1668)  # l'année du premier recueil des Fables

# ---------------------------------------------------------------------------
# Épisode 2 : le texte devient des nombres
# ---------------------------------------------------------------------------
texte = open("data/fables.txt", encoding="utf-8").read()
lettres = sorted(set(texte))          # tous les caractères différents
V = len(lettres)                      # taille du vocabulaire
vers_nombre = {c: i for i, c in enumerate(lettres)}
vers_lettre = {i: c for i, c in enumerate(lettres)}

def encoder(s):
    return [vers_nombre[c] for c in s]

def decoder(nombres):
    return "".join(vers_lettre[i] for i in nombres)

donnees = torch.tensor(encoder(texte))
n = int(0.9 * len(donnees))
train, test = donnees[:n], donnees[n:]   # 10 % gardés pour vérifier


def lot(source, taille_contexte, taille_lot=32):
    """Tire au hasard des morceaux de texte : x = le début, y = la lettre suivante."""
    debuts = torch.randint(len(source) - taille_contexte - 1, (taille_lot,))
    x = torch.stack([source[d:d + taille_contexte] for d in debuts])
    y = torch.stack([source[d + 1:d + taille_contexte + 1] for d in debuts])
    return x, y


# ---------------------------------------------------------------------------
# Épisode 3 : le modèle le plus bête du monde (on compte)
# ---------------------------------------------------------------------------
def etape3():
    comptes = torch.zeros(V, V)
    for a, b in zip(train[:-1], train[1:]):
        comptes[a, b] += 1
    probas = comptes / comptes.sum(1, keepdim=True)
    lettre, sortie = vers_nombre["\n"], []
    for _ in range(300):
        lettre = torch.multinomial(probas[lettre], 1).item()
        sortie.append(lettre)
    return decoder(sortie)


# ---------------------------------------------------------------------------
# Épisodes 4 à 8 : des modèles qui apprennent
# ---------------------------------------------------------------------------
class Bigramme(nn.Module):
    """Épisode 4 : le même tableau, mais appris au lieu d'être compté."""
    contexte = 1

    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(V, V)

    def forward(self, x):
        return self.table(x)


class AvecEmbeddings(nn.Module):
    """Épisode 5 : chaque lettre devient une liste de 16 nombres."""
    contexte = 1

    def __init__(self, d=16):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.sortie = nn.Linear(d, V)

    def forward(self, x):
        return self.sortie(self.emb(x))


class AvecMemoire(nn.Module):
    """Épisode 6 : on regarde les 8 lettres précédentes, collées bout à bout."""
    contexte = 8

    def __init__(self, d=16, cache=256):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.reseau = nn.Sequential(
            nn.Linear(self.contexte * d, cache), nn.Tanh(), nn.Linear(cache, V))

    def forward(self, x):
        # pour chaque position, on prend les 8 lettres qui la précèdent
        x = F.pad(x, (self.contexte - 1, 0), value=vers_nombre["\n"])
        fenetres = x.unfold(1, self.contexte, 1)           # (lot, T, 8)
        e = self.emb(fenetres).flatten(2)                   # (lot, T, 8*d)
        return self.reseau(e)


class TeteAttention(nn.Module):
    """Épisode 7 : chaque lettre choisit quelles lettres passées regarder."""

    def __init__(self, d, taille_tete):
        super().__init__()
        self.question = nn.Linear(d, taille_tete, bias=False)  # ce que je cherche
        self.cle = nn.Linear(d, taille_tete, bias=False)       # ce que je contiens
        self.valeur = nn.Linear(d, taille_tete, bias=False)    # ce que je transmets

    def forward(self, x):
        T = x.shape[1]
        q, k, v = self.question(x), self.cle(x), self.valeur(x)
        scores = q @ k.transpose(1, 2) / k.shape[-1] ** 0.5
        passe = torch.tril(torch.ones(T, T, dtype=torch.bool))
        scores = scores.masked_fill(~passe, float("-inf"))     # pas de triche : on ne voit pas le futur
        return F.softmax(scores, dim=-1) @ v


class Bloc(nn.Module):
    """Épisode 8 : plusieurs têtes d'attention, puis un petit réseau."""

    def __init__(self, d, n_tetes):
        super().__init__()
        self.tetes = nn.ModuleList(TeteAttention(d, d // n_tetes) for _ in range(n_tetes))
        self.fusion = nn.Linear(d, d)
        self.reseau = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norme1, self.norme2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        h = self.norme1(x)
        x = x + self.fusion(torch.cat([t(h) for t in self.tetes], dim=-1))
        return x + self.reseau(self.norme2(x))


class MiniGPT(nn.Module):
    """Épisode 7 avec 1 bloc et 1 tête, épisode 8 avec 4 blocs et 4 têtes."""

    def __init__(self, contexte=64, d=64, n_blocs=1, n_tetes=1):
        super().__init__()
        self.contexte = contexte
        self.emb = nn.Embedding(V, d)
        self.position = nn.Embedding(contexte, d)   # où est la lettre dans la phrase
        self.blocs = nn.Sequential(*[Bloc(d, n_tetes) for _ in range(n_blocs)])
        self.norme = nn.LayerNorm(d)
        self.sortie = nn.Linear(d, V)

    def forward(self, x):
        T = x.shape[1]
        h = self.emb(x) + self.position(torch.arange(T))
        return self.sortie(self.norme(self.blocs(h)))


def erreur(modele, source, taille_contexte, n_lots=20):
    with torch.no_grad():
        total = 0.0
        for _ in range(n_lots):
            x, y = lot(source, taille_contexte)
            total += F.cross_entropy(modele(x).flatten(0, 1), y.flatten()).item()
    return total / n_lots


def entrainer(modele, etapes, taille_contexte, vitesse=3e-3, journal=None):
    """Le cœur de l'apprentissage : deviner, mesurer l'erreur, corriger un peu."""
    optim = torch.optim.AdamW(modele.parameters(), lr=vitesse)
    for i in range(etapes + 1):
        if i % (etapes // 10) == 0:
            modele.eval()
            msg = f"étape {i:5d}  erreur entraînement {erreur(modele, train, taille_contexte):.3f}  erreur test {erreur(modele, test, taille_contexte):.3f}"
            print(msg)
            if journal is not None:
                journal.append(msg)
            modele.train()
        x, y = lot(train, taille_contexte)
        logits = modele(x)                                        # 1. deviner
        perte = F.cross_entropy(logits.flatten(0, 1), y.flatten())  # 2. mesurer l'erreur
        optim.zero_grad()
        perte.backward()                                          # 3. qui est responsable ?
        optim.step()                                              # 4. corriger un peu
    modele.eval()


@torch.no_grad()
def ecrire(modele, n=400, debut="\n", temperature=0.8):
    x = torch.tensor([encoder(debut)])
    for _ in range(n):
        logits = modele(x[:, -modele.contexte:])[:, -1] / temperature
        suivante = torch.multinomial(F.softmax(logits, dim=-1), 1)
        x = torch.cat([x, suivante], dim=1)
    return decoder(x[0].tolist())


def nb_parametres(modele):
    return sum(p.numel() for p in modele.parameters())


ETAPES = {
    4: lambda: (Bigramme(), 3000, 1e-1),
    5: lambda: (AvecEmbeddings(), 3000, 1e-2),
    6: lambda: (AvecMemoire(), 5000, 3e-3),
    7: lambda: (MiniGPT(contexte=64, d=64, n_blocs=1, n_tetes=1), 3000, 3e-3),
    8: lambda: (MiniGPT(contexte=128, d=128, n_blocs=4, n_tetes=4), 5000, 1e-3),
}


def lancer(etape):
    lignes = [f"=== Étape {etape} ==="]
    if etape == 2:
        lignes += [f"{len(texte)} caractères, {V} différents",
                   f"« LE CORBEAU » -> {encoder('LE CORBEAU')}"]
    elif etape == 3:
        lignes += ["Texte écrit :", etape3()]
    else:
        modele, n_etapes, vitesse = ETAPES[etape]()
        lignes.append(f"{nb_parametres(modele)} paramètres")
        entrainer(modele, n_etapes, getattr(modele, "contexte", 1), vitesse, lignes)
        lignes += ["Texte écrit :", ecrire(modele)]
        if etape == 5:
            lignes.append("Coordonnées 2D des lettres (ACP de l'embedding) :")
            e = modele.emb.weight.detach()
            e = e - e.mean(0)
            _, _, axes = torch.pca_lowrank(e, q=2)
            xy = e @ axes
            for c in "aeiouybcdfgmnprst":
                i = vers_nombre[c]
                lignes.append(f"  {c}  {xy[i, 0]:+.2f} {xy[i, 1]:+.2f}")
        if etape == 8:
            torch.save(modele.state_dict(), "outputs/minigpt.pt")
    sortie = "\n".join(lignes)
    print(sortie)
    open(f"outputs/etape{etape}.txt", "w", encoding="utf-8").write(sortie + "\n")


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    choix = sys.argv[1] if len(sys.argv) > 1 else "all"
    for e in ([2, 3, 4, 5, 6, 7, 8] if choix == "all" else [int(choix)]):
        lancer(e)
