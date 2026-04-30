## Calcul du score SIFID sur un ensemble d’images

Pour mesurer le score **SIFID** sur un ensemble d’images, suivez les étapes ci-dessous :

### 1. Création des dossiers

Créez les répertoires suivants au même niveau que le script `sifid_score.py` :

- `sifid`
- `assign`
- `closest`
- `no-reconstruction`
- `default`

Placez dans chacun de ces dossiers les images générées, triées par catégorie.  
Par exemple, les images obtenues avec l’architecture par défaut doivent être placées dans le dossier `default`.

> Si vous souhaitez ajouter d’autres techniques que celles listées ci-dessus, vous devrez modifier les dictionnaires correspondants dans le script Python.

### 2. Ajout de l’image de référence

Ajoutez l’image de référence (par défaut `balloons.png`) au même niveau que `sifid_score.py`.  
C’est cette image qui sera utilisée pour comparer les images générées.

### 3. Lancement du script

Une fois les images générées correctement placées et l’image réelle présente, vous pouvez exécuter le script `sifid_score.py` depuis le répertoire contenant `balloons.png` et les dossiers mentionnés.

