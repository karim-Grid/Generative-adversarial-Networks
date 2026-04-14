# Lancer l’application sur Windows

## 1. Installer Python (obligatoire si `python` est « introuvable »)

1. Télécharge l’installateur : [https://www.python.org/downloads/windows/](https://www.python.org/downloads/windows/)
2. Lance l’installateur, coche **« Add python.exe to PATH »** puis **Install Now**.
3. Ferme et rouvre PowerShell (ou Cursor).

### Si `python` ouvre encore le Microsoft Store (souvent après `winget install Python`)

Le vrai Python est installé, mais Windows envoie encore `python` vers un **stub** du Store.

1. **Paramètres Windows** → **Applications** → **Paramètres avancés des applications** → **Alias d’exécution des applications**
2. Mets sur **Désactivé** les lignes **`python.exe`** et **`python3.exe`** (souvent « App Installer »).
3. **Ferme complètement** Cursor / PowerShell et rouvre un **nouveau** terminal, puis teste `python --version`.

Si ça ne suffit pas, rafraîchis le PATH dans la session actuelle :

```powershell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
python --version
```

En dernier recours, appelle Python avec le **chemin complet** (adapte si ton dossier est `Python311`, etc.) :

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" --version
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m pip install -r requirements.txt
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m streamlit run app.py
```

## 2. Vérifier que Python répond

Dans PowerShell, à la racine du projet :

```powershell
py --version
```

ou

```powershell
python --version
```

L’une des deux doit afficher `Python 3.x`. Si **les deux** échouent, reviens à l’étape 1.

## 3. Créer un environnement virtuel (recommandé)

```powershell
cd C:\Users\Asus\Desktop\GitHub\Generative-adversarial-Networks
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si l’activation est refusée :

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Puis réessaie `.\.venv\Scripts\Activate.ps1`.

## 4. Installer les dépendances

Avec le venv **activé** (tu vois `(.venv)` au début de la ligne) :

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sans venv (Python global) :

```powershell
py -3 -m pip install --upgrade pip
py -3 -m pip install -r requirements.txt
```

## 5. Lancer l’application web (Streamlit)

```powershell
python -m streamlit run app.py
```

ou, si tu n’utilises pas le venv :

```powershell
py -3 -m streamlit run app.py
```

Le navigateur s’ouvre en général sur `http://localhost:8501`.

## 6. Alternative sans interface : entraînement en ligne de commande

```powershell
python -m pip install -r requirements.txt
python main.py --architecture dcgan --n_epochs 5
python generate.py --architecture dcgan
```

---

**Résumé des commandes utiles**

| Action              | Commande |
|---------------------|----------|
| Installer les paquets | `py -3 -m pip install -r requirements.txt` |
| Lancer l’app        | `py -3 -m streamlit run app.py` |
