# 🌱 Détection des mauvaises herbes dans une culture de coton avec YOLOv8

> **Notebook pédagogique** consacré à la détection automatique des mauvaises herbes (`weed`) et des plants de coton (`cotton`) dans des images agricoles, à l'aide du modèle YOLOv8.

---

## 🎯 Contexte du projet

La présence de mauvaises herbes dans une parcelle de coton peut concurrencer les plants cultivés pour l'eau, la lumière et les éléments nutritifs. Leur repérage est donc important pour le suivi des cultures et la gestion des interventions agricoles.

L'observation manuelle de grandes surfaces peut être longue. Ce TP propose d'étudier une approche basée sur la **détection d'objets par Deep Learning**. À partir d'images annotées, YOLOv8 apprend à localiser les objets et à distinguer les mauvaises herbes des plants de coton.

Contrairement à une classification qui attribue une seule classe à une image, la détection fournit, pour chaque objet repéré, une **classe**, une **boîte englobante** (*bounding box*) et un **score de confiance**.

Les deux classes utilisées sont :
- 🌿 `weed` — mauvaise herbe ;
- 🌱 `cotton` — plant de coton.

---

## 🎓 Objectifs du TP

À l'issue de ce travail pratique, les étudiants seront capables de :

1. **Expliquer** la différence entre classification et détection d'objets.
2. **Comprendre** le principe général de YOLOv8 et du *transfer learning*.
3. **Explorer** un jeu de données annoté au format YOLO.
4. **Préparer** les données et les répartir en ensembles d'entraînement, de validation et de test.
5. **Configurer** le jeu de données à l'aide d'un fichier YAML.
6. **Entraîner** un modèle YOLOv8n pré-entraîné pendant 50 epochs.
7. **Interpréter** les courbes de loss et les métriques de détection.
8. **Analyser** une matrice de confusion et identifier les principales erreurs.
9. **Visualiser** les prédictions et les comparer aux annotations.
10. **Comparer** le nombre de mauvaises herbes annotées et prédites sur les images de test.

---

## 📋 Contenu du notebook

| Étape | Contenu | Concepts abordés |
|---|---|---|
| 1 | Installation des bibliothèques | Ultralytics, OpenCV, Matplotlib |
| 2 | Importation des outils | Python, PyTorch, gestion des fichiers |
| 3 | Accès au jeu de données | Google Drive, archive ZIP |
| 4 | Exploration des données | Images, annotations YOLO, classes |
| 5 | Préparation des données | Répartition train / validation / test |
| 6 | Configuration YAML | Chemins et noms des classes |
| 7 | Présentation de YOLOv8 | Détection d'objets, transfer learning |
| 8 | Entraînement | YOLOv8n, 50 epochs, fonction de perte |
| 9 | Courbes d'apprentissage | Loss et suivi de l'entraînement |
| 10 | Évaluation | Précision, rappel, mAP50, mAP50-95 |
| 11 | Matrice de confusion | Détections correctes et erreurs |
| 12 | Visualisation | Annotations et prédictions |
| 13 | Comptage des mauvaises herbes | Comptage annoté et prédit |
| Bilan | Discussion | Interprétation et pistes d'amélioration |

---

## 🔧 Prérequis

### Connaissances
- Notions de base en Python : variables, listes, boucles et fonctions.
- Notions générales de traitement d'images.
- Aucune expérience approfondie en Deep Learning n'est nécessaire.

### Environnement

Le notebook est conçu pour **[Google Colab](https://colab.research.google.com/)**. Il peut être exécuté sur CPU ou GPU. L'entraînement de 50 epochs peut toutefois être nettement plus lent sur CPU.

Pour utiliser exclusivement le CPU, la variable doit être définie ainsi :

```python
DEVICE = "cpu"
```

Pour utiliser un GPU dans Colab : **Exécution → Modifier le type d'exécution → GPU**.

### Bibliothèques principales
- `ultralytics` : entraînement et évaluation de YOLOv8 ;
- `torch` : calcul et exécution du modèle ;
- `opencv-python` : lecture et traitement des images ;
- `matplotlib` : visualisation ;
- `pandas` : présentation des métriques ;
- `PyYAML` : configuration YAML.

---

## 📦 Jeu de données

Le notebook attend une archive nommée `cotton_dataset.zip`, placée dans Google Drive à l'emplacement :

```text
MyDrive/weed_detection/cotton_dataset.zip
```

L'archive doit contenir un fichier `classes.txt`, les images et leurs fichiers d'annotations YOLO correspondants.

Exemple de structure attendue :

```text
cotton_dataset/
├── classes.txt
├── image_001.jpg
├── image_001.txt
├── image_002.jpg
├── image_002.txt
└── ...
```

Le fichier `classes.txt` contient les noms des classes dans le même ordre que les identifiants des annotations. Pour ce TP, les classes attendues sont `weed` et `cotton`.

Chaque fichier `.txt` contient une ligne par objet :

```text
classe x_centre y_centre largeur hauteur
```

Les coordonnées et dimensions sont normalisées entre 0 et 1 par rapport à l'image.

> **Important :** le notebook suppose que `classes.txt`, les images et les annotations se trouvent directement dans le même dossier extrait de l'archive. Vérifiez cette organisation avant l'exécution.

---

## 🚀 Instructions pour exécuter le notebook

### Google Colab (recommandé)

1. Ouvrez [Google Colab](https://colab.research.google.com/).
2. Importez le notebook `.ipynb` depuis GitHub ou votre ordinateur.
3. Dans Google Drive, créez le dossier `MyDrive/weed_detection/`.
4. Placez `cotton_dataset.zip` dans ce dossier.
5. Choisissez le type d'exécution souhaité : CPU ou GPU.
6. Exécutez les cellules dans l'ordre.
7. Autorisez l'accès à Google Drive lorsque Colab le demande.

Les résultats de l'entraînement sont enregistrés dans :

```text
MyDrive/weed_detection/runs/
```

### Depuis GitHub

1. Ouvrez le dépôt contenant le notebook.
2. Cliquez sur le fichier `.ipynb`.
3. Ouvrez-le dans Google Colab si l'intégration est disponible.
4. Suivez les étapes de préparation du jeu de données.

---

## ⚙️ Paramètres principaux

| Paramètre | Valeur |
|---|---|
| Modèle | YOLOv8n (`yolov8n.pt`) |
| Nombre d'epochs | **50** |
| Taille des images | 640 × 640 |
| Taille du batch | 16 |
| Seuil de confiance pour certaines analyses | 0,25 |
| Répartition | 70 % train, 15 % validation, 15 % test |
| Périphérique | CPU ou GPU selon la configuration |

La répartition est réalisée en regroupant les images qui partagent un même identifiant de photographie source lorsque celui-ci peut être détecté dans leur nom, afin de limiter la présence de découpes proches dans plusieurs ensembles.

> Sur CPU, l'entraînement peut être long. Une réduction de la taille du batch peut être nécessaire selon les ressources disponibles.

---

## 📊 Évaluation du modèle

Le modèle est évalué séparément sur les ensembles de validation et de test.

- **Précision** : proportion des détections produites qui sont correctes.
- **Rappel** : proportion des objets annotés qui ont été détectés.
- **mAP50** : précision moyenne avec un seuil IoU de 0,50.
- **mAP50-95** : précision moyenne calculée sur plusieurs seuils IoU, de 0,50 à 0,95.

Le notebook comprend également :
- les courbes d'apprentissage et de loss ;
- une matrice de confusion sur l'ensemble de test ;
- une comparaison visuelle des annotations et des prédictions ;
- un graphique comparant le nombre de mauvaises herbes annotées et prédites.

**Aucune valeur de performance n'est annoncée à l'avance.** Les résultats dépendent du jeu de données, de la qualité des annotations, du matériel et du déroulement réel de l'entraînement. Les valeurs doivent être relevées après l'exécution du notebook.

---

## 📁 Structure du dépôt

Exemple d'organisation du dépôt GitHub :

```text
detection-mauvaises-herbes-coton/
├── README.md
├── TP_Detection_Mauvaises_Herbes_Coton_YOLOv8.ipynb
└── requirements.txt
```

Le jeu de données n'est pas inclus dans le dépôt : il est chargé depuis Google Drive pendant l'exécution.

---

## 📄 requirements.txt

Pour une exécution locale, les dépendances principales peuvent être installées avec :

```bash
pip install -r requirements.txt
```

Contenu proposé :

```text
ultralytics
torch
torchvision
opencv-python
matplotlib
pandas
PyYAML
```

Dans Google Colab, les bibliothèques sont installées directement depuis la première cellule du notebook.

---

## 💡 Pistes d'amélioration

- Augmenter le nombre d'epochs et comparer les courbes d'apprentissage.
- Tester une autre taille de modèle YOLOv8 si les ressources le permettent.
- Enrichir le jeu de données avec des images prises dans différentes conditions de terrain et de lumière.
- Améliorer la diversité et la qualité des annotations.
- Étudier l'effet du seuil de confiance sur les faux positifs et les objets manqués.
- Comparer les résultats de détection et de comptage selon les classes.

---

## 📚 Ressources

- [Documentation officielle Ultralytics](https://docs.ultralytics.com/)
- [Documentation YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [Google Colab](https://colab.research.google.com/)
- [Documentation PyTorch](https://pytorch.org/docs/stable/index.html)

---

## 📝 Licence et utilisation

Ce notebook est conçu à des fins pédagogiques. Les droits, conditions d'utilisation et modalités de partage du jeu de données doivent être vérifiés auprès de sa source d'origine. Le dépôt du notebook ne signifie pas que le jeu de données est librement redistribuable.

---

*TP de Deep Learning appliqué à l'agriculture — Détection des mauvaises herbes dans une culture de coton avec YOLOv8.*
