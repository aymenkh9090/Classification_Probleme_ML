🌸 Classification des Fleurs Iris – Régression Logistique (Machine Learning)

Ce projet applique un modèle de Machine Learning supervisé pour classer les fleurs du dataset Iris en utilisant la régression logistique.
Il inclut : préparation des données, visualisation, division du dataset, entraînement du modèle, prédiction et évaluation.

📌 Objectifs du projet

Charger et explorer le dataset Iris

Préparer les données (Nettoyage, Sélection des features, Standardisation)

Diviser les données en train et test

Entraîner un modèle Logistic Regression

Visualiser les données avec Seaborn

Évaluer le modèle avec les métriques :

Accuracy

Precision, Recall, F1-score

Matrice de confusion

📊 Dataset – Iris

Le dataset Iris contient 150 échantillons de fleurs répartis en 3 espèces :

Iris-setosa

Iris-versicolor

Iris-virginica

Chaque fleur est décrite par 4 variables :

Feature	Description
Sepal Length (cm)	Longueur du sépale
Sepal Width (cm)	Largeur du sépale
Petal Length (cm)	Longueur du pétale
Petal Width (cm)	Largeur du pétale

Dataset fourni par sklearn.datasets.load_iris().

🛠️ Technologies utilisées

Python 3.x

Scikit-Learn

NumPy

Pandas

Matplotlib

Seaborn

📂 Structure du projet
📁 iris-logistic-regression
│
├── 📄 README.md
├── 📄 iris_classification.ipynb   # Notebook principal
└── 📄 requirements.txt            # Librairies du projet

🔧 Étapes du Machine Learning
1️⃣ Chargement du dataset
from sklearn.datasets import load_iris
iris = load_iris()

2️⃣ Transformation en DataFrame
import pandas as pd
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

3️⃣ Visualisation (Seaborn)

Exemple :

import seaborn as sns
sns.pairplot(df, hue='target')

4️⃣ Préparation & Division des données
from sklearn.model_selection import train_test_split

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

5️⃣ Entraînement – Régression Logistique
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

6️⃣ Prédiction
y_pred = model.predict(X_test)

7️⃣ Évaluation du modèle
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Accuracy :", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

Matrice de confusion
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Prédictions")
plt.ylabel("Réel")
plt.show()

📈 Résultats

Le modèle atteint généralement entre 95% et 100% de précision, grâce à la forte séparabilité des classes Iris.

La matrice de confusion montre que les classes sont bien distinguées.