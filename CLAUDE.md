# detection_de_fraude

## Rôle
Détection de fraude électrique (données STEG) par apprentissage automatique, avec interface web.

## Stack
Python, pandas, scikit-learn, CatBoost, Streamlit.

## Lancer
```bash
pip install -r requirements.txt
python main.py            # pipeline d'entraînement
streamlit run app.py
```

## Tester
Pas de tests : `python evaluation.py` affiche les métriques.
