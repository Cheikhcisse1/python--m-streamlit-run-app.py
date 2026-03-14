# 🌐 Network Monitor ML

Système de surveillance réseau basé sur le Machine Learning.
Détecte les anomalies, prédit la latence et recommande des solutions.

## 📁 Structure du projet

```
network_ml/
├── collector/
│   └── network_collector.py    # Collecte des métriques en temps réel
├── models/
│   ├── anomaly_detector.py     # Isolation Forest + seuils adaptatifs
│   └── latency_predictor.py    # Prédiction séries temporelles
├── dashboard/
│   └── app.py                  # Dashboard Streamlit interactif
├── data/                       # Données collectées (auto-créé)
├── demo.py                     # Démonstration complète
└── README.md
```

## 🚀 Démarrage rapide

### 1. Installer les dépendances
```bash
pip install scikit-learn pandas numpy streamlit plotly psutil joblib
```

### 2. Tester avec des données simulées
```bash
python demo.py
```

### 3. Lancer la collecte réseau réelle
```bash
python collector/network_collector.py
```

### 4. Lancer le dashboard
```bash
streamlit run dashboard/app.py
```

## 🤖 Modèles ML utilisés

| Modèle | Algorithme | Objectif |
|--------|-----------|----------|
| Détection anomalies | Isolation Forest + Z-score | Identifier comportements anormaux |
| Prédiction latence | Régression Ridge + features temporelles | Anticiper dégradations |
| Classification pannes | Règles expertes + statistiques | Identifier la cause |

## 📊 Métriques collectées

- Latence (min/avg/max) via ping ICMP
- Perte de paquets (%)
- Résolution DNS (temps + échecs)
- Bande passante (bytes envoyés/reçus)
- Métriques système (CPU, RAM, connexions actives)

## 🔮 Évolutions possibles

- **LSTM / GRU** : meilleure prédiction long terme (TensorFlow/Keras)
- **Prophet** : détection saisonnalité automatique (Facebook Prophet)
- **Prometheus + Grafana** : stack production complète
- **Alertes Slack/Email** : via smtplib ou webhooks
- **API REST** : exposer les prédictions via FastAPI
