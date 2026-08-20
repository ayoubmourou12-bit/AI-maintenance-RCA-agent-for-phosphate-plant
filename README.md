# Maintenance AI — Système d'Aide à la Décision pour la Maintenance Industrielle

**Projet de Fin d'Année (PFA) — 2IA, ENSIAS, Université Mohammed V, Rabat**
Encadrant : Pr. Mohamed Lazaar — Semestre 4, MLOps

---

## Aperçu

Ce projet est une plateforme d'aide à la décision destinée aux ingénieurs de maintenance d'une usine de traitement de phosphate. À partir d'une simple description texte d'un incident, écrite librement par un technicien, le système :

- prédit la cause probable de la panne selon une classification à **3 niveaux de granularité** (famille → mécanisme → cause spécifique)
- estime la **durée de réparation** et la **sévérité**
- retrouve les **incidents historiques similaires** par recherche sémantique
- calcule les **indicateurs de fiabilité** de l'équipement concerné (MTTR, MTBF, disponibilité)
- génère une **recommandation de maintenance structurée**, accessible directement depuis **WhatsApp**

Le système combine NLP, Machine Learning classique, recherche vectorielle (RAG), explicabilité (SHAP), une API REST, un dashboard web, et un agent IA conversationnel.

---

## Table des matières

1. [Architecture générale](#architecture-générale)
2. [Dataset](#dataset)
3. [Structure du projet](#structure-du-projet)
4. [Pipeline Machine Learning](#pipeline-machine-learning)
5. [API — FastAPI](#api--fastapi)
6. [Dashboard — Streamlit](#dashboard--streamlit)
7. [Agent WhatsApp — OpenClaw](#agent-whatsapp--openclaw)
8. [Feedback Loop](#feedback-loop--amélioration-continue)
9. [Installation](#installation)
10. [Lancement](#lancement)
11. [Résultats](#résultats)
12. [Défis techniques résolus](#défis-techniques-résolus)
13. [Limitations connues](#limitations-connues)
14. [Stack technique](#stack-technique)
15. [Pistes explorées / Roadmap](#pistes-explorées--roadmap)

---

## Architecture générale

```
                        Notebook (Google Colab)
        Data Engineering → EDA → NLP → ML → RAG → Taxonomie
                              │
                              ▼
            Artefacts (models/*.pkl, *.index, *.parquet, *.json)
                              │
                              ▼
                      FastAPI (api/)  ← http://localhost:8000
              ┌───────────────┼────────────────┐
              ▼                                ▼
     Streamlit Dashboard              OpenClaw Agent
        (app/, port 8501)          (Gemini 3.1 Flash Lite)
                                             │
                                             ▼
                                        WhatsApp
```

Le backend FastAPI est le point central : il expose tous les modèles et la logique métier via une API REST. Le dashboard Streamlit et l'agent OpenClaw consomment tous deux cette même API — aucune duplication de logique entre les deux canaux.

---

## Dataset

**Source :** `arret2.xlsx` — données réelles de maintenance d'une usine de traitement de phosphate.

**Volume :** 2 478 incidents de maintenance collectés sur plus d'un an.

| Colonne | Description |
|---|---|
| `Down time start` / `Down time end` | Début / fin de la panne |
| `Equipement Name` | Nom exact de l'équipement |
| `Equipment Type` | Catégorie (Mécanique, Électrique…) |
| `AREA` | Zone de l'usine (Crushing, Flotation…) |
| `Departement` | Département responsable |
| `Description` | Rapport texte libre du technicien |
| `Action` | Action corrective réalisée (souvent absente) |
| `Cause` | Cause officielle classifiée (~50 classes) |

**Particularités identifiées :**
- Les descriptions mélangent anglais industriel et français
- La colonne `Action` est vide dans une majorité des enregistrements
- Le nom exact de l'équipement (`Equipement Name`) est rarement mentionné dans la description libre
- Fort déséquilibre entre classes de cause (de 1 à 91 exemples selon la classe)

---

## Structure du projet

```
maintenance-ai/
├── .venv/
├── notebooks/
│   ├── stage.ipynb                    ← Phases 1-5 : Data Eng, EDA, NLP, ML, RAG
│   ├── phase6_llm_classifier.ipynb    ← exploratoire (DistilBERT multilingue)
│   ├── phase7_multitask.ipynb         ← exploratoire (Multi-Task NN)
│   ├── taxonomy_hierarchical.ipynb    ← classification hiérarchique
│   └── models/
│       ├── clf_cause_v2.pkl
│       ├── clf_severity_v2.pkl
│       ├── reg_duration_v2.pkl
│       ├── clf_family.pkl             ← Niveau 1 (famille de cause)
│       ├── clf_mechanism.pkl          ← Niveau 2 (mécanisme de défaillance)
│       ├── le_family.pkl / le_mechanism.pkl
│       ├── taxonomy.json              ← mapping 88 causes → famille/mécanisme
│       ├── label_encoders.pkl
│       ├── maintenance_faiss_v2.index
│       ├── embeddings.npy
│       ├── df_ml.parquet
│       └── feedback_log.jsonl         ← confirmations terrain (feedback loop)
├── api/
│   ├── __init__.py
│   ├── main.py                        ← endpoints FastAPI
│   └── services.py                    ← logique ML + FAISS + résolution équipement
├── app/
│   └── streamlit_app.py               ← dashboard
├── .openclaw/workspace/
│   └── skills/maintenance/
│       └── SKILL.md                   ← instructions agent WhatsApp
├── requirements.txt
└── README.md
```

---

## Pipeline Machine Learning

### Phase 1 — Feature Engineering

```python
# Durée de réparation
df["Repair_Time_hr"] = (
    df["Down time end"] - df["Down time start"]
).dt.total_seconds() / 3600

# MTBF par équipement
df["MTBF_hr"] = (
    df.groupby("Equipement Name")["Down time start"]
      .diff().dt.total_seconds() / 3600
)

# MTTR, Availability par équipement
reliability["Availability"] = (
    reliability["MTBF"] / (reliability["MTBF"] + reliability["MTTR"])
) * 100

# Features temporelles
df["Month"], df["Weekday"], df["Hour"] = (
    df["Down time start"].dt.month_name(),
    df["Down time start"].dt.day_name(),
    df["Down time start"].dt.hour
)
```

### Phase 2 — Exploratory Data Analysis

Distribution des durées de réparation, top équipements par nombre de pannes, répartition par zone/département, MTTR/MTBF/disponibilité par équipement, évolution mensuelle des pannes, carte de chaleur Weekday × Hour, diagramme de Pareto, matrice de corrélation.

### Phase 3 — NLP : Sentence Embeddings

```python
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
embeddings  = embed_model.encode(
    df["Description"].tolist(), normalize_embeddings=True
)
# Shape : (2478, 384)
```

Modèle multilingue retenu après constat que le modèle anglais initial (`all-MiniLM-L6-v2`) produisait des similarités dégradées sur les descriptions en français (0.42 contre 0.80+ observé sur l'anglais).

### Phase 4 — Modèles de prédiction (niveau plat)

| Modèle | Tâche | Algorithme | Input | Output |
|---|---|---|---|---|
| Cause | Classification (~50 classes) | RandomForest + SMOTE + class_weight balanced | 393 features | Cause + probabilités |
| Durée | Régression | GradientBoostingRegressor | 392 features | Heures (float) |
| Sévérité | Classification (3 classes) | RandomForest | 393 features | Low / Medium / High |

**Résultats obtenus :**

| Modèle | Métrique | Valeur |
|---|---|---|
| Cause | Weighted F1 | 0.753 |
| Cause | Macro F1 | 0.518 |
| Durée | MAE | 0.05 hr *(fuite de données suspectée via MTTR — à traiter avec prudence)* |
| Durée | R² | 0.965 *(idem)* |
| Sévérité | Weighted F1 | 0.975 |
| Sévérité | Recall classe High | 0.19 *(déséquilibre 440 Low / 40 Medium / 16 High)* |

### Phase 4bis — Classification hiérarchique à 3 niveaux

Face à la faiblesse du modèle plat sur les classes rares (certaines causes n'ont que 1 à 5 exemples), une taxonomie métier a été construite pour regrouper les ~50 causes en familles et mécanismes plus robustes à apprendre.

```
Niveau 1 — Cause Family        (ML — RandomForest)
   Mechanical, Electrical, Instrumentation & Control,
   Process / Material, Hydraulic / Pneumatic,
   Operational, External / Environmental, Unknown
        │
        ▼
Niveau 2 — Failure Mechanism   (ML — RandomForest)
   ex: "Chute / Flow blockage", "Motor / Drive failure"...
        │
        ▼
Niveau 3 — Specific Root Cause (RAG — pas de ML)
   Extrait par vote de consensus sur les cas similaires FAISS
```

```python
def _infer_specific_cause_from_rag(similar_cases, min_similarity=0.50, min_agreement=2):
    candidates = [c["Cause"] for c in similar_cases
                  if c.get("similarity", 0) >= min_similarity
                  and c.get("Cause") not in (None, "other", "nan")]
    counts = Counter(candidates)
    top_cause, top_count = counts.most_common(1)[0]
    if top_count >= min_agreement:
        return {"specific_cause": top_cause,
                "evidence": f"{top_count}/{len(candidates)} similar cases agree"}
    return {"specific_cause": None, "evidence": "no_consensus"}
```

Le ML n'a plus la charge d'apprendre 88 classes rares — il se concentre sur ~8 familles bien peuplées. Le RAG assume la responsabilité de la précision fine, en s'appuyant sur la similarité sémantique plutôt que sur un classifieur entraîné sur trop peu d'exemples.

### Phase 5 — RAG : recherche vectorielle (FAISS)

```python
index = faiss.IndexFlatIP(384)          # Inner Product = cosinus (vecteurs normalisés)
index.add(embeddings.astype(np.float32))

def retrieve_similar(description, top_k=5):
    q_vec = embed_model.encode([description], normalize_embeddings=True)
    scores, indices = index.search(q_vec.astype(np.float32), top_k)
    results = df_ml.iloc[indices[0]].copy()
    results["similarity"] = scores[0]
    return results.to_dict(orient="records")
```

**Résolution automatique du nom d'équipement.** Les techniciens mentionnent rarement le nom exact de l'équipement dans leur description ("machine S" au lieu de "CONVOYEUR DE REJET 160G-CV-03S T1'"). Le nom réel est extrait par vote pondéré depuis les cas similaires retournés par FAISS :

```python
def extract_equipment_from_similar(similar_cases, equipment_hint=""):
    scores = defaultdict(float)
    for case in similar_cases:
        eq, sim = case.get("Equipement Name", ""), case.get("similarity", 0)
        if eq.lower() not in GENERIC_NAMES:
            scores[eq] += sim
    return max(scores, key=scores.get) if scores else equipment_hint
```

---

## API — FastAPI

**Lancement :** `uvicorn api.main:app --reload --port 8000`

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/health` | GET | Statut + taille de l'index FAISS |
| `/predict` | POST | Prédiction plate : cause + durée + sévérité |
| `/retrieve` | POST | Top-K cas historiques similaires (FAISS) |
| `/kpis` | POST | MTTR, MTBF, disponibilité (recherche floue sur le nom) |
| `/shap` | POST | Importance des features structurées (SHAP) |
| `/equipment/search` | GET | Autocomplete sur les noms d'équipements |
| `/feedback` | POST | Enregistrement des confirmations technicien |
| `/full-report` | POST | **Endpoint principal** — agrège tout ce qui précède + résolution équipement + classification hiérarchique |

**Chargement unique au démarrage** — tous les artefacts lourds (modèles sklearn, index FAISS, SentenceTransformer, DataFrame) sont chargés une seule fois dans `services.py` ; chaque requête réutilise les objets déjà en mémoire.

**Gestion du feature mismatch entre modèles.** Les modèles cause/durée/sévérité/famille/mécanisme ont été entraînés avec des nombres de features structurées différents. La solution lit dynamiquement `n_features_in_` sur chaque modèle plutôt que de supposer un nombre fixe :

```python
N_STRUCT_CLF    = clf_cause.n_features_in_    - N_EMBED
N_STRUCT_REG    = reg_duration.n_features_in_ - N_EMBED
N_STRUCT_FAMILY = clf_family.n_features_in_   - N_EMBED
```

**Recherche floue sur le nom d'équipement (`/kpis`)** — 5 niveaux de fallback : correspondance exacte, insensible à la casse, `contains` partiel, recherche inversée, puis `difflib.get_close_matches`.

---

## Dashboard — Streamlit

**Lancement :** `streamlit run app/streamlit_app.py`

Design professionnel — typographie IBM Plex Sans/Mono, palette sombre (`#1A1A2E`) avec accent bleu (`#3B5BDB`), sans emoji.

**Sections :**
- Formulaire de saisie avec autocomplete équipement (`/equipment/search`)
- Cartes de prédiction (cause, durée, sévérité avec badge coloré)
- Graphique de distribution des probabilités par cause (Plotly)
- Graphique SHAP — impact de chaque feature sur la prédiction
- Indicateurs de fiabilité équipement (MTTR / MTBF / disponibilité)
- Cas historiques similaires avec description, cause, action, similarité
- Bloc de recommandation synthétique

---

## Agent WhatsApp — OpenClaw

**Configuration :**
- OpenClaw version `2026.6.11`
- Modèle : `google/gemini-3.1-flash-lite`
- Workspace : `.openclaw/workspace/`
- Canal : WhatsApp personnel

**Fonctionnement.** OpenClaw reçoit les messages WhatsApp, les transmet à Gemini qui lit `skills/maintenance/SKILL.md` et orchestre lui-même l'appel aux outils (via `curl`/`Invoke-RestMethod` vers l'API FastAPI), avant de générer un rapport RCA structuré renvoyé sur WhatsApp. L'orchestration se fait en un seul prompt structuré par phases (diagnostic → mémoire → plan) plutôt que via des endpoints d'agents séparés.

**SKILL.md définit :**
- une règle de traduction (les outils ML fonctionnent en anglais)
- un workflow obligatoire : `predict_failure` → `retrieve_similar` → `equipment_kpis` → `full_report`
- le format du rapport RCA : diagnostic ML hiérarchique, analyse des causes racines, cas similaires, séquence d'intervention, KPIs, recommandations préventives
- la gestion de la **mémoire équipement** : lecture/écriture de `memory/equipment/<slug>.md` pour détecter les récurrences entre sessions

**Mémoire persistante.** Chaque équipement a son propre fichier Markdown dans le workspace OpenClaw, mis à jour après chaque intervention :

```
memory/equipment/
    ├── conveyor-a3.md
    ├── dewatering-cyclone-flotation.md
    └── ...
```

Au 3ème signalement du même problème sur le même équipement, l'agent détecte automatiquement le pattern et l'ajoute au rapport comme alerte de récurrence.

---

## Feedback Loop — amélioration continue

Le dataset historique est limité et contient du bruit (la même description peut avoir des causes différentes selon le technicien). Le feedback loop permet d'accumuler des exemples vérifiés sur le terrain :

```
Technicien confirme la cause réelle via WhatsApp
              ↓
POST /feedback  →  feedback_log.jsonl
              ↓
Script retrain_from_feedback.py (déclenché manuellement)
              ↓
Nouveaux exemples pondérés 3× dans le réentraînement
              ↓
Modèle mis à jour (clf_cause_v3.pkl)
```

Chaque confirmation terrain a plus de valeur qu'un exemple historique potentiellement bruité — d'où la pondération renforcée lors du réentraînement.

---

## Installation

```powershell
# Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate

# Installer les dépendances (versions figées après résolution de conflits)
pip install -r requirements.txt
```

**`requirements.txt` (versions validées) :**

```txt
fastapi==0.115.0
uvicorn[standard]==0.30.0
pydantic==2.7.0

scikit-learn==1.6.1
numpy==1.26.4
pandas==2.2.2
pyarrow==16.0.0
joblib==1.4.2

sentence-transformers==3.0.0
torch==2.3.0

faiss-cpu==1.9.0
shap==0.45.0

streamlit==1.41.0
plotly==5.22.0

python-dotenv==1.0.1
requests==2.32.0
httpx==0.27.0
```

---

## Lancement

```powershell
# Terminal 1 — API
.venv\Scripts\activate
uvicorn api.main:app --reload --port 8000

# Terminal 2 — Dashboard
.venv\Scripts\activate
streamlit run app/streamlit_app.py

# OpenClaw — démarré séparément, lit skills/maintenance/SKILL.md automatiquement
```

Vérification rapide :

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

---

## Résultats

### Comparaison RandomForest vs Multi-Task Neural Network

Une architecture Multi-Task (trunk partagé + 3 têtes cause/durée/sévérité) a été testée en alternative aux 3 modèles indépendants :

| Métrique | RandomForest | Multi-Task NN |
|---|---|---|
| Cause — Weighted F1 | **0.753** | 0.268 |
| Cause — Macro F1 | **0.518** | 0.182 |
| Durée — MAE (hr) | 0.725 | **0.528** |
| Durée — R² | 0.958 | 0.658 |
| Sévérité — Weighted F1 | **0.975** | 0.900 |

**Conclusion documentée :** sur ce volume de données (2478 exemples, 50 classes de cause), RandomForest reste supérieur à un réseau de neurones pour la classification — la faible volumétrie, le bruit dans les labels, et la dominance des 384 dimensions d'embedding face à 9 features structurées expliquent cet écart. Le Multi-Task apporte cependant un gain net sur la régression de durée, confirmant l'intérêt du partage de représentation pour cette tâche spécifique.

---

## Défis techniques résolus

| Problème | Cause | Solution |
|---|---|---|
| `sklearn` version mismatch | Colab 1.6.1 vs local 1.5.0 | Alignement des versions locales sur Colab |
| FAISS incompatible numpy 2.x | faiss-cpu compilé pour numpy 1.x | `faiss-cpu==1.9.0` + `numpy==1.26.4` |
| Conflit streamlit / numpy | streamlit 1.35 bloque numpy≥2 | `streamlit==1.41.0` |
| `X has 393 features, expecting 392` | Modèles entraînés avec des `STRUCT_COLS` différents | Lecture dynamique de `n_features_in_` par modèle |
| `TypeError: bad operand for abs()` (SHAP) | `shap_values` sérialisé en liste imbriquée | `.flatten()` + conversion explicite en `float` |
| `KeyError` sur colonne Action | Nom réel de colonne = `Action`, pas `Action performed` | Diagnostic via `df.columns.tolist()` |
| KPIs "Equipment not found" | Nom mentionné par le technicien ≠ nom exact en base | Résolution automatique depuis les cas similaires FAISS + recherche floue à 5 niveaux |
| Similarité FAISS faible en français (0.42) | Modèle d'embedding anglais uniquement | Migration vers `paraphrase-multilingual-MiniLM-L12-v2` |
| OpenClaw n'exécute qu'un seul outil | Instructions SKILL.md trop permissives | Ajout d'un "workflow obligatoire" explicite + règle de traduction |

---

## Limitations connues

- **Volumétrie du dataset** — 2 478 exemples pour ~50 classes de cause est insuffisant pour les classes rares (1 à 6 exemples). Traité en partie par la classification hiérarchique et le RAG.
- **Bruit dans les labels** — la même description peut être associée à des causes différentes selon le technicien ayant rempli le rapport.
- **Actions correctives manquantes** — la colonne `Action` est vide dans la majorité des enregistrements, ce qui limite la richesse des recommandations RAG.
- **Confiance du classifieur plat** — souvent inférieure à 40% sur des descriptions nouvelles, d'où l'introduction de la classification hiérarchique et le warning explicite "human review recommended".
- **Suspicion de fuite de données** sur le modèle de régression de durée (R²=0.965) — `MTTR`/`Repair_Time_hr` ne doivent pas être utilisées comme features à l'inférence.

---

## Stack technique

| Composant | Technologie |
|---|---|
| Langage | Python 3.10 |
| Environnement d'entraînement | Google Colab |
| Environnement de déploiement | venv local (Windows) |
| Manipulation de données | pandas, numpy |
| Machine Learning | scikit-learn (RandomForest, GradientBoosting, SMOTE) |
| NLP | sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) |
| Recherche vectorielle | faiss-cpu |
| Explicabilité | shap |
| Sérialisation | joblib, pyarrow (parquet) |
| API REST | FastAPI + uvicorn |
| Dashboard | Streamlit + Plotly |
| Agent IA | OpenClaw + Gemini 3.1 Flash Lite |
| Canal utilisateur | WhatsApp |

---

## Pistes explorées / Roadmap

Ces approches ont fait l'objet d'expérimentations en notebook séparé, avec des résultats comparatifs documentés, mais ne sont **pas intégrées** dans le pipeline de production actuel :

- **DistilBERT multilingue fine-tuné** (`phase6_llm_classifier.ipynb`) — classification de cause par transformer plutôt que RandomForest sur embeddings figés
- **Multi-Task Learning** (`phase7_multitask.ipynb`) — testé et comparé au RandomForest (voir [Résultats](#résultats)) ; supérieur sur la durée, inférieur sur la cause à ce volume de données
- **Knowledge Distillation depuis Gemini** — utiliser les RCA générées par le Gemini local (via OpenClaw) comme *soft labels* pour entraîner un modèle étudiant léger
- **Architecture multi-agents** (Diagnosis / Memory / Planning séparés + agent proactif planifié) — conçue et discutée, non implémentée : l'orchestration reste portée par un unique `SKILL.md` multi-phases
- **Federated Learning** — architecture cible pour un déploiement multi-sites, simulable par split du dataset actuel
