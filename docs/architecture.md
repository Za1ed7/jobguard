# Architecture

```mermaid
flowchart TD
    A[CSV job-posting dataset] --> B[Validate labels and text fields]
    B --> C[Stratified train/test split]
    C --> D[Fit TF-IDF on training text only]
    D --> E[Optional SMOTE on training vectors only]
    E --> F[Random Forest classifier]
    D --> G[Transform untouched test text]
    F --> H[Hold-out evaluation]
    G --> H
    F --> I[Save model artifact]
    J[User selects UTF-8 TXT] --> K{Text language}
    K -->|English| L[Local TF-IDF transform]
    K -->|Russian / mixed| M[Ask explicit translation consent]
    M -->|Decline| N[Stop without sending text]
    M -->|Approve| O[External translation service]
    O --> L
    I --> L
    L --> P[Risk-oriented result and disclaimer]
```

## Modules

- `data.py`: CSV validation, label normalization and vacancy text assembly.
- `training.py`: stratified split, train-only TF-IDF, train-only SMOTE, Random Forest and hold-out metrics.
- `prediction.py`: trusted artifact loading and single-text inference.
- `language.py`: script-based Russian/English heuristic (not full language identification).
- `translation.py`: optional external translator adapter.
- `app.py`: Tkinter interface and background analysis thread.

## Saved artifacts

`artifacts/jobguard_model.joblib` stores the fitted vectorizer and classifier together. `metrics.json` contains hold-out metrics and split metadata. `top_features.csv` lists the most important TF-IDF features according to the trained forest. Generated artifacts are excluded from Git.
