# Security and Responsible Use

JobGuard is a research prototype, not an employment verification service.

- Do not interpret a low fraud-risk score as proof that an employer or vacancy is genuine.
- Do not upload identity documents, bank details, card numbers, passwords, one-time codes or other highly sensitive information as test data.
- Vacancy text remains local during English-language analysis. Russian translation is optional and requires a separate confirmation because the text is sent to an external translation provider.
- Translation services may retain or process submitted text under their own terms. Do not consent when a posting contains personal or confidential information.
- Model artifacts saved with `joblib`/pickle can execute code when loaded. Load only artifacts created by a trusted JobGuard training run or another trusted source.
- Use only datasets that you are authorized to process. Remove unnecessary personal data before training.
- A model trained on one job market or language may perform poorly on another. Monitor false positives and false negatives before any operational use.

## Reporting a vulnerability

Do not include real personal data or confidential vacancy text in public issue reports. Provide a minimal, synthetic reproduction instead.
