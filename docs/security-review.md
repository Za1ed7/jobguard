# Security Review

## Main risks

- **False negatives:** a scam may be classified as low risk. Users must not treat a low score as proof of legitimacy.
- **False positives:** genuine job postings can be flagged, especially if wording resembles known scam examples.
- **Domain and language shift:** a model trained on an English-language dataset may not generalize to Russian or other markets. Machine translation can alter meaning.
- **External translation:** when the user explicitly approves Russian translation, the full vacancy text is sent to a third-party service. The UI explains this before sending.
- **Untrusted model files:** Joblib/pickle artifacts must only be loaded from a trusted origin.
- **Sensitive data:** vacancy texts may include contact details. Test with synthetic or minimized content and avoid submitting identity, banking or authentication secrets.

## Mitigations in this prototype

- Caution-oriented result text; no “verified safe” status.
- Explicit consent before translation.
- File-size and empty-input checks.
- Train/test separation before fitting TF-IDF or resampling.
- Generated model files are local and excluded from Git.

## Limitations

This prototype does not verify company registration, domain ownership, recruiter identity, payment requests in the real world, or the existence of the advertised job. It should not be used as an automated hiring or enforcement decision system.
