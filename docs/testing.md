# Testing

Run all automated tests with:

```bash
python -m pytest
```

The tests cover label normalization, text assembly, language-script detection, training split behavior, persistence of model artifacts and prediction output shape. They use small synthetic rows and do not demonstrate real-world accuracy.

The Tkinter interface requires a graphical desktop session and is not instantiated by the unit tests. Russian translation is an optional network integration and is not called by tests.


## Pre-release verification

The package was verified in the build environment with 16 passing automated tests. The synthetic demo training run completed with 90 records (67 training, 23 untouched test) and all displayed metrics equal to 1.0. This perfect result is expected from the deliberately repetitive, synthetic examples and is **not evidence of real-world accuracy**.
