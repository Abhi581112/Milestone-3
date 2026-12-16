# SomnoScope — Milestone 3
Educational automatic sleep-stage scoring using the supplied trained CNN + Transformer checkpoint, Sleep-EDF Expanded (PhysioNet, ODC Attribution 1.0). Original architecture and preprocessing adapted from the Milestone 2 notebook; AI-assisted application code must be acknowledged in the coursework declaration and reviewed by the student.

## Setup (Windows / PyCharm)
Use Python 3.11 or 3.12, open this folder as a project, and run in its terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000. Installation needs internet; inference does not. All model files are already included. No retraining needed. Requirements are proposed pinned versions, not verified as an installed combination in this environment.

Upload an EDF with EEG Fpz-Cz at 100 Hz; use PSG files, not Hypnogram annotation files. Public source: https://physionet.org/content/sleep-edfx/1.0.0/. Do not upload personal data. Full recordings are scored from sample zero in 30-second epochs; incomplete tails are dropped. Training used annotation-aligned epochs, dropped unknown/movement stages and trimmed wake using true labels; the app cannot do that without annotations. This is a deployment distribution difference. No resampling or alternative channels are silently accepted. Confidence is uncalibrated; 60% is an illustrative review threshold. Estimated sleep time is not a clinical measurement.

## Tests
From the project root, using the virtual environment Python:
```
python -m tests.smoke
python -m tests.parity parity_reference.npz
```
For the parity file, copy `tests/colab_parity_cell.txt` into the original Colab notebook after training and export, run it, and put the downloaded NPZ in the project root. Do not publish that NPZ (contains EEG). This checks the same three targets with their original recording context, not arbitrary isolated epochs. The app calls the same Predictor inference module. Document actual probabilities, maximum difference and result. For application testing, use three licensed EDF recordings from subjects outside all Milestone 2 splits (SC400–SC411), e.g. check available SC412/SC413/SC414 recordings; do not use held-out test subjects SC408/SC409 until final evaluation. Record filenames, predictions, confidence and CPU seconds; no ground truth accuracy is implied. Test invalid .txt and corrupt EDF via browser; take screenshots. Report measured end-to-end timing separately if desired.

## Validation results (provided export)
Accuracy 0.8715178; Cohen's kappa 0.8229309; macro-F1 0.8331754; N1 F1 0.5500634. These are validation results, not independent test or application results.

## GitHub
Keep private until submission; include source, model files, requirements, and original executed notebook. Do not commit datasets, parity NPZ or private EDFs. Test the clean clone and repository access before submission.
