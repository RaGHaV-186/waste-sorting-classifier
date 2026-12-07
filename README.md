# Waste Sorting Classifier

A neural network that recognises the material of a waste item from one photo
(paper, cardboard, glass, plastic, metal, trash) and names the German bin.
HFU Deep Learning (Ziekow / Laube), SbA project, WiSe 26/27.

## Setup

    uv venv --python 3.12 && source .venv/bin/activate
    uv pip install -r requirements.txt
    ./scripts/download_data.sh

## Experiments

| Exp | Model            | Val accuracy | Macro-F1 | Parameters |
| --- | ---------------- | ------------ | -------- | ---------- |
| E1  | MLP baseline     | –            | –        | –          |
| E2  | SimpleCNN        | –            | –        | –          |
| E4a | ResNet-18 frozen | –            | –        | –          |

## Learning log

- Step 0: project setup, reproducible environment, data kept out of Git
