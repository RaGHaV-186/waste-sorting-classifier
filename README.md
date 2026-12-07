# Waste Sorting Classifier

A neural network that recognises the material of a waste item from one photo
(cardboard, glass, metal, paper, plastic, trash) so it can name the right German bin.

Student project (SbA) for **AI & Deep Learning** (Prof. Holger Ziekow / Pascal Laube),
Hochschule Furtwangen, WiSe 26/27.

**Status:** feasibility tests done (Presentation 1). Best model so far: fine-tuned ResNet-18,
**90.5% validation accuracy, macro-F1 0.895**.

## Research question

How well can a neural network trained on a small public dataset recognise the material of a
waste item from one photo, and which technique from the course (MLP, CNN, data augmentation,
transfer learning) makes the biggest difference?

## Dataset

[TrashNet](https://github.com/garythung/trashnet) (G. Thung, M. Yang, Stanford, 2016, MIT licence):
2,527 photos, one item on a white background, 6 classes.

| Class     | Images | Share | German bin  |
| --------- | -----: | ----: | ----------- |
| paper     |    594 | 23.5% | Altpapier   |
| glass     |    501 | 19.8% | Altglas     |
| plastic   |    482 | 19.1% | Gelber Sack |
| metal     |    410 | 16.2% | Gelber Sack |
| cardboard |    403 | 15.9% | Altpapier   |
| trash     |    137 |  5.4% | Restmüll    |

Split: stratified 70 / 15 / 15 with seed 42 → **1,768 train / 379 validation / 380 test**
(trash: 96 / 21 / 20). The test set is not used until the final evaluation.

The images are not stored in this repository; `scripts/download_data.sh` downloads them.

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
./scripts/download_data.sh
```

Runs on a laptop. Uses the Apple GPU (MPS) or CUDA if available, otherwise the CPU.

## Usage

```bash
python -m src.data                           # check the split and one batch
python -m src.models                         # shapes and parameter counts
python -m src.train --exp E4b --epochs 10    # train one experiment (E1, E2, E3, E4a, E4b)
python -m src.evaluate --exp E4b             # per-class report + confusion matrix on validation
```

`train.py` saves the epoch with the lowest validation loss to `checkpoints/<exp>_best.pt`
(not in Git) and writes the loss curves and history to `results/`.
`evaluate.py` loads that checkpoint and writes `results/<exp>_val_report.txt` and
`results/<exp>_confusion.png`.

## Project structure

```
src/
  data.py       ImageFolder loading, stratified split, transforms, augmentation, DataLoaders
  models.py     MLP, SimpleCNN (lecture architecture), ResNet-18 transfer learning
  train.py      experiment settings, training loop, class-weighted loss, checkpoints, loss curves
  evaluate.py   loads a checkpoint, precision/recall/F1 per class, macro-F1, confusion matrix
scripts/
  download_data.sh   downloads TrashNet into data/
results/        loss curves, training histories, evaluation reports, confusion matrices
```

## Experiment design

Each experiment changes one thing compared to the one before. All use the same split, seed,
training loop and metrics: cross-entropy with class weights, Adam, batch size 32, and the
epoch with the lowest validation loss.

| Exp | Model                         | Input   | Augmentation | Learning rate | Question                              |
| --- | ----------------------------- | ------- | ------------ | ------------- | ------------------------------------- |
| E1  | MLP (49,152 → 512 → 128 → 6)  | 128 px  | no           | 1e-3          | How far without spatial structure?    |
| E2  | SimpleCNN (2 conv blocks)     | 128 px  | no           | 1e-3          | What do convolutions add?             |
| E3  | SimpleCNN                     | 128 px  | yes          | 1e-3          | Does augmentation reduce overfitting? |
| E4a | ResNet-18, ImageNet, frozen   | 224 px  | yes          | 1e-3          | Are pretrained features enough?       |
| E4b | ResNet-18, ImageNet, fine-tuned | 224 px | yes         | 1e-4          | Does adapting all layers help?        |

## Results (validation set, 379 photos)

| Exp | Model                    | Trainable weights | Time / epoch | Best epoch | Accuracy | Macro-F1 | Trash F1 |
| --- | ------------------------ | ----------------: | -----------: | ---------: | -------: | -------: | -------: |
| E1  | MLP                      |            25.2 M |          3 s |     4 / 10 |    51.2% |    0.489 |    0.444 |
| E2  | SimpleCNN                |             4.2 M |          3 s |     4 / 10 |    64.9% |    0.632 |    0.467 |
| E3  | SimpleCNN + augmentation |             4.2 M |          3 s |    22 / 30 |    75.5% |    0.732 |    0.576 |
| E4a | ResNet-18 frozen         |             3,078 |          6 s |    11 / 20 |    74.1% |    0.723 |    0.492 |
| E4b | ResNet-18 fine-tuned     |            11.2 M |         22 s |     9 / 10 |    90.5% |    0.895 |    0.816 |

Time per epoch on a MacBook Air (Apple GPU). Random guessing: 16.7%.

**Findings**

1. Convolutions beat the MLP: +13.7 points with 6× fewer weights.
2. Overfitting is the main problem on 2,527 photos: E2 reaches 99% training but 65% validation
   accuracy. Augmentation closes the gap and adds +10.6 points.
3. Frozen ImageNet features match our best CNN with only 3,078 trainable weights, but plateau at about 75%.
4. Fine-tuning all layers with a small learning rate gives the best result: 90.5% accuracy, every class F1 ≥ 0.81.
5. Glass is the hardest class (confused with plastic and metal). Class weights make the model find
   almost all trash (recall 0.95) but also call 8 other items trash (precision 0.71).

| E2 without augmentation | E3 with augmentation |
| --- | --- |
| ![E2 curves](results/E2_curves.png) | ![E3 curves](results/E3_curves.png) |

![E4b confusion matrix](results/E4b_confusion.png)

## Limitations

- All TrashNet photos show one item on a white background. Models trained on clean waste photos
  can perform much worse on real photos (Single et al., 2023, report about 50% in a real landfill setting).
- Results so far are validation results; the test set is used once at the end.
- Items made of several materials are out of scope.

## Next steps

- Real-world test: about 60 of our own phone photos and the
  [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) dataset (CC BY 4.0).
- E4c: ResNet-18 from scratch (separates architecture from pretraining).
- E5: MobileNetV3-Small (small and fast model).
- Final evaluation on the test set, error analysis, and a demo: photo → material → bin,
  with "unsure" below a confidence threshold chosen on the validation set.

## Learning log

- Step 0: project setup, reproducible environment, data kept out of Git
- Step 1: data pipeline: stratified split, transforms, augmentation, DataLoaders
- Step 2: MLP baseline (E1)
- Step 3: training loop with class-weighted loss and best-epoch checkpoints; E1 = 51.2%
- Step 4: SimpleCNN (E2) = 64.9%; augmentation (E3) = 75.5%
- Step 5: transfer learning with ResNet-18: frozen (E4a) = 74.1%, fine-tuned (E4b) = 90.5%
- Step 6: evaluation script: per-class precision/recall/F1, macro-F1, confusion matrices

## References

- G. Thung, M. Yang (2016): TrashNet. https://github.com/garythung/trashnet
- S. Single, S. Iranmanesh, R. Raad (2023): RealWaste: A Novel Real-Life Data Set for Landfill Waste
  Classification Using Deep Learning. Information 14(12):633.
- K. He et al. (2016): Deep Residual Learning for Image Recognition. CVPR.
- H. Ziekow, P. Laube: AI & Deep Learning lecture notes, Hochschule Furtwangen.

## Use of AI

Generative AI (Claude, Anthropic) was used as a tool to explain concepts, draft and review code,
and draft documentation and slides. All experiments were run by the team, all reported numbers
come from our own training and evaluation runs, and the team checked all content.
