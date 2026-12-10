# NFL Fourth-Down Play Prediction

Classifying NFL regular-season fourth-down play calls (run, pass, punt, field goal) with a decision tree, random forest, and fully connected network. Final project for Physics 5680 at The Ohio State University (Autumn 2026).

## Question
Given the game situation on fourth down, can we predict whether the offense will **run, pass, punt, or attempt a field goal**?

## Data
- Source: [nflreadpy](https://github.com/nflverse/nflreadpy) play-by-play data (nflverse)
- Regular-season, regulation fourth downs from 2016 to 2025: **37,414 plays**
- Features: yards to goal, yards to first down, score differential, game seconds remaining, half seconds remaining, quarter
- Split: 80/10/10 train/validation/test, stratified by play type

## Models
- Most-frequent-class baseline (always predicts punt)
- Decision tree (max_depth tuned on validation macro-F1)
- Random forest (300 trees)
- Fully connected network (one hidden layer of 64 ReLU units)

## Results
| Model | Validation Macro-F1 | Validation Accuracy |
|---|---|---|
| Baseline | 0.182 | 57.3% |
| Decision Tree | 0.755 | 85.5% |
| **Random Forest** | **0.768** | **86.9%** |
| FCN | 0.735 | 87.6% |

The random forest was chosen and scored **0.759 test macro-F1 (86.0% accuracy)**. All models predict punts and field goals well but struggle to separate runs and passes, likely because the features describe the game situation rather than team strategy.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Noah_Price_Final_Project.ipynb
```
Tested with Python 3.11. The data downloads automatically through nflreadpy, and the full notebook runs in about a minute on CPU.

## Author
Noah Price
