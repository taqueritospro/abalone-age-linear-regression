# Linear Regression from Scratch vs. scikit-learn (Abalone Age)

Machine learning course project (TC3009C, AI concentration, Tecnológico de Monterrey, September 2026).

It predicts the age of abalones, measured as the number of shell rings, from their physical measurements. The same model is built twice: once by hand with gradient descent using only NumPy and pandas, and once with scikit-learn's `SGDRegressor`. Comparing both shows how a framework changes the results of the same algorithm.

## Dataset

[Abalone](https://archive.ics.uci.edu/dataset/1/abalone) from the UCI Machine Learning Repository: 8 physical features (sex, length, diameter, height and four weights) and the number of rings as the target. It's included in `data/abalone.data`.

## What each script does

| Script | Approach |
| --- | --- |
| `no-framework/nf.py` | Exploratory analysis, removal of rows with zero height, one-hot encoding of sex, z-score standardization, and linear regression trained with batch gradient descent written by hand |
| `framework/cf.py` | The same preparation, then `SGDRegressor` with a constant learning rate of 0.01 for 1,000 epochs, plus a Ridge (L2) model for comparison |

Both use a 70% / 15% / 15% split for training, validation and test, and track the mean squared error (MSE) across epochs to diagnose the fit.

## Results

| Model | Test MSE | Test R² |
| --- | --- | --- |
| From scratch (batch gradient descent) | 6.84 | 0.34 |
| scikit-learn `SGDRegressor` | 4.69 | 0.57 |

Both models show high bias and low variance, meaning they underfit. `SGDRegressor` does better because it updates the weights after each instance. L2 regularization (Ridge) didn't fix the problem, which makes sense: it's designed to reduce overfitting, not underfitting. The paper also explores the effect of tuning the learning rate.

The full analysis is in `paper/a01199004_paper.pdf` (in Spanish).

## Run it

Requires Python 3 with pandas, NumPy and Matplotlib; the framework version also needs scikit-learn. Each script reads the data from `../data/`, so run it from its own folder:

```bash
pip install pandas numpy matplotlib scikit-learn

cd no-framework && python nf.py
cd ../framework && python cf.py
```

## Author

Oswaldo Isaias Hernández Santes
