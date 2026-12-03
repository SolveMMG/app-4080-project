# Student performance: classical models vs neural networks

This project compares classical machine learning models with neural networks on the UCI Student Performance dataset (Portuguese course, 649 students). There are two tasks:

- **Classification:** predict whether a student passes (final grade G3 of at least 10).
- **Regression:** predict the final grade G3, from 0 to 20.

**Main finding:** the neural network had no advantage on this small dataset. It matched the best classical models at classification and was the weakest model at regression.

The full analysis is in [notebooks/report.ipynb](notebooks/report.ipynb). Notebook outputs are not stored in Git, so run it to see the plots. The main plots are also in [figures/](figures/).

## Install and run

You need Python 3.12 or newer.

```bash
git clone https://github.com/SolveMMG/app-4080-project.git
cd app-4080-project
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install             # once per clone, see "Version control" below

python scripts/download_data.py  # saves the dataset to data/
python scripts/run_all.py        # about a minute; writes results/ and figures/
pytest
```

To run the report, open `notebooks/report.ipynb` in VS Code or Jupyter and choose the `.venv` kernel.

## Results

These are the results of the main experiment, which leaves out the earlier grades G1 and G2. Models are sorted by 5-fold cross-validation (CV) score on the training data, and the best one is in bold. The other columns are scores on a test set of 130 students that was not used to choose the model. The baseline ignores the features and always predicts "pass", or the average grade.

### Classification: pass or fail

| Model | CV macro F1 | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.696** | **0.815** | **0.864** | **0.927** | **0.895** | **0.572** |
| Decision Tree | 0.690 | 0.777 | 0.865 | 0.873 | 0.869 | 0.563 |
| MLP | 0.686 | 0.815 | 0.877 | 0.909 | 0.893 | 0.613 |
| Logistic Regression | 0.684 | 0.800 | 0.868 | 0.900 | 0.884 | 0.581 |
| KNN | 0.622 | 0.815 | 0.858 | 0.936 | 0.896 | 0.548 |
| Random Forest | 0.578 | 0.808 | 0.851 | 0.936 | 0.892 | 0.515 |
| Baseline | 0.458 | 0.846 | 0.846 | 1.000 | 0.917 | 0.458 |

Precision, recall and F1 are for the "pass" class. Macro F1 averages the F1 scores of the pass and fail classes.

**Best model: XGBoost**, but only just. The decision tree, MLP and logistic regression are too close to call.

About 85% of students pass, so always predicting "pass" already gives 85% accuracy, and no model beats that. What the models add is finding some of the students who fail. Even so, the best of them (the MLP) finds only 6 of the 20 failing students in the test set.

![Confusion matrices for the six classifiers](figures/confusion_matrices_without_grades.png)

### Regression: final grade

| Model | CV RMSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| **Random Forest** | **2.513** | **2.255** | **3.232** | **0.159** |
| Ridge | 2.565 | 2.436 | 3.368 | 0.087 |
| Linear Regression | 2.569 | 2.444 | 3.373 | 0.084 |
| XGBoost | 2.583 | 2.388 | 3.372 | 0.085 |
| Lasso | 2.633 | 2.230 | 3.232 | 0.159 |
| MLP | 2.945 | 2.732 | 3.772 | -0.145 |
| Baseline | 3.145 | 2.551 | 3.526 | -0.001 |

**Best model: random forest.** It explains only about 16% of the variation in grades (R²), so background and lifestyle say little about the exact grade. About half of its squared error comes from 5 test students whose final grade was 0. On the test set, the MLP did worse than predicting the average grade.

## What happens when G1 and G2 are included

G1 and G2 are the grades from the first and second periods of the same course. They are strongly correlated with G3 (0.83 and 0.92), so they leak most of the answer. We ran both tasks again with them included:

| Task | Best model without G1 and G2 | Best model with G1 and G2 |
|---|---|---|
| Classification (test macro F1) | XGBoost, 0.572 | XGBoost, 0.804 |
| Regression (test R²) | Random forest, 0.159 | Lasso, 0.884 |

![Test RMSE of each regressor with and without G1 and G2](figures/leakage_regression.png)

Every model improves, but mostly because it repeats earlier grades, not because it understands what helps students succeed. At the start of the year G1 and G2 do not exist yet, so these higher scores would not hold up in practice. Late in the year, using them is reasonable.

## Version control

### Types of version control system

| Type | Where the history is kept | Examples |
|---|---|---|
| Local | On one computer | RCS |
| Centralized | On one server; users check out a working copy | SVN, CVS |
| Distributed | Every clone has the full history | Git, Mercurial |

With SVN, committing needs a connection to the server, and the server is a single point of failure. With Git, you can commit, branch and view history offline, then share your work by pushing. Any clone can be used to restore the repository.

### How this project uses Git

- **Branches:** each member works on a personal or feature branch, such as `Michael`. After the initial commit, nobody commits directly to `main`.
- **Pull requests:** work reaches `main` through a pull request that another member reviews.
- **Commits:** commits are small and use the conventional-commit style (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- **nbstripout:** notebooks store their outputs in the file, which causes merge conflicts. nbstripout removes outputs when a notebook is staged, so Git only tracks the code and text. The outputs stay in your local copy.

To contribute:

```bash
git checkout main && git pull
git checkout -b your-branch
# make changes and commit them
git push -u origin your-branch   # then open a pull request to main on GitHub
```

## Repository structure

```text
data/                     dataset (not in Git)
scripts/download_data.py  downloads the dataset
scripts/run_all.py        runs every experiment
src/preprocess.py         loading, splitting, scaling and encoding
src/classifiers.py        classical classifiers
src/regressors.py         classical regressors
src/neural_net.py         neural networks (MLP)
src/evaluate.py           cross-validation, metrics and plots
notebooks/report.ipynb    data exploration, results and discussion
tests/                    pytest tests
results/                  results tables (CSV)
figures/                  plots (PNG)
```

## Dataset

Cortez, P. and Silva, A. (2008). Using data mining to predict secondary school student performance. *Proceedings of 5th Annual Future Business Technology Conference*.

Data: [UCI Machine Learning Repository, Student Performance (id 320)](https://doi.org/10.24432/C5TG7T).
