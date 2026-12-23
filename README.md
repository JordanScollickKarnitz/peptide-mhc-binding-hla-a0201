# Predicting peptide-MHC binding for HLA-A*02:01

Final project for BINF 760, Machine Learning for Bioinformatics (George Mason University).

Can a 9-amino-acid peptide sequence alone tell me whether it binds HLA-A*02:01? I labeled peptides as binders (IC50 of 500 nM or lower) or non-binders, encoded them two ways, and compared four scikit-learn models.

## What I did

- **Data:** the HLA-A*02:01 slice of the MHCnuggets training set (26,602 rows, built from IEDB assays). I kept quantitative 9-mers, merged repeat measurements by median, and dropped 112 peptides whose repeats disagreed about binder or not. That left 8,432 peptides, 37.2% binders.
- **Features:** one-hot by position (180 columns) and BLOSUM62 rows by position (180 columns).
- **Split:** peptides within 3 amino acid differences of each other were linked into clusters, and whole clusters stayed on one side of a 60/20/20 train/validation/test split.
- **Models:** logistic regression, RBF SVM, random forest, Naive Bayes. Settings tuned on validation ROC AUC, test set used once.
- **Checks:** random vs cluster-grouped split over 10 seeds, and an anchor check at positions 2 and 9.

## Main results (test set)

| Model | Encoding | ROC AUC | PR AUC |
|---|---|---|---|
| SVM (RBF) | BLOSUM62 | 0.937 | 0.887 |
| SVM (RBF) | one-hot | 0.940 | 0.894 |
| Logistic regression | BLOSUM62 | 0.940 | 0.893 |
| Logistic regression | one-hot | 0.939 | 0.892 |
| Naive Bayes | one-hot | 0.926 | 0.866 |
| Random forest | BLOSUM62 | 0.925 | 0.858 |

The top four are basically tied, so I would pick logistic regression because it is the simplest. A random split scored a bit higher than the grouped split (ROC AUC 0.944 vs 0.938 for the SVM), so near-copies of peptides do inflate the score a little. Positions 2 and 9 carry the most weight in both logistic regression and random forest, which matches the known anchor positions. The full write-up is in `report/`.

## Run it

```
pip install -r requirements.txt
python peptide_mhc_binding.py
```

Run it from this folder so `data/hla_a0201_binding.csv` is found. A notebook version is in `peptide_mhc_binding.ipynb` (the first cell installs Biopython, which Google Colab does not have). The full run takes a few minutes.

## Data source

`data/hla_a0201_binding.csv` is the HLA-A*02:01 subset of the MHCnuggets training data (Shao et al., 2020, Cancer Immunology Research), which was built from IEDB. Check the MHCnuggets and IEDB terms before reusing it.
