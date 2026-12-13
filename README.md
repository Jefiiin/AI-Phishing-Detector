# AI Phishing Detector

Flags suspicious URLs using machine learning, based only on the text of the link, so the page never has to be opened. Built as a mini project for AL23311 Artificial Intelligence.

## Features
- 53 features extracted from the URL (character counts, lengths, domain properties)
- Compares Logistic Regression, Decision Tree and Random Forest
- Streamlit dashboard showing a phishing score and risk level

## Results (test set, 5,431 URLs)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 79.5% | 94.5% | 79.0% | 86.1% | 0.885 |
| Decision Tree | 80.9% | 93.9% | 81.4% | 87.2% | 0.860 |
| **Random Forest** | **84.2%** | **95.4%** | **84.4%** | **89.5%** | **0.918** |

About 80% of the cleaned data is phishing, so read accuracy together with the other metrics. The Random Forest correctly clears 83.6% of legitimate URLs.

## Run it
1. `pip install -r requirements.txt`
2. Download `dataset_full.csv` from the [dataset repository](https://github.com/GregaVrbancic/Phishing-Dataset) into this folder
3. `python train.py` (creates `model.joblib`, `results.json` and the charts)
4. `streamlit run app.py`

## Limitations
- Genuine URLs with long paths can be wrongly flagged.
- Page content, certificates and domain age are not checked.
- The data was not split by domain, so scores may be optimistic.

## Dataset
G. Vrbančič, I. Fister Jr. and V. Podgorelec, "Datasets for phishing websites detection", *Data in Brief*, vol. 33, 106438, 2020.

## License
The code is under the MIT License. The dataset belongs to its authors.
