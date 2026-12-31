# Predicting Progression-Free Survival in Hormone-Receptor Positive Metastatic Breast Cancer treated with CDK4/6 Inhibitors

Repository for Pannunzio S, Mastrantoni L, Maliziola N, et al. *Predicting Progression-Free Survival in Hormone-Receptor Positive (HR+/HER2–) Metastatic Breast Cancer (MBC) treated with CDK4/6 Inhibitors: A Machine Learning Approach.* The Breast 2026:104715. https://doi.org/10.1016/j.breast.2026.104715.



This repository provides a step-by-step tutorial for inference and indipendent validation of the models.

## Graphical interface
A user-friendly interface is also available for single patient predictions at: https://cdk46i-metastatic-bc-ml-jkc3ij9ut3wu6cc3nphjps.streamlit.app/ .

You can input patient characteristics and get the predicted risk group and SHAP explanations in real-time.

## Quick Start

Follow the instructions below to clone the repository and set up the environment.

### 1. Clone the repository or download it from GitHub
Make sure you have [Git](https://git-scm.com/downloads) installed. Then, from command prompt, clone the repository:
```bash
git clone https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml.git
```

### 2. Create and activate the Conda environment
Make sure you have [Anaconda](https://www.anaconda.com/products/distribution) installed.

Using Anaconda Prompt:

**a.** Go to the directory 
```bash
cd cdk46i-metastatic-bc-ml\env
```

**b.** Create conda enviroment (this may take few minutes)
```bash
conda env create -f env.yml
```

**c.** Activate the enviroment 
```bash
conda activate cdk46i-metastatic-bc-ml
```
Check that everything is okay: (base) should change to (cdk46i-metastatic-bc-ml). Now close the Anaconda Prompt.

**d.** Open the "Validation.ipynb" notebook
Set the directory in the main folder and open the notebook in your IDE. Choose the environment "cdk46i-metastatic-bc-ml" and run the code to reproduce the results of our validation cohort.

## Using an external validation cohort
### 1. Prepare your data
The **"Datasets"** folder contains the following files, which can be used as templates.
- **"validation_dataset.xlsx"**: Excel file containing the data to replicate the validation step of the original manuscript. This SHOULD NOT be modified.
- **"Inference_dataset.xlsx"**: An Excel template containing 5 patients to be used for reference. Please prepare your dataset (or modify this file) according to this template. See "Input preparation" sections for further details.
- **"Inference_with_predictions.xlsx"**: An example on how the file should look after running the inference notebook.  

#### Input preparation

Binary variables should be coded as 1/0. All other variables should be numeric. The data should have the following columns names and levels: 

##### Predictors
- **Age**: Age at diagnosis. Numeric, we suggest evaluating patients from 30 to 85 years since outside these boundaries predictions may be unreliable.
- **Menopausal**: Menopausal status. Binary, 1 is post-menopausal, otherwise 0.
- **Hormone_Resistance_Primary** and **"Hormone_Resistance_Secondary"**: Hormone resistance. Binary, 1 is resistant. They are mutually exclusive, hormone sensitivity is coded as both 0.
- **ER**: Estrogen receptor status. Numeric, from 0 to 100.
- **PgR**: Progesteron receptor status. Numeric, from 0 to 100.
- **HER2**: HER2 Low/Zero status. Binary, 1 is HER2 Low.
- **Ki67**: Ki67status. Numeric, from 0 to 100.
- **Histotype**: Binary, 1 is Non ductal, ductal histologies are 0.
- **M_Brain**, **"M_Liver"**, **"M_Bone"**, **"M_Peritoneal"**: Presence of brain, liver, bone or peritoneal metastasis. Binary, 1 is presence of metastases. Multiple 1's are allowed.
- **Bone_Only**: Bone-only disease. Binary, 1 is bone-only disease. If 1, M_Bone should be 1 too and M_Brain, M_Liver and M_Peritoneal should be 0.
- **Sinc**: Metastatic at diagnosis. Binary, 1 is yes.
##### Outcomes
- **PD**: Progression-free survival event. Binary, 1 if event is observed and 0 if patient is censored.
- **PFS**: Progression-free survival time, in months. Numeric, we suggest evaluating patients with at least 1 month of follow-up.

NB. The pipeline for evaluation includes a step for imputing missing data from the training dataset (to avoid information leakage). Any other methods can be used for indipendent data, as long as the imputed set is passed in the correct format. Please refer to the "Datasets" folder for any doubts.

### 2. Run the notebooks
The **"Notebooks"** folder contains the following Jupyter notebooks:
- **Validation.ipynb**: The notebook provides step-by-step instructions to replicate the validation results of the original manuscript. The input can be modified to perform indipendent external validation and calcualate metrics on new data.
- **Inference.ipynb**: A ready-to-use notebook to perform inference and calculate risk scores for further analysis. 

We suggest to use the provided conda environment to run the notebooks, this can be done selecting the "cdk46i-metastatic-bc-ml" enviroment from your IDE. We recommend using Visual Studio Code or PyCharm.


## Notebook overview
This part should serve as an overview of the basic steps of the inference pipeline. Please refer to the notebook "Inference.ipynb" to perform the analysis.

**a.** Import the required packages for inference and visualization 
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sksurv.datasets import get_x_y
import joblib
```

**b.** Load your data and split them into variables (X) and outcomes (y)
```python
data = pd.read_excel(data_path)
X, y = get_x_y(data, attr_labels, survival=True, pos_label=1)
```

**c.** Load the model
```python
model_gbm = joblib.load(model_path)
```

**d.** Get predictions
```python
# Predict survival functions and risk scores
surv_fns = model_gbm.predict_survival_function(X) # Predict survival function
risk_scores = model_gbm.predict(X)  # Predict risk scores (Higher risk = worse PFS)
```
**e.** Append predictions to the original dataframe.

## Connected papers
If you found this work interesting, you may also like:

- Mastrantoni L, Garufi G, Giordano G, Maliziola N, Di Monte E, Arcuri G, et al. *Accessible model predicts response in hormone receptor positive HER2 negative breast cancer receiving neoadjuvant chemotherapy.* NPJ Breast Cancer 2025;11:11. https://doi.org/10.1038/s41523-025-00727-w.
- Mastrantoni L, Garufi G, Giordano G, Maliziola N, Di Monte E, Arcuri G, et al. *Comparison of machine learning and deep learning models for survival prediction in early-stage hormone receptor-positive/HER2-negative breast cancer receiving neoadjuvant chemotherapy.* ESMO Real World Data and Digital Oncology 2025;10:100184. https://doi.org/10.1016/j.esmorw.2025.100184.
- Mastrantoni L, Orlandi A, Palazzo A, Garufi G, Fabi A, Daniele G, et al. *The likelihood of being helped or harmed as a patient-centred tool to assess cyclin dependent kinase 4/6 inhibitors clinical impact and safety in metastatic breast cancer: a systematic review and sensitivity-analysis.* EClinicalMedicine 2023;56:101824. https://doi.org/10.1016/j.eclinm.2023.101824.
- Garufi G, Mastrantoni L, Maliziola N, Monte E Di, Arcuri G, Frescura V, et al. *Activity and Efficacy of Neoadjuvant Chemotherapy in Luminal-HER2 Negative Early Breast Cancer according to HER2 Score (Low vs Score 0): A Retrospective Study.* Clin Breast Cancer 2025. https://doi.org/10.1016/j.clbc.2025.02.016.
- Mastrantoni L, Garufi G, Di Monte E, Maliziola N, Pasqualoni M, Pontolillo L, et al. *Adjuvant denosumab in early breast cancer: a systematic review and meta-analysis of randomized controlled clinical trials.* Ther Adv Med Oncol 2023;15. https://doi.org/10.1177/17588359231173180.
- Giordano G, Mastrantoni L, Landi F. *Development and Validation of Quantile Regression Forests for Prediction of Reference Quantiles in Handgrip and Chair‐Stand Test.* J Cachexia Sarcopenia Muscle 2025;16. https://doi.org/10.1002/jcsm.13868.

## Affiliations

*Sergio Pannunzio (1), Luca Mastrantoni (2), Noemi Maliziola (2), Letizia Pontolillo (2), Giovanna Garufi (2), Elena Di Monte (2), Alessandra Emiliani (1), Margherita Sgambato (2), Anna Cardillo (1), Antonella Palazzo (2), Armando Orlandi (2), Giampaolo Tortora (2), Emilio Bria (1,2).*

(1) Ospedale Isola Tiberina – Gemelli Isola, Roma, Italy; 
(2) Comprehensive Cancer Center, Fondazione Policlinico Universitario Agostino Gemelli IRCCS, Università Cattolica del Sacro Cuore, Roma, Italy. 

![alt text](https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml/blob/main/App/logo.PNG)

## License
This repository uses two licenses:
- **Code** (notebooks, `App/` source code, `Models/`, environment files and everything not listed below): [MIT License](LICENSE).
- **Data** (`Datasets/` and `App/shap_background_gbm.pkl`): [CC BY-NC 4.0](LICENSE-DATA), free for non-commercial use with citation of the original publication.

For commercial use of the data, please contact the corresponding author.

## Contact
Correspondence: *Mastrantoni Luca [luca.mastrantoni01@icatt.it]*


