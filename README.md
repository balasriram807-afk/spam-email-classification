# Spam Email Classification

A Python and machine-learning project that classifies emails as **spam** or **ham (legitimate email)** using the SpamAssassin email corpus. The notebook walks through dataset preparation, text preprocessing, traditional machine-learning models, an LSTM deep-learning model, model evaluation, and SVM hyperparameter tuning.

## Spam Checker Web App

**[Try the live demo](https://spam-email-classification-dyld.onrender.com/)** (free hosting, so it can take about a minute to wake up).

![Spam Checker](screenshot.png)

Paste an email to see whether the model thinks it is spam, and which words pushed it that way.

### Run it

```bash
pip install -r requirements.txt
python app.py
```

### How it works

- A linear SVM with TF-IDF features gives the score.
- Red words push towards spam, green towards ham.
- Simple rules flag requests for money, urgency, login details, links and excessive punctuation.
- If a link's domain does not match the sender, the app warns you, and an email the model rated safe is marked "CHECK". The model judges wording only, so this rule covers one of its blind spots. Genuine newsletters can trigger it too.

### Keeping link and email tokens

The first version of the text cleaning removed the `URLTOKEN` and `EMAILTOKEN` markers it had just added. The app's model was retrained with lowercase markers so they are kept. The notebook still shows the first version.

| Spam score on the test set | Before | After |
|---|---|---|
| Precision | 0.9875 | 0.9874 |
| Recall | 0.9895 | 0.9874 |
| F1 | 0.9885 | 0.9874 |

The difference is one spam email out of 478, so the fix did not improve the score.

### Limitations

- The model learned from the old SpamAssassin corpus, so it can miss modern targeted scams.
- A score close to 0 is shown as "NOT SURE".
- The warning rules are hints and can be wrong.

## Project Notebook

Open the notebook in Google Colab:

[**Spam_Email_Classification.ipynb**](Spam_Email_Classification.ipynb)

## Dataset

The notebook uses the **SpamAssassin dataset** arranged as nine `.tar.bz2` archive files. The archives are expected in this Google Drive folder:

`MyDrive/NLP_LAB_03/SpamAssassin_Dataset/`

The notebook checks for these nine archives, extracts the emails, identifies duplicate messages, extracts email content, checks labels, and creates a master CSV dataset.

**Note:** The dataset archives are not included in this GitHub repository. Add them to the expected Google Drive folder before running the dataset-preparation cells.

## Workflow

1. Mount Google Drive and check that the dataset archives are present.
2. Extract and inspect the email files.
3. Detect duplicate emails and check label consistency.
4. Extract email subject and message content; create a labeled master CSV.
5. Clean text, tokenize it, and remove English stopwords.
6. Split the data into training and test sets.
7. Convert text into features using **Bag of Words (BoW)** and **TF-IDF**.
8. Train and compare:
   - Logistic Regression
   - Multinomial Naive Bayes
   - Linear Support Vector Machine (SVM)
   - Each of the above with both BoW and TF-IDF features
9. Train and evaluate an **LSTM** deep-learning model.
10. Compare model performance, inspect misclassified emails, and tune an SVM using GridSearchCV.

## Evaluation

The notebook evaluates models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Comparative performance plots

It also saves evaluation tables and a selected best classifier for later use.

## Technologies

- Python
- Google Colab / Google Drive
- pandas, NumPy
- NLTK
- scikit-learn
- TensorFlow / Keras
- Matplotlib, Seaborn
- joblib, SciPy

## Running the Project

1. Open the notebook using Google Colab.
2. Upload or place the nine SpamAssassin archive files in `MyDrive/NLP_LAB_03/SpamAssassin_Dataset/`.
3. Run the notebook cells in order, starting with Google Drive mounting and dataset verification.
4. Allow the notebook to create its extracted-data, processed-data, saved-model, checkpoint, and results folders in Google Drive.

The notebook stores generated files under `MyDrive/NLP_LAB_03/`, so Google Drive is used to persist datasets, trained models, checkpoints, and evaluation results.

## Outputs

Depending on the notebook stages run, generated artifacts include:

- Master and preprocessed CSV datasets
- BoW and TF-IDF vectorizers
- Vectorized training and test data
- Trained ML model files
- LSTM model and training checkpoints
- Model comparison and GridSearchCV result CSVs
- Confusion matrices and comparison graphs
- Misclassified email records

## Repository Contents

- `Spam_Email_Classification.ipynb` — complete project notebook
- `app.py` — spam checker web app
- `svm_fixed_tokens.pkl` — trained model used by the app
- `optimized_svm_gridsearch.pkl` — earlier model, kept for comparison
- `requirements.txt` — packages needed to run the app
- `screenshot.png` — picture of the app

## Disclaimer

This repository includes the trained model used by the web app, but not the SpamAssassin dataset archives or the other generated model/data files. Results depend on the dataset files and the execution environment used.

---

## Ownership

© 2026 **BALA SRI RAM S.** ([balasriram807-afk](https://github.com/balasriram807-afk)). All rights reserved.

This is the original repository. The work may not be copied, redistributed, or submitted as someone else's without written permission. See [LICENSE](LICENSE).
