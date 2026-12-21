# Flagging Guest Complaints in Airbnb Reviews (NLP)

An end-to-end NLP pipeline that sorts Airbnb guest reviews into positive, neutral and negative, and flags complaints for staff. I used a large language model (through the Groq API) once to create training labels, then trained a small, free model that runs in-house.

I built this project for the Big Data Analytics module of my MSc in Data Science, AI & Digital Business at GISMA University of Applied Sciences, Germany.

## The problem

A property management company in Singapore has over 40,000 guest reviews and nobody reads them, so complaints sit unread for weeks. If negative reviews are flagged automatically, staff can act on the few that matter instead of skimming thousands.

The blocker: the public data has review text but no sentiment labels, so there is no target variable to train on.

## Data

- Source: Inside Airbnb, Singapore snapshot of 29 June 2026 (`reviews.csv`, 41,265 reviews), https://insideairbnb.com/get-the-data/ (licence CC BY 4.0)
- `reviews.csv` is not included here because it holds reviewer names. Download it from Inside Airbnb and put it next to the notebook if you want to re-run sections 3 to 5.
- `labelled_reviews.csv` is included: the 1,200 English reviews and their labels from section 5 (899 positive, 199 negative, 102 neutral). Sections 6 to 13 run from this file alone, with no API key needed.

## Pipeline

The steps are: raw reviews, cleaning, language filter, stratified sampling, LLM labelling (Groq), TF-IDF, logistic regression, evaluation and threshold tuning.

1. Cleaning: removed HTML leftovers (`<br/>`), empty reviews, and reviews under 40 or over 1,500 characters, leaving 32,785.
2. Language filter: about 85% of reviews are English. The model ignores the rest, so roughly one guest in seven is not covered.
3. Sampling: a random sample would be about 90% positive, so I used VADER scores only as a pre-filter to pick a more balanced pool of 1,200 reviews to label.
4. Labelling: I sent the pool to `openai/gpt-oss-20b` on Groq in batches of 12 at temperature 0. The API key is typed in at runtime and never saved in the notebook.
5. Label check: I read 50 labels myself and agreed with 49. I also explain why this 98% is an upper bound and not a fair estimate.
6. Modelling: I compared logistic regression, linear SVM and naive Bayes against an always-positive baseline, measured a noise floor across five random splits, and tested TF-IDF settings one at a time.

## Results

Three-class model (test set of 300 reviews):

| Metric | Value |
|---|---|
| Accuracy | 0.840 |
| Macro-F1 | 0.703 (baseline 0.286) |
| 5-fold CV macro-F1 | 0.630 plus or minus 0.041 |
| Negative recall | 0.76 (38 of 50 caught) |

Two-label model (complaint / no complaint), which is what I would deploy:

| Threshold | Complaints caught | Precision | Reviews staff read (of 300) |
|---|---|---|---|
| 0.50 | 82% | 0.57 | 72 |
| 0.40 | 94% | 0.50 | 94 |
| 0.30 | 98% | 0.37 | 134 |

At a threshold of 0.40, staff read under a third of the reviews and still see 94% of complaints.

What I learned:

- Only `class_weight='balanced'` made a real difference. Stopwords, bigrams and `min_df` all stayed inside the noise floor.
- Removing stopwords hurt, because "not" and "no" are the strongest complaint signals.
- The words driving complaints were smell, dirty, small, noise and pillows, which are all things a host can fix.
- The rarest error is the expensive one: only 2 of 300 unhappy guests were read as happy.

## Limitations

- The labels come from an LLM, not from people, so the scores measure how well the model copies the LLM.
- My 50-review label check mostly covered easy positive reviews, so the quality of the neutral and negative labels is not really known.
- TF-IDF ignores word order, so mixed reviews and sarcasm are hard. Every misclassified example was a mixed review.
- English only, one city, one platform.

## How to run

```bash
git clone https://github.com/anandborkaraero20-cpu/airbnb-review-sentiment-nlp.git
cd airbnb-review-sentiment-nlp
pip install -r requirements.txt
jupyter notebook airbnb_review_sentiment_nlp.ipynb
```

To run from section 6 onward, only `labelled_reviews.csv` is needed. To re-run sections 3 to 5, download `reviews.csv` and get a free Groq API key. Do not re-run the labelling cell unless you want new labels, because it uses API tokens.

## Files

- `airbnb_review_sentiment_nlp.ipynb`: the full notebook with outputs
- `labelled_reviews.csv`: the 1,200 LLM-labelled reviews
- `requirements.txt`: Python packages

## References

- Hutto, C.J. and Gilbert, E. (2014) 'VADER: a parsimonious rule-based model for sentiment analysis of social media text', *Proc. 8th AAAI ICWSM*, pp. 216-225.
- Inside Airbnb (2026) *Get the data: Singapore, 29 June 2026*. https://insideairbnb.com/get-the-data/
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *JMLR*, 12, pp. 2825-2830.

## Author

Anand Surendra Borkar, [GitHub](https://github.com/anandborkaraero20-cpu), [LinkedIn](https://www.linkedin.com/in/anand-surendra-borkar-19567472)
