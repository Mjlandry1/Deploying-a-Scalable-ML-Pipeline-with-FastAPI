# Model Card

For additional information see the Model Card paper:
https://arxiv.org/pdf/1810.03993.pdf

## Model Details

The model was developed by Marcus Landry as part of
the Udacity Machine Learning DevOps program.

The model is a scikit-learn Random Forest classifier
that predicts whether annual income exceeds $50,000.

The model uses 100 decision trees, a maximum depth
of 10, balanced class weights, and a random state
of 42 for reproducibility.

Categorical features are processed using one-hot
encoding. Target labels are converted into binary
values using a label binarizer.

The model and preprocessing objects are serialized
using pickle and served through a FastAPI application.

## Intended Use

The model is intended for educational research,
historical income analysis, and demonstration of
machine learning deployment practices.

It should not be used to determine loan eligibility,
employee compensation, financial assistance, or
other consequential decisions about individuals.

## Training Data

The supplied census dataset contains 32,561 records
and 14 input features.

The dataset contains numerical and categorical
information about individuals, including education,
occupation, age, and employment characteristics.

Missing categorical information represented by
question marks was replaced with an Unknown category.

Whitespace was removed and 24 exact duplicate
records were removed before splitting the data.

The resulting dataset contains 32,537 records.

An 80/20 stratified split was used to preserve
the distribution of the income categories.

The training dataset contains 26,029 records.
The categorical encoder and label binarizer were
fitted exclusively on the training dataset.

The supplied CSV appears to be adapted from:

Becker, B. & Kohavi, R. (1996). Adult [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C5XW20

Original dataset license: CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

## Evaluation Data

The model was evaluated using 6,508 held-out records.

The evaluation data was transformed using the
encoder fitted on the training dataset to prevent
preprocessing-related data leakage.

Performance was also evaluated across individual
categories of all eight categorical features.

## Metrics

Precision, recall, and F1 were selected because
the original dataset contains approximately 76%
of records in the lower income category and 24%
in the higher income category.

The positive class represents income above $50,000.

| Metric | Score |
|--------|-------|
| Precision | 0.5402 |
| Recall | 0.8865 |
| F1 | 0.6713 |

The model identifies most individuals in the
higher income category but produces a substantial
number of false-positive predictions.

Selected categorical slice results:

| Employment category | Count | F1 |
|---------------------|-------|----|
| Self-emp-inc | 215 | 0.8110 |
| Federal-gov | 191 | 0.7514 |
| Private | 4574 | 0.6581 |
| Self-emp-not-inc | 499 | 0.6262 |
| Unknown | 357 | 0.5812 |
| Never-worked | 2 | 0.0000 |
| Without-pay | 2 | 0.0000 |

Complete categorical evaluation results are
available in slice_output.txt.

## Ethical Considerations

The dataset contains sensitive demographic
information, including race and sex.

Historical income patterns may reflect existing
social and economic inequalities.

Differences in performance across categorical
groups warrant further investigation but do not
independently establish the cause of bias.

Categories containing very few observations
cannot support reliable conclusions.

The model should not be used to make consequential
financial or employment decisions.

## Caveats and Recommendations

The model currently demonstrates higher recall
than precision. Future improvements should focus
on reducing false positives while maintaining
an acceptable recall score.

Additional validation should investigate
performance disparities across demographic groups.

Hyperparameter tuning and classification threshold
selection should use separate validation data or
cross-validation rather than the held-out test set.

Historical income data may not represent current
economic conditions or population characteristics.

The model should be retrained and independently
validated on representative contemporary data
before considering broader applications.
