# Ridge-Regression

# Ridge Regression: Understanding and Implementation with Python

## Project Overview

After exploring Linear Regression ([read about my first Machine Learning algorithm](https://medium.com/@adedokunjuliusayobami/14-weeks-of-mathematics-later-my-first-machine-learning-algorithm-f652dac54726)) and learning about some of its limitations, including its susceptibility to overfitting and coefficient instability in the presence of multicollinearity, I moved on to another regression algorithm: **Ridge Regression**.

Ridge Regression is a regularised version of Linear Regression. It introduces an L2 penalty into the model's loss function. While ordinary Linear Regression focuses on minimising prediction errors, Ridge Regression minimises prediction errors while also penalising large coefficient values.

The L2 penalty encourages the model to keep its coefficients small, thereby reducing model complexity. This helps address overfitting and makes coefficient estimates more stable, particularly when independent features are highly correlated.

Another advantage of Ridge Regression is its ability to produce a unique coefficient solution in high-dimensional datasets, including situations where the number of features exceeds the number of observations, provided the regularisation strength (alpha) is positive.

### Understanding the Regularisation Strength (Alpha)

One important parameter in Ridge Regression is the **regularisation strength**, commonly represented by `alpha` in Scikit-learn.

It controls how strongly the model penalises large coefficients. A larger alpha applies stronger regularisation, shrinking coefficients more aggressively towards zero. A smaller alpha applies weaker regularisation.

When alpha is set to zero, the regularisation penalty disappears, and Ridge Regression reduces to ordinary Linear Regression (assuming the same feature representation and intercept handling).

However, a larger alpha does not necessarily produce a better model. As regularisation increases, model variance generally decreases while bias increases. If alpha is too large, the model may underfit the data.

This raised an important question: How do we determine the appropriate alpha?

This introduced me to **hyperparameter tuning**. I explored two Scikit-learn approaches:

- `GridSearchCV`: A general-purpose hyperparameter tuning tool that evaluates specified parameter combinations using cross-validation.
- `RidgeCV`: A Ridge Regression estimator with built-in cross-validation for selecting the regularisation strength.

While both approaches can be used to identify an appropriate alpha, `GridSearchCV` can tune multiple estimator parameters simultaneously, whereas RidgeCV focuses its built-in model selection on alpha.

I also learnt that Ridge Regression is sensitive to feature scales because its penalty operates on coefficient magnitudes. Features with different scales can receive different effective levels of regularisation. This makes feature standardisation particularly important.

Finally, Ridge Regression does not perform feature selection. Unlike Lasso Regression, which can shrink some coefficients exactly to zero, Ridge Regression generally shrinks coefficients towards zero without eliminating them.

These were some of the concepts I explored before moving on to the practical implementation.

For a more detailed account of my learning experience, see my accompanying article:

**[Moving Beyond Linear Regression: My Journey into Ridge Regression](https://medium.com/@adedokunjuliusayobami/moving-beyond-linear-regression-my-journey-into-ridge-regression-8373f129d6b5)**

---

## Learning Objectives

The primary objective of this project was to understand and implement Ridge Regression using Python and Scikit-learn.

Specifically, I wanted to:

- Understand how L2 regularisation works.
- Understand how the regularisation strength (alpha) influences coefficient shrinkage.
- Explore the importance of feature scaling when implementing Ridge Regression.
- Understand data leakage and the importance of splitting datasets before preprocessing.
- Explore hyperparameter tuning using `GridSearchCV` and `RidgeCV`.
- Evaluate the model using appropriate regression metrics.
- Compare Ridge Regression with my previous Linear Regression implementation.

**Note:** This was primarily a learning exercise, not an attempt to build a production-ready prediction system. Consequently, I did not perform extensive exploratory data analysis or comprehensive data cleaning. I only handled missing values before proceeding with the implementation.

---

## Dataset

I used a housing price prediction dataset obtained from Kaggle, containing housing-related information and their corresponding median house values.

The original dataset contains 10 columns: nine independent variables (features) and one dependent variable (target).

### Features

| Feature | Description |
|---|---|
| longitude | Geographic longitude |
| latitude | Geographic latitude |
| housing_median_age | Median age of houses |
| total_rooms | Total number of rooms |
| total_bedrooms | Total number of bedrooms |
| population | Population of the area |
| households | Number of households |
| median_income | Median income |
| ocean_proximity | Proximity to the ocean |

**Target variable:** `median_house_value`

All independent variables except `ocean_proximity` contain numerical values. `ocean_proximity` contains categorical string values, which required categorical encoding before model training.

The target variable contains continuous numerical values, making this a regression problem.

After handling missing values, the dataset contained **20,433 observations**.

Following categorical encoding, the independent variables increased from 9 to 12 columns.

Since the primary objective was understanding Ridge Regression, I did not perform additional exploratory data analysis at this stage.

---

## Technologies Used

The following Python libraries were used:

| Library | Purpose |
|---|---|
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Data preprocessing, model implementation, hyperparameter tuning and evaluation |
| Matplotlib | Data visualisation |
| Statsmodels | Statistical analysis and diagnostics |

---

## Implementation

### 1. Handling Missing Values

I started by inspecting the dataset columns alongside their respective numbers of missing values.

To handle missing values quickly, I dropped the rows containing missing observations.

After this operation, the dataset contained 20,433 rows.

### 2. Separating Features and Target

Next, I separated the independent variables (features) from the dependent variable (target).

The independent variables were used to predict `median_house_value`.

### 3. Categorical Encoding

One of the independent variables, `ocean_proximity`, contained string values, which could not be directly used by the Ridge Regression estimator.

To address this, I applied categorical encoding to convert the categorical values into numerical representations.

After encoding, the shape of the independent variables changed to:

- Rows: 20,433
- Columns: 12

This increased the number of features from 9 to 12.

### 4. Splitting the Dataset

I proceeded to split the dataset into training and test sets.

During this process, I explored the `random_state` parameter in Scikit-learn and learnt that it controls the randomness involved in shuffling the observations before splitting.

Setting `random_state` to an integer makes the splitting reproducible, provided the dataset and other splitting parameters remain unchanged.

### 5. Feature Scaling

Ridge Regression is sensitive to differences in feature scales because its regularisation penalty operates on coefficient magnitudes.

I therefore used `StandardScaler` to standardise the independent variables.

I also learnt an important lesson about data leakage during preprocessing.

Scaling involves two operations:

- **Fit:** Learn the scaling parameters (mean and standard deviation) from the data.
- **Transform:** Apply the learned parameters to standardise the data.

Fitting the scaler on the entire dataset before splitting would allow information from the test set to influence the scaling parameters.

This introduces data leakage because the test set is supposed to represent unseen data.

The appropriate approach is to split the dataset first, fit the scaler using the training data, and then use the learned scaling parameters to transform both the training and test data.

For more rigorous cross-validation, preprocessing should also be incorporated into a Scikit-learn Pipeline so that scaling is fitted independently within each cross-validation training fold.

---

## Hyperparameter Tuning

After preprocessing the data, I explored two approaches to finding an appropriate regularisation strength:

- `GridSearchCV`
- `RidgeCV`

Initially, `GridSearchCV` appeared to perform better than `RidgeCV`. However, I later discovered that my comparison was not entirely fair because I had used different cross-validation settings and different alpha candidates.

I corrected this by ensuring both approaches used the same:

- Training data.
- Preprocessing procedure.
- Cross-validation strategy.
- Evaluation metric.
- Candidate alpha values.

This was important because differences in these settings could influence the results, making it difficult to determine whether the differences came from the methods themselves or the evaluation setup.

Interestingly, both approaches identified the same best regularisation strength:

```python
Best Alpha: 25.950242113997373
```

Since both approaches returned the same alpha, I used this value to train the final Ridge Regression model rather than treating them as separate model configurations.

**An important lesson:** When comparing different models or approaches, ensure that you use consistent evaluation settings to make a fair and reliable comparison.

---

## Model Evaluation

After identifying the best alpha, I trained the final Ridge Regression model.

I evaluated its performance on both the training and test datasets using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

I also examined the training and test predictions to understand how well the model performed on the data it had seen during training and on unseen observations.

### Observations

The model achieved a slightly better R² score on the test data than on the training data.

For MSE and RMSE, the training results were slightly better, as lower values indicate better predictive performance.

However, the differences between the training and test results were relatively small.

Overall, the model demonstrated similar predictive performance on both datasets, suggesting reasonable generalisation to unseen observations.

---

## Key Observations and Lessons Learnt

After comparing the Ridge Regression results with those from my previous Linear Regression implementation, I noticed that the improvement in predictive performance was not significant.

Ridge Regression did not perform noticeably better than Linear Regression on this dataset.

This introduced me to another important lesson in Machine Learning:

**Data is life.**

It does not matter how sophisticated an algorithm is; if the data is not properly explored, cleaned, prepared and represented, the model's performance may not improve significantly.

A more advanced algorithm does not automatically translate into better predictions.

This experience reinforced my understanding that building a good Machine Learning model goes beyond selecting an algorithm. Understanding the dataset, identifying its limitations, handling missing values, investigating outliers, examining relationships between features and applying appropriate preprocessing techniques are equally important.

The quality of the data and how well we prepare it can make a significant difference to model performance.

---

## Conclusion

This project helped me understand the principles behind Ridge Regression and gain practical experience implementing it with Scikit-learn.

Beyond learning about L2 regularisation and hyperparameter tuning, I gained a better understanding of feature scaling, data leakage, cross-validation and fair model evaluation.

Although Ridge Regression did not significantly outperform my Linear Regression model, the experience provided valuable insights into the relationship between model complexity, regularisation and predictive performance.

**Next step:** Lasso Regression.

---

## Further Reading

- [Moving Beyond Linear Regression: My Journey into Ridge Regression](https://medium.com/@adedokunjuliusayobami/moving-beyond-linear-regression-my-journey-into-ridge-regression-8373f129d6b5)
- [14 Weeks of Mathematics Later: My First Machine Learning Algorithm](https://medium.com/@adedokunjuliusayobami/14-weeks-of-mathematics-later-my-first-machine-learning-algorithm-f652dac54726)
