# House-price-prediction-model
Use Linear Regression and Decision Tree Regression to predict the Housing price based on given features. Decision Tree Regressor gives best result with R2 score of 0.79.
Data Present have 80 independent features and 1 dependent feature.
/n**Null value handling philosophy-**
If more than 60% null in a column - Remove the feature.
If less than 5% null in a column - Replace by mode in categorical variable and median in numerical variable.
Other Null values to be handle case to case basis.
**Data transformation**
If a column and many categories - Combine less frequent categories into common category to reduce overall feature after convertion. 
Convert Categorical variable into numerical using One hot encoding (Nominal categories) 
**Train test split**
Split data into train and test .
**Model train and predict**
Train model-
1. Linear Regression
2. Decision Tree regression
Check R2 score
select model with more R2 score.
<img width="1019" height="468" alt="FMasVrnArea_After_distribution" src="https://github.com/user-attachments/assets/dd011669-1f22-43de-806f-eeeea787b67b" />
