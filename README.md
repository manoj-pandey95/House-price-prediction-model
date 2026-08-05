# House-price-prediction-model
Use Linear Regression and Decision Tree Regression to predict the Housing price based on given features. Decision Tree Regressor gives best result with R2 score of 0.79.                                                                                                                                                                                                        Data Present have 80 independent features and 1 dependent feature.                                                        **Null value handling philosophy-**
<img width="534" height="525" alt="Heat_map_check_null" src="https://github.com/user-attachments/assets/613bd685-6375-41a2-aa16-7024f229b27e" />
1.If more than 60% null in a column - Remove the feature.                                                                    2.If less than 5% null in a column - Replace by mode in categorical variable and median in numerical variable.               3.Other Null values to be handle case to case basis.

<img width="561" height="433" alt="Null_Feature_barplot" src="https://github.com/user-attachments/assets/9b2ed2bf-e220-4fd8-aa45-f70dd6ad800a" />

**Data transformation**
If a column and many categories - Combine less frequent categories into common category to reduce overall feature after conversion. 
Convert Categorical variable into numerical using One hot encoding (Nominal categories) 
**Train test split**
Split data into train and test .
**Model train and predict**
Train model-
1. Linear Regression
2. Decision Tree regression
Check R2 score
select model with more R2 score.

