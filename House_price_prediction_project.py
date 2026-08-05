# -*- coding: utf-8 -*-
"""
Created on Sun Aug  2 12:35:03 2026

@author: 91847
"""

# import required library
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
##########################################################################
#Exploratory data analysis
df=pd.read_csv('train.csv')
df.head(5)
df.tail(5)
df.columns
#give 81 columns-variables and 1460 rows
#80-features, SalePrice-Dependent variable
df.info()
#mix of categorical and numerical features
df_numeric=df.select_dtypes(exclude='object')
df_cat=df.select_dtypes(include='object')
# 43 Features -categorical, 38- features-Numerical
#########################################################################
#check for nulls
null_check=df.isnull().mean()*100
# %null values
sns.heatmap(df.isnull(), yticklabels='False', cbar=False)
plt.title('Heat map for features')
plt.show()
# Extract only null value related feature so easy to handle
null_per=df.isnull().mean()[df.isnull().mean()>0]*100 #check null remaining
#distribution of Null values
plt.bar(null_per.index, height=null_per)
plt.title('Null value %')
plt.show()
#drop ID as this is unique identifier
df=df.drop(['Id'],axis=1)
#some features have very high null valus- those can be removed
#feature have very high null may be droped
################# Data Missing >60%#######################################
#drop feature having more than 60 % missing values
for index in null_per[null_per>60].index:
    df=df.drop(index, axis=1)
    print(index)
df.shape
#till now total 4 features are droped
########################################################################
null_per=df.isnull().mean()[df.isnull().mean()>0]*100
#15 feature data still missing
###########  Data missing below 5%###########################
##As this will not impact data distibution - not much information lost
#Handle where null values Less than 5%
null_per=df.isnull().mean()[df.isnull().mean()<0.05][df.isnull().mean()>0]*100
#7 variable less than 5%
df[null_per.index].info()
#one numerical other categorical
# MasVnrArea is numerical
df['MasVnrArea'].isnull().sum()
#distribution
fig,(ax1)= plt.subplots(ncols=1,figsize=(12,5))
ax1.set_title('MasVnrArea Distribution')
sns.kdeplot(df['MasVnrArea'], ax= ax1,color='red',legend=True)
plt.show()
### check for fill by median- skewed
df['MasVnrArea']=df['MasVnrArea'].fillna(df['MasVnrArea'].median())
#after Distibution
fig,(ax1)= plt.subplots(ncols=1,figsize=(12,5))
ax1.set_title('MasVnrArea Distribution After')
sns.kdeplot(df['MasVnrArea'], ax= ax1,color='blue',legend=True)
plt.show()
# No Change in distribution - ok
null_per=df.isnull().mean()[df.isnull().mean()<0.05][df.isnull().mean()>0]*100
#6 feature with null values
df[null_per.index].info()
# for categorical variable- with 5% or less replace by mode
for i in null_per.index:
    df[i]=df[i].fillna(df[i].mode()[0])

df.isnull().mean()[df.isnull().mean()>0]*100
############################################################################
#################### Handle Remaining Data###############################
#check one by one and handle missing values case by case
# check LotFrontage
df['LotFrontage'].dtype
#this is a continous variable with numerical value.
#check distribution
fig,(ax1)= plt.subplots(ncols=1,figsize=(12,5))
ax1.set_title('LotFrontage Distribution')
sns.kdeplot(df['LotFrontage'], ax= ax1,color='red',legend=True)
plt.show()
#Right Skewed, missing values 17% 
#Option -1. Check for Median 
df_new=df['LotFrontage'].fillna(df['LotFrontage'].median())
#check distribution
fig,(ax1)= plt.subplots(ncols=1,figsize=(12,5))
ax1.set_title('LotFrontage Distribution NA vs Median')
sns.kdeplot(df['LotFrontage'], ax= ax1,color='red',legend=True)
sns.kdeplot(df_new,ax=ax1,color='blue')
plt.show()
# Distribution changes so can not use
#Optiom-2. Check for KNN imputer to fill null values
knn_imp= KNNImputer(n_neighbors=5)
df_new_knn=knn_imp.fit_transform(df[['LotFrontage','SalePrice']])
df_new_knn=pd.DataFrame(df_new)
#check distribution
fig,(ax1)= plt.subplots(ncols=1,figsize=(12,5))
ax1.set_title('LotFrontage Distribution NA vs Median vs Knn')
sns.kdeplot(df['LotFrontage'], ax= ax1,color='red',legend=True)
sns.kdeplot(df_new,ax=ax1,color='blue')
sns.kdeplot(df_new_knn['LotFrontage'],ax=ax1, color='yellow')
plt.show()
#Both methods giving same result anyone can be used.
#repalce this to data
df['LotFrontage']=df_new
# most values are centered around 50-100 and some are very large- use median.
df['LotFrontage'].describe()
###################################################################
null_per=df.isnull().mean()[df.isnull().mean()>0]*100
df[null_per.index[0]].value_counts()
# As replacing will mode will make data more unbalance 
# as we have 59% null value in MasVnrType and 47 % in FireplaceQu
#We can create new value to fill missing
df[null_per.index[0]]=df[null_per.index[0]].fillna('Missing')
#simillary for fireplaveQu
df[null_per.index[1]]=df[null_per.index[1]].fillna('Missing')
null_per=df.isnull().mean()[df.isnull().mean()>0]*100
# as only around 5% data is missing in others so may replace by mode
for i in null_per.index: 
    df[i]=df[i].fillna(df[i].mode()[0])
    print(i)
#check for any null left
null_per=df.isnull().mean()[df.isnull().mean()>0]*100
# All null value handled

##############################################################################
##################Convert Categorical data into numerical####################
# Convert categorical variable into numerical values
# Check for categorical data
df_numeric=df.select_dtypes(exclude='object')
df_cat=df.select_dtypes(include='object')
df_cat.columns
#check for type of categories in each column
for i in df_cat.columns:
    print(i,' Categories\n')
    print(df[i].value_counts())
    ('\n')
# As description of data is not present, assume nominal data
#Category Neighborhood have many categories , so try to reduce categories
#Rule category count less than 50 may be clubed together as other category
count=df['Neighborhood'].value_counts()
threshold= 50
relp=count[count < threshold].index
df_neighbor=np.int64(pd.get_dummies(df['Neighborhood'].replace(relp,'other'),drop_first=True))
#same for exterior2nd
count=df['Exterior2nd'].value_counts()
threshold= 50
relp=count[count < threshold].index
df_Ext2=np.int64(pd.get_dummies(df['Exterior2nd'].replace(relp,'new1'),drop_first=True))
#Same for experior1st
count=df['Exterior1st'].value_counts()
threshold= 50
relp=count[count < threshold].index
df_Ext1=np.int64(pd.get_dummies(df['Exterior1st'].replace(relp,'new2'),drop_first=True))
#One hot encoder- nominal data
#using sklearn- for remaining categorical variable
ohe= OneHotEncoder(drop='first',sparse_output=False)
df_remain=ohe.fit_transform(df[df_cat.columns.drop(['Neighborhood','Exterior2nd','Exterior1st'])])
#finally connect all the array horizontal
df_final=np.hstack((np.array(df_numeric.drop('SalePrice',axis=1)),df_neighbor,df_Ext1,df_Ext2,df_remain))
######################################################################################
#Exploratory data Analysis
df_final=pd.DataFrame(df_final)
df_final.info()
df_final.describe()
df_final.isnull().sum().sum()
#######################################################################################
#correlation matix between different variable for numerical data

Corr_matrix=df_final.corr(method='pearson')[df_final.corr(method='pearson')>0.9]
################################################################################
################### Train test split###########################################
#train-test-split

x_train, x_test, y_train, y_test =train_test_split(df_final,
                                                   df['SalePrice'], test_size=0.2,
                                                   random_state=42)
x_train.shape, x_test.shape

##################### Model Training ########################################
##################
#linear regression
le_reg=LinearRegression()
le_reg.fit(x_train,y_train)
le_reg.score(x_train,y_train)
le_reg.coef_
le_reg.intercept_
y_pred_le=le_reg.predict(x_test)
#Metrices
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mean_absolute_error(y_test, y_pred_le)
mean_squared_error(y_test, y_pred_le)
r2_score(y_test,y_pred_le)
##############################################
#Decesion tree regression
from sklearn.tree import DecisionTreeRegressor
dt=DecisionTreeRegressor(criterion='squared_error',max_depth=5)
dt.fit(x_train,y_train)
y_pred_dt=dt.predict(x_test)
r2_score(y_test,y_pred_dt)
