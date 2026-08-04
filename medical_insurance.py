# -*- coding: utf-8 -*-
"""
Created on Thu Jul 16 11:26:34 2026

@author: ASUS
"""

import numpy as np
import pandas as pd

df_path=r'C:\Users\ASUS\data_file\ml\kaggle\medical_insurance\medical_insurance.csv'
df=pd.read_csv(df_path)

df.drop_duplicates(inplace=True)
df.duplicated().sum()

col=df.columns

df.info()


df['smoker'].value_counts()



df['smoker']=df['smoker'].map({'no':0,'yes':1})
df['sex']=df['sex'].map({'male':1,'female':0})

df=pd.get_dummies(df,columns=['region'],drop_first=True,dtype=int)


corr=df.corr()
print(corr['charges'].sort_values(ascending=False))



import matplotlib.pyplot as plt

plt.scatter(x=df['age'],y=df['charges'])
plt.show()



plt.scatter(x=df['smoker'],y=df['charges'])

plt.show()

plt.scatter(x=df['sex'],y=df['charges'])

plt.show()



plt.scatter(x=df['bmi'],y=df['charges'])

plt.show()

plt.scatter(x=df['children'],y=df['charges'])

plt.show()


#df['log_charges']=np.log (df['charges'])


X=df[['age','sex','bmi','children','smoker']]

y=df['charges']


from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


from sklearn.preprocessing import StandardScaler

scaler=StandardScaler()

X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train_scaled,y_train)

y_pred=model.predict(X_test_scaled)

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
mae=mean_absolute_error(y_test,y_pred )
mse=mean_squared_error(y_test, y_pred)
r2=r2_score(y_test, y_pred)

rmse = np.sqrt(mse)


import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         color='red', linestyle='--', label='Perfect Prediction')

plt.xlabel('Actual Charges')
plt.ylabel('Predicted Charges')
plt.title(f'Actual vs Predicted Charges (R² = {r2:.4f})')
plt.legend()
plt.tight_layout()

plt.show()


##-------------------------------------cross_validation--------------------------------------



from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

pipeline=Pipeline([
    ('scaler',StandardScaler()),
    ('model',LinearRegression())
    ])

cv_score=cross_val_score(pipeline, X, y, cv=5, scoring='r2')
cv_r2=cv_score
mean_cv=round(cv_score.mean(),4)
std_cv=round(cv_score.std(),4)



##------------------------------------------tree_models---------------------------------------


from sklearn.ensemble import RandomForestRegressor

rf_pipe=Pipeline([
    ('model',RandomForestRegressor(random_state=42, n_estimators=100))
    ])


rf_cv_score=cross_val_score(rf_pipe, X, y,cv=5 ,scoring='r2')


rf_mean_cv=rf_cv_score.mean()
rf_std_cv=rf_cv_score.std()

rf_pipe.fit(X_train,y_train)
y_pred_rf=rf_pipe.predict(X_test)


mae_rf=mean_absolute_error(y_test, y_pred_rf)
mse_rf=mean_squared_error(y_test, y_pred_rf,)
r2_rf=r2_score(y_test, y_pred_rf)








##-----------------------------------------------------------------------------------------------------


