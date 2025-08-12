import pandas as pd
import numpy as np
from matplotlib import pyplot as plt


df=pd.read_csv("titanic.csv")
#show first 10 rows,shape of the dataset,column names,their datatypes
x=df.head(10)
y=df.shape
print(x)
print("THE SHAPE OF THE DATASET>>",y)
print("The column names are",df.columns)
print("Their datatypes are",df.dtypes)

#summary statistics
print(df.describe)
print(df.isnull().sum())
numeric_cols = df.select_dtypes(include=['number']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
print(df.isnull().sum()) #post filling null values with mean value

#filtering
cond_set=df[df['Age']>30]
print(cond_set)

df_sorted = df.sort_values(by="Age", ascending=False)
print(df_sorted.head(5))

#mean
mean_age_per_class = df.groupby("Pclass")["Age"].mean()
print(mean_age_per_class)

#histogram
df["Age"].hist(bins=20, edgecolor='black')
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Distribution of Passenger Ages")
plt.show()

#bar chart
mean_age_per_class.plot(kind="bar", color="skyblue", edgecolor="black")
plt.xlabel("Passenger Class")
plt.ylabel("Average Age")
plt.title("Average Age by Passenger Class")
plt.show()

#save
df.to_csv("processed_data.csv", index=False)
