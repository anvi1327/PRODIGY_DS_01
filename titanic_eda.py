import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("titanic.csv")

print(data.head())
print(data.info())
print(data.describe())
print(data.isnull().sum())

data.drop(['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1, inplace=True)

data['Age'].fillna(data['Age'].median(), inplace=True)
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
data['Embarked'] = data['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

sns.countplot(x='Survived', data=data)
plt.show()
sns.countplot(x='Survived', hue='Sex', data=data)
plt.show()
sns.countplot(x='Survived', hue='Pclass', data=data)
plt.show()
sns.heatmap(data.corr(), annot=True)
plt.show()
