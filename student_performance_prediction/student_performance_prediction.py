import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,recall_score,precision_score,classification_report

data=pd.read_csv("student_performance_dataset.csv")
df=pd.DataFrame(data)

print(df.info())
print(df.describe())
print(df.head())
print(df.isnull().sum)
print(df.tail())
print("\nShape of Dataset:",df.shape)
print("\nColumn Names:",df.columns)
print("\nData Types:",df.dtypes)
print("\nIndex Info:",df.index)
print("\nValues:",df.values)
print("\nDuplicate Rows:", df.duplicated().sum())
for col in df.select_dtypes(include='object').columns:
    print(f"Unique values in {col}: {df[col].unique()}")


# Visualization:
# 1. Correlation Heatmap
print("\n")
print("Correlation Heatmap")
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(),annot=True,cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# 2. Distribution of Study Hours
print("\n")
print("Distribution of Study Hours")
sns.histplot(df['Study_Hours'],kde=True,bins=10,color='skyblue')
plt.title("Distribution of Study Hours")
plt.xlabel("Study Hours")
plt.ylabel("Count")
plt.show()

# 3. Distribution of Sleep Hours
print("\n")
print("Distribution of Sleep Hours")
sns.histplot(df['Sleep_Hours'],kde=True,bins=10,color='orange')
plt.title("Distribution of Sleep Hours")
plt.xlabel("Sleep Hours")
plt.ylabel("Count")
plt.show()

# 4. Pass/Fail Count
print("\n")
print("Pass/Fail Count")
sns.countplot(x='Pass',data=df,hue='Pass',palette='Set2')
plt.title("Pass/Fail Distribution")
plt.xlabel("Pass (1 = Yes, 0 = No)")
plt.ylabel("Count")
plt.show()

# 5. Relationship Visualization
print("\n")
print("Relationship Visualization")
sns.lmplot(x='Study_Hours', y='Sleep_Hours',hue='Pass',data=df,aspect=1.3,height=5)
plt.title("Study vs Sleep Hours (Pass/Fail Separation)")
plt.show()

# 6 . Scatterplot
print("\n")
print("Scatterplot")
sns.scatterplot(x='Study_Hours',y='Sleep_Hours',data=df)
plt.title("Scatter Plot of Study and Sleep Hour")
plt.xlabel("Study Hours")
plt.ylabel("Sleep Hours")
plt.show()

# Model Training
X=df[['Study_Hours','Sleep_Hours']]
y=df['Pass']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# Logistic Regression
model=LogisticRegression()
model.fit(X_train,y_train)

# Random Forest Classifier
rf_model=RandomForestClassifier(n_estimators=100,random_state=42)
rf_model.fit(X_train,y_train)

# Model Prediction
y_pred=model.predict(X_test)
rf_pred=rf_model.predict(X_test)

# Model Evaluation
def evaluate_model(name, y_true, y_pred):
    print(f"\n--- {name} ---")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.2f}")
    print(f"Precision: {precision_score(y_true, y_pred):.2f}")
    print(f"Recall: {recall_score(y_true, y_pred):.2f}")
    print(f"F1 Score: {f1_score(y_true, y_pred):.2f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

evaluate_model("Logistic Regression",y_test,y_pred)
evaluate_model("Random Forest Classifier",y_test,rf_pred)

# Accuracy Of Both Models
lr_acc=accuracy_score(y_test,y_pred)
rf_acc=accuracy_score(y_test,rf_pred)
print(f"Logistic Regression Accuracy: {lr_acc:.2f}")
print(f"Random Forest Classifier Accuracy: {rf_acc:.2f}")


# New Data Frame with Model and its Accuracy
new=pd.DataFrame({'Models':['Logistic Regression','Random Forest Classifier'],'Accuracy':[lr_acc,rf_acc]})

# Comparision of both models using the BarChart
print("\n")
print("Comparision of both models using the BarChart")
sns.barplot(x='Models',y='Accuracy',data=new,hue='Models',palette='coolwarm')
plt.title("Models Comparision")
plt.ylabel("Accuracy Score")
plt.show()

# Feature Importance Visualization
print("\n")
print("Feature Importance Visualization")
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns)
feat_imp.sort_values(ascending=True).plot(kind='barh', color='skyblue')
plt.title("Feature Importance in Random Forest Model")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

# Interactive Prediction Model
print("Enter the Student Details For the Prediction / Enter 'q' to Quit:")

while True:
  user_input=input("\nPress Enter to continue or press 'q' to Quit:").lower()
  if user_input=='q':
    break
  study_hours=float(input("Enter the Study Hours:"))
  sleep_hours=float(input("Enter the Sleep Hours:"))
  new_data=pd.DataFrame({'Study_Hours':[study_hours],'Sleep_Hours':[sleep_hours]})
  pred=model.predict(new_data)
  print("Prediction:","Pass" if pred[0]==1 else "Fail")
