import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.naive_bayes import CategoricalNB, BernoulliNB
from sklearn import metrics, svm
import numpy as np
import time
import os
import pickle

start_time = time.time()

data = pd.read_csv('personality-dataset.csv')

# renaming for better readability 
data.rename(columns={"Time_spent_Alone": "Daily_hours_spent_alone", "Social_event_attendance": "Social_event_attendance_frequency","Going_outside": "Going_outside_frequency"}, inplace=True)

binary_categories = ["Stage_fear", "Drained_after_socializing"]
ordinal_categories = ["Daily_hours_spent_alone", "Social_event_attendance_frequency", "Going_outside_frequency", "Friends_circle_size", "Post_frequency"]
target = "Personality"

print("Number of Extroverts and Introverts: " , data['Personality'].value_counts())

# remove duplicates
print(f"There are {data.duplicated().sum()} duplicates")
print(f"Amount with duplicates: {data.shape}")
data.drop_duplicates(keep='first', inplace=True)
print(f"Amount without duplicates: {data.shape}")

# remove rows with empty values
print(f"\nNumber of rows with empty values: {data.shape[0]}")
data.dropna(how='any', inplace=True)
print(f"Number of rows without empty values: {data.shape[0]}")

count = data['Personality'].value_counts()
print(f"\nThere are {count["Extrovert"]} are extroverts")
print(f"There are {count["Introvert"]} are introverts")

# checking for outlier

# for col in data.columns:
#     fig, axs = plt.subplots(nrows=2, figsize=(7,7))
#     print("column name :",col)
#     if col == 'Stage_fear' or col == "Drained_after_socializing" or col == "Personality":
#         axs[0].hist(data[col], bins=20)
#         plt.tight_layout()
#         plt.show()
#         # continue
#     else:
#         axs[0].hist(data[col], bins=20)
#         axs[1].boxplot(data[col])
#         plt.tight_layout()
#         plt.show()

# no outlier

df = data.copy()

# fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15,12), dpi=100)
# for ax, col in zip(axes.flatten(), binary_categories):
#     sns.countplot(x=col, data=df, hue=target, hue_order=['Extrovert', 'Introvert'], ax=ax, palette=['#ffaa37', '#b0d8a8'])
#     ax.set_xlabel(col)
#     ax.set_ylabel('Number of people')
#     ax.bar_label(ax.containers[0])
#     ax.bar_label(ax.containers[1])
#     ax.legend(title='Personality Type', loc=1, fontsize=7)

# fig.suptitle('Binary Categories vs Target', fontsize=16)
# fig.tight_layout()
# plt.show()


# fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(11,10), dpi=120)
# for ax, col in zip(axes.flatten(), ordinal_categories):
#     sns.countplot(x=col, data=df, hue=target, hue_order=['Extrovert', 'Introvert'], ax=ax, palette=['#ffaa37', '#b0d8a8'])
#     ax.set_xlabel(col)
#     ax.set_ylabel('Number of people')
#     ax.bar_label(ax.containers[0])
#     ax.bar_label(ax.containers[1])
#     ax.legend(title='Personality Type', loc=1, fontsize=7)

# fig.suptitle('Ordinal Categories vs Target', fontsize=16)
# fig.tight_layout()
# plt.show()

# Ordinal Categories

X_ordinal_values = df.drop(['Personality','Stage_fear', 'Drained_after_socializing'], axis=1).values
y_ordinal_values = df.get("Personality").values

X_ordinal_train, X_ordinal_test, y_ordinal_train, y_ordinal_test = train_test_split(X_ordinal_values, y_ordinal_values, test_size=0.2, random_state=42)

ordinal_model = CategoricalNB()
ordinal_model.fit(X_ordinal_train, y_ordinal_train)

ordinal_prediction=ordinal_model.predict(X_ordinal_test)

ordinal_accuracy = ordinal_model.score(X_ordinal_test, y_ordinal_test)
print("ordinal_accuracy: ", ordinal_accuracy)

print(metrics.classification_report(y_ordinal_test, ordinal_prediction))

# Encoding Binary Categories to 0 and 1 from 'Yes' and 'No'
df['Stage_fear'] = df['Stage_fear'].map({'Yes': 1, 'No': 0})
df['Drained_after_socializing'] = df['Drained_after_socializing'].map({'Yes': 1, 'No': 0})


# Binary Categories
X_binary_values = df.drop(["Daily_hours_spent_alone", "Social_event_attendance_frequency", "Going_outside_frequency", "Friends_circle_size", "Post_frequency", "Personality"], axis=1).values
y_binary_values = df.get("Personality").values

X_binary = df.drop(["Daily_hours_spent_alone", "Social_event_attendance_frequency", "Going_outside_frequency", "Friends_circle_size", "Post_frequency", "Personality"], axis=1)
print('X_binary ', X_binary)

X_binary_train, X_binary_test, y_binary_train, y_binary_test = train_test_split(X_binary_values, y_binary_values, test_size=0.2, random_state=42)

binary_model = BernoulliNB()
binary_model.fit(X_binary_train, y_binary_train)

binary_predictions=binary_model.predict(X_binary_test)

binary_accuracy = binary_model.score(X_binary_test, y_binary_test)
print("binary_accuracy: ", binary_accuracy)

print(metrics.classification_report(y_binary_test, binary_predictions))

# Cross-Validation
X_cv_values = df.drop(['Personality'], axis=1).values
y_cv_values = df.get("Personality").values

X_cv_train, X_cv_test, y_cv_train, y_cv_test = train_test_split(X_cv_values, y_cv_values, test_size=0.2, random_state=42)

clf = svm.SVC(kernel='linear', C=1)
num_folds = 5
kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_cv_train, y_cv_train, cv=kf)

print("Cross-Validation Scores")
for score in scores:
    print(f"{score * 100:.2f}%")

scores = np.array(scores*100)
scores_index = np.array([1, 2, 3, 4, 5])


ax = sns.barplot(x=scores_index ,y=scores)
ax.bar_label(ax.containers[0], fmt='%.2f%%')
ax.set_ylabel('Percent')
ax.set_xlabel('Folds')
ax.set_title("Cross-Validation Scores")

plt.ylim(min(scores) - .5, max(scores) + 1)
# plt.show()

end_time = time.time()
runtime = end_time - start_time
print(f"runtime: {runtime:.2f} seconds.")

os.makedirs('model', exist_ok=True)

with open('model/naive_bayes.pkl', 'wb') as f:
    pickle.dump(binary_model, f)

print("Model trained and saved successfully.")