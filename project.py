import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# Read dataset
df = pd.read_csv('heart.csv')
print(df)


# Total sum of null values
print("Total null values:", df.isnull().sum().sum())

# Dataset info
print(df.info())

# Label encoding only categorical string columns if needed
le = LabelEncoder()
if df['thal'].dtype == 'object':
    df['thal'] = le.fit_transform(df['thal'])
if df['cp'].dtype == 'object':
    df['cp'] = le.fit_transform(df['cp'])

# Splitting data into x and y
x = df[['age','sex','cp','trestbps','chol','fbs','restecg',
        'thalach','exang','oldpeak','slope','ca','thal']]  # features
y = df['target']  # labels


# Scaling features
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# Splitting into train and test
x_train, x_test, y_train, y_test = train_test_split(
    x_scaled, y, test_size=0.2, random_state=42)

# Training the Random Forest model
model = RandomForestClassifier()
model.fit(x_train, y_train)
# Step 2: Feature Scaling
X = df.drop('target', axis=1)
y = df['target']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 4: Model Training
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Step 5: Save Model, Scaler, and Columns
#with open('model.pkl', 'wb') as f:
#    pickle.dump(model, f)
pickle.dump(model,open("model.pkl",'wb'))

#with open('scaler.pkl', 'wb') as f:
#    pickle.dump(scaler, f)
pickle.dump(scaler,open("scalar.pkl",'wb'))


# Testing the model
y_pred = model.predict(x_test)
result = accuracy_score(y_test, y_pred)
print("Accuracy:", result)
model=pickle.load(open("model.pkl","rb"))

#with open('scaler.pkl', 'rb') as f:
#    scaler = pickle.load(f)
scaler=pickle.load(open("scalar.pkl","rb"))


# Checking model with custom input
a = int(input("Enter age: "))
b = int(input("Enter sex (1=male, 0=female): "))
c = int(input("Enter cp: "))
d = int(input("Enter trestbps: "))
e = int(input("Enter chol: "))
f = int(input("Enter fbs: "))
g = int(input("Enter restecg: "))
h = int(input("Enter thalach: "))
i = int(input("Enter exang: "))
j = float(input("Enter oldpeak: "))
k = int(input("Enter slope: "))
l = int(input("Enter ca: "))
m = int(input("Enter thal: "))

# Creating input DataFrame
input_df = pd.DataFrame([[a, b, c, d, e, f, g, h, i, j, k, l, m]],
                        columns=['age','sex','cp','trestbps','chol','fbs','restecg',
                                 'thalach','exang','oldpeak','slope','ca','thal'])

# Scaling user input same as training data
input_scaled = scaler.transform(input_df)

# Predicting
p = model.predict(input_scaled)
print("Predicted heart disease (1=Yes, 0=No):", p)
