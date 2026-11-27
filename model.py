import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

url = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
df = pd.read_csv(url, low_memory=False)

df['MatchDate'] = pd.to_datetime(df['MatchDate'], errors='coerce')
df = df.sort_values('MatchDate')

features = [
    'HomeElo', 'AwayElo',
    'Form3Home', 'Form5Home', 'Form3Away', 'Form5Away',
    'OddHome', 'OddDraw', 'OddAway',
    'Over25', 'Under25'
]

df = df.dropna(subset=features + ['FTResult', 'MatchDate']).copy()

df['EloDiff'] = df['HomeElo'] - df['AwayElo']
df['Form5Diff'] = df['Form5Home'] - df['Form5Away']
features += ['EloDiff', 'Form5Diff']

train = df[df['MatchDate'] < '2023-01-01']
test = df[df['MatchDate'] >= '2023-01-01']

x_train, y_train = train[features], train['FTResult']
x_test, y_test = test[features], test['FTResult']

model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42, n_jobs=-1)
model.fit(x_train, y_train)

y_pre = model.predict(x_test)
acc = accuracy_score(y_test, y_pre)

print(f"Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pre))

ConfusionMatrixDisplay.from_predictions(y_test, y_pre)
plt.title("Confusion Matrix")
plt.show()
