import pandas as pd

df = pd.read_csv(r'data\Questions.csv', nrows=2)
print('Questions columns:', df.columns.tolist())

df2 = pd.read_csv(r'data\Answers.csv', nrows=2)
print('Answers columns:', df2.columns.tolist())