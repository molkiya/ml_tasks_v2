import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.cluster import AffinityPropxagation
from sklearn.cluster import MeanShift

metrics = []

# get csv data
df = pd.read_csv('../data/data.csv', usecols=[1, 2], header=0)
kmeans = KMeans(n_clusters=2, random_state=0, n_init='auto').fit(df)

print(f"Результат кластеризации: {kmeans.predict([[1, 1]])}")
print(f"K-mean-cent: {kmeans.cluster_centers_}, labels {kmeans.labels_}")

df['y1']=kmeans.labels_
plt.figure()
sns.scatterplot(data=df, x='A-1',y='A-2', hue='y1')
plt.title('Кластеризация с помощью KMeans')
plt.show()

df = df.drop('y1', axis=1)
affinity_propagination = AffinityPropagation(random_state=5).fit(df)

print(f"Результат кластеризации: {affinity_propagination.predict([[1, 1]])}")
print(f"AffinityPropagation-cent: {affinity_propagination.cluster_centers_}, labels {affinity_propagination.labels_}")

df['y2']=affinity_propagination.labels_
plt.figure()
sns.scatterplot(data=df, x='A-1',y='A-2', hue='y2')
plt.title('Кластеризация с помощью AffinityPropagation')
plt.show()

df = df.drop('y2', axis=1)
meanshift = MeanShift(bandwidth=2).fit(df)

print(f"Результат кластеризации: {meanshift.predict([[1, 1]])}")
print(f"MeanShift-cent: {meanshift.cluster_centers_}, labels {meanshift.labels_}")

df['y3']=meanshift.labels_
plt.figure()
sns.scatterplot(data=df, x='A-1',y='A-2', hue='y3')
plt.title('Кластеризация с помощью MeanShift')
plt.show()