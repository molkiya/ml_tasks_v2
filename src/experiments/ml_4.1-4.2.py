import pandas as pd
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

metrics = []

# get csv data
df = pd.read_csv('../data/data.csv')
df_columns = df
df_columns = df_columns.iloc[:, 1:]

# reduce the spread between column values
for column in df_columns:
    max_index = df_columns[column].idxmax()
    max_value = df_columns.loc[max_index, column]
    df_columns[column] = df_columns[column] / max_value

df_columns = df_columns.assign(S=df['S'])
df_columns['S'] = df_columns['S'].replace({2: 1, 3: 1})

# split the DataFrame into training and testing sets (50/50) with fixed random_state
df_train, df_test = train_test_split(df_columns, test_size=0.5, random_state=65)

class MachineLearning:
    def __init__(self):
        random.seed(321)
        self.weights = np.round(np.random.uniform(0, 1, 28), 5)
        self.w0 = round(random.uniform(0, 1), 5)
        self.error = -2
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0
        self.beta = 0
        self.fScore = 0
        self.accuracy = 0
        self.recall = 0
        self.precision = 0

    @staticmethod
    def __error_bias__(error, attribute, vidroy, norm=0.01):
        return -(error) * norm * attribute * vidroy

    @staticmethod
    def __compare__(res, etalon):
        return etalon - res

    def __set_metrics__(self, res, etalon):
        if res == 0:
            if etalon == 0:
                self.tn += 1
            else:
                self.fn += 1
        if res == 1:
            if etalon == 0:
                self.fp += 1
            else:
                self.tp += 1

    def __calculate_complex_metrics__(self):
        self.accuracy = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn)
        self.precision = self.tp / (self.tp + self.fp)
        self.recall = self.tp / (self.tp + self.fn)
        self.fScore = (pow(1 + self.beta, 2) * self.tp) / (
                pow(1 + self.beta, 2) * self.tp + pow(self.beta, 2) * self.fn + self.fp)

    def __drop_metrics__(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def training(self, arrays):
        self.__drop_metrics__()
        for array in arrays:
            a = array[:-1]
            etalon = array[-1]
            temp = self.__process_sigma__(a)
            self.__set_metrics__(temp, etalon)
            self.error = self.__compare__(temp, etalon)
            temp1 = self.__vidroy_hoff__(a)
            if self.error != 0:
                self.w0 -= self.__gradient__(a) * 0.01
                for i in range(len(self.weights)):
                    self.weights[i] -= self.__error_bias__(self.__gradient__(a), a[i - 1], temp1)

        self.__calculate_complex_metrics__()

    def test(self, arrays):
        self.__drop_metrics__()
        for array in arrays:
            a = array[:-1]
            etalon = array[-1]
            temp = self.__process_sigma__(a)
            self.__set_metrics__(temp, etalon)

        self.__calculate_complex_metrics__()

    def __vidroy_hoff__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, self.weights) + self.w0))))
        return sigm * (1 - sigm)

    def __gradient__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, self.weights) + self.w0))))
        return sigm - 0.05

    def __process_sigma__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, self.weights) + self.w0))))
        return 0 if sigm < 0.5 else 1


ml = MachineLearning()

class MLVisual:
    # ml = {}
    metrics_data = []

    # def __init__(self, ml: MachineLearning):
    #     self.ml = ml

    def set_metrics_plt_handler(self, epoch):
        self.metrics_data.append([
            ml.accuracy,
            ml.precision,
            ml.recall,
            ml.fScore
        ])

    def set_metrics_plt_handler_test(self, epoch):
        self.metrics_data[epoch] = [
            ml.accuracy,
            ml.precision,
            ml.recall,
            ml.fScore
        ]

    def get_metrics_data(self):
        return self.metrics_data

    def visual_metrics(self, df_type):
        metrics = self.get_metrics_data()
        epochs = [index + 1 for index in range(len(metrics))]

        # Создаем графики

        plt.plot(epochs, [metric[0] for metric in metrics], "-b", label="accuracy")
        plt.plot(epochs, [metric[1] for metric in metrics], "-r", label="precision")
        plt.plot(epochs, [metric[2] for metric in metrics], "-g", label="recall")
        plt.plot(epochs, [metric[3] for metric in metrics], "-y", label="fScore")

        # Добавляем заголовок и подписи осей

        plt.title(f"График метрик и эпох градиентный спуск 4.2 ({df_type})")
        plt.xlabel("Эпохи")
        plt.ylabel("Значение метрик")
        plt.legend(
            loc='upper center', bbox_to_anchor=(0.5, -0.05),
            fancybox=True, shadow=True, ncol=5
        )
        plt.show()

mlv = MLVisual()

# select the three columns and convert to a list of lists
df_train = df_train.values.tolist()
df_test = df_test.values.tolist()

# training train data 100 epochs
for i in range(100):
    ml.training(df_train)
    mlv.set_metrics_plt_handler(i)

# stdout metrics
print(f"train metrics: {mlv.get_metrics_data()}")
# show metrics
mlv.visual_metrics('train')

# training test data 50 epochs
for i in range(50):
    ml.training(df_test)
    mlv.set_metrics_plt_handler(i)

# stdout metrics
print(f"test metrics: {mlv.get_metrics_data()}")

# show metrics
mlv.visual_metrics('test')