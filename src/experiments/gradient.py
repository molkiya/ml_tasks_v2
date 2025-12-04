import pandas as pd
import random
import math
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

metrics = []

# rebase to csv
df = pd.read_csv('../data/data.csv')
#pd.set_option('display.max_columns', None)
#print(df.head(10))
#print(df.describe().transpose())

df_columns = df
df_columns = df_columns.iloc[:, 1:]

# Уменьшить "разброс" между значениями колонок
for column in df_columns:
    max_index = df_columns[column].idxmax()
    max_value = df_columns.loc[max_index, column]
    print(f"Column: {column}, Index: {max_index}, Value: {max_value}")
    df_columns[column] = df_columns[column] / max_value

df_columns = df_columns.assign(S=df['S'])
df_columns['S'] = df_columns['S'].replace({2: 1, 3: 1})

# Промежуточное сохранение обновленных данных
# df_columns.to_csv('flattered_data.csv')

# Split the DataFrame into training and testing sets (50/50)
df_train, df_test = train_test_split(df_columns, test_size=0.5, random_state=65)

class MachineLearning:
    random.seed(321)
    w = []
    for i in range(df_columns.shape[1]):
        w.append(round(random.uniform(0, 1), 5))
    #w1 = round(random.uniform(0, 1), 5)
    #w2 = round(random.uniform(0, 1), 5)
    #w0 = round(random.uniform(0, 1), 5)
    #print(w)
    #print(len(w))
    error = -2
    tp = 0
    tn = 0
    fp = 0
    fn = 0
    beta = 0

    fScore = 0
    accuracy = 0
    recall = 0
    precision = 0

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

    def __drop__metrics__(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def training(self, arrays):
        self.__drop__metrics__()
        for array in arrays:
            a = (array[0], array[1], array[2], array[3], array[4], array[5], array[6], array[7], array[8], array[9],
                 array[10], array[11], array[12], array[13], array[14], array[15], array[16], array[17], array[18],
                 array[19], array[20],  array[21], array[22], array[23], array[24], array[25], array[26], array[27])
            etalon = array[28]
            temp = self.__process_sigma__(a)
            self.__set_metrics__(temp, etalon)
            self.error = self.__compare__(temp, etalon)
            temp1 = self.__vidroy_hoff__(a)
            if self.error != 0:
                self.w[0] -= self.__gradient__(a) * 0.01
                for i in range(1, len(self.w)):
                    self.w[i] -= self.__error_bias__(self.__gradient__(a), a[i-1], temp1)
                #self.w1 += self.__error_bias__(self.error, a[0])
                #self.w2 += self.__error_bias__(self.error, a[1])

        self.__calculate_complex_metrics__()

    def test(self, arrays):
        self.__drop__metrics__()
        for array in arrays:
            a = (array[0], array[1], array[2], array[3], array[4], array[5], array[6], array[7], array[8], array[9],
                 array[10], array[11], array[12], array[13], array[14], array[15], array[16], array[17], array[18],
                 array[19], array[20],  array[21], array[22], array[23], array[24], array[25], array[26], array[27])
            etalon = array[28]
            temp = self.__process_sigma__(a)
            self.__set_metrics__(temp, etalon)

        self.__calculate_complex_metrics__()

    def __vidroy_hoff__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, [self.w[1], self.w[2], self.w[3], self.w[4], self.w[5], self.w[6],
                                               self.w[7], self.w[8], self.w[9], self.w[10], self.w[11], self.w[12],
                                               self.w[13], self.w[14], self.w[15], self.w[16], self.w[17], self.w[18],
                                               self.w[19], self.w[20], self.w[21], self.w[22], self.w[23],
                                               self.w[24], self.w[25], self.w[26], self.w[27], self.w[28]])
                                    + self.w[0]))))
        return sigm * (1 - sigm)

    def __gradient__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, [self.w[1], self.w[2], self.w[3], self.w[4], self.w[5], self.w[6],
                                               self.w[7], self.w[8], self.w[9], self.w[10], self.w[11], self.w[12],
                                               self.w[13], self.w[14], self.w[15], self.w[16], self.w[17], self.w[18],
                                               self.w[19], self.w[20], self.w[21], self.w[22], self.w[23],
                                               self.w[24], self.w[25], self.w[26], self.w[27], self.w[28]])
                                    + self.w[0]))))
        return sigm - 0.05

    def __process_sigma__(self, a):
        sigm = (1 / (1 + math.exp(-(np.dot(a, [self.w[1], self.w[2], self.w[3], self.w[4], self.w[5], self.w[6],
                                                    self.w[7], self.w[8], self.w[9], self.w[10], self.w[11], self.w[12],
                                                    self.w[13], self.w[14], self.w[15], self.w[16], self.w[17], self.w[18],
                                                    self.w[19], self.w[20], self.w[21], self.w[22], self.w[23],
                                                    self.w[24], self.w[25], self.w[26], self.w[27], self.w[28]])
                                         + self.w[0])))) - 0.1
        return 0 if sigm < 0.5 else 1

    # Вернуть в первых лабах
    # def __process__(self, a):
    #     return 0 if np.dot(a, [self.w1, self.w2]) < 0 else 1

    # def reset(self):
    #     self.w1 = 1
    #     self.w2 = 1
    #     self.error = -2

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
        # Отображаем график
        plt.show()

mlv = MLVisual()

# Select the three columns and convert to a list of lists
df_train = df_train.values.tolist()
df_test = df_test.values.tolist()

for i in range(10):
    # Найти максимум
    # df.max().max()
    ml.training(df_train)
    mlv.set_metrics_plt_handler(i)

mlv.visual_metrics('train')
# ml.training(df_test)

for i in range(10):
    # Найти максимум
    # df.max().max()
    ml.test(df_test)
    mlv.set_metrics_plt_handler_test(i)
#ml.test(df_test)
#mlv.set_metrics_plt_handler(10)
mlv.visual_metrics('test')