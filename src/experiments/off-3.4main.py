import math
import numpy as np

class Ml:
    def __init__(self):
        self.w1 = 1
        self.w2 = 1
        self.error = -2

        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

        self.beta = 0
        self.f_score = 0
        self.accuracy = 0
        self.recall = 0
        self.precision = 0

    def error_bias(self, error, attribute, norm=0.01):
        return error * norm * attribute

    def compare(self, res, etalon):
        return etalon - res

    def set_metrics(self, res, etalon):
        if res == 0:
            if etalon == 0:
                self.tn += 1
            else:
                self.fn += 1
        elif res == 1:
            if etalon == 0:
                self.fp += 1
            else:
                self.tp += 1

    def calculate_complex_metrics(self):
        denominator = self.tp + self.tn + self.fp + self.fn
        self.accuracy = (self.tp + self.tn) / denominator if denominator != 0 else 0
        self.precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) != 0 else 0
        self.recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) != 0 else 0
        divisor = pow(1 + self.beta, 2) * self.tp + pow(self.beta, 2) * self.fn + self.fp
        self.f_score = (pow(1 + self.beta, 2) * self.tp) / divisor if divisor != 0 else 0

    def drop_metrics(self):
        self.tp = 0
        self.tn = 0
        self.fp = 0
        self.fn = 0

    def training(self, arrays):
        self.drop_metrics()
        for array in arrays:
            a = (array[0], array[1])
            etalon = array[2]
            temp = self.__process_sigma__(a)
            self.set_metrics(temp, etalon)
            self.error = self.compare(temp, etalon)
            if self.error != 0:
                self.w1 += self.error_bias(self.error, a[0])
                self.w2 += self.error_bias(self.error, a[1])

        self.calculate_complex_metrics()

    def logger(self):
        print(
            f"Accuracy: {self.accuracy}, Precision: {self.precision}, Recall: {self.recall}, F-Score: {self.f_score}"
        )

    # Было
    def linear(self, a):
        return 0 if np.dot(a, [self.w1, self.w2]) < 0 else 1

    # Стало
    def __process_sigma__(self, a):
        return 0 if (1 / (1 + math.exp(-(np.dot(a, [self.w1, self.w2]))))) < 0.5 else 1


ml = Ml()

data = [[-5, 30, 0],
            [-4.3, 15, 0],
            [9, 3, 1],
            [11, 3.3, 1],
            [-3, 3, 0],
            [12, 4, 1],
            [13, 5, 1],
            [14, 5.9, 1],
            [-1, 1, 0],
            [12.2, 4.4, 1]]

for i in range(100):
    ml.training(data)
    ml.logger()