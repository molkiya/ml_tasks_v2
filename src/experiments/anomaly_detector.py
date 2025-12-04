from keras.layers import Input, Dense
from sklearn.model_selection import train_test_split
from keras.models import Model
from keras.layers import Dense, BatchNormalization
from keras import Sequential
from keras.metrics import Accuracy, Recall, Precision, F1Score, AUC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# '==============================================================='

data = pd.read_csv('../data/NF-UQ-NIDS-v2.csv', nrows=100000)
columns_to_drop = ['IPV4_SRC_ADDR', 'IPV4_DST_ADDR', 'Attack', 'Dataset']
data = data.drop(columns=columns_to_drop)
non_numeric_columns = data.columns.tolist()

for column in non_numeric_columns:
    data[column] = data[column].astype(float) / data[column].max()

y = data.iloc[:, -1]
X = data.drop(columns=[data.columns[-1]])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=1, shuffle=True)

'==============================================================='

class AnomalyDetector(Model):
  def __init__(self):
    super(AnomalyDetector, self).__init__()
    self.encoder = Sequential([
      Dense(42, activation="relu"),
      Dense(8, activation="relu")
    ])
    self.decoder = Sequential([
      Dense(42, activation="relu"),
    ])

  def call(self, x):
    encoded = self.encoder(x)
    decoded = self.decoder(encoded)
    return decoded

autoencoder = AnomalyDetector()
autoencoder.compile(optimizer='adam', loss='mae', metrics=['accuracy'])
hist = autoencoder.fit(X_train, y_train, epochs=25, batch_size=16, validation_split=0.15)

# Компилируем модель

# x_inp = Input(shape=(42,))
# x = Dense(64, activation='relu')(x_inp)
# batch = BatchNormalization()(x)
# x_output = Dense(1, activation='sigmoid')(batch)
# model = Model(inputs=x_inp, outputs=x_output, name='M1023')
# model.compile(optimizer='adam',
#               loss='binary_crossentropy',
#               metrics=['accuracy'])
# model.summary()

'==============================================================='

# hist = model.fit(X_train, y_train, epochs=25, batch_size=16, validation_split=0.15)

figure, axis = plt.subplots(2, 1)
axis[0].plot(hist.epoch, hist.history['accuracy'])
axis[0].plot(hist.epoch, hist.history['val_accuracy'])
axis[0].set_title("accuracy и val_accuracy")
handles, labels = axis[0].get_legend_handles_labels()
axis[0].legend(['accuracy', 'val_accuracy'])
axis[1].plot(hist.epoch, hist.history['loss'])
axis[1].plot(hist.epoch, hist.history['val_loss'])
axis[1].set_title("loss и val_loss")
axis[1].legend(['loss', 'val_loss'])
plt.show()

'==============================================================='

test_output = model.predict(X_test)
test_output_round = np.round(test_output, 0)

# test_output = autoencoder.predict(X_test)
# test_output_round = np.round(test_output, 0)

'==============================================================='

print("accuracy_score:", np.round(accuracy_score(y_test, test_output_round, ), 3))
for target in [None, 'micro', 'macro', 'weighted']:
    print("precision_score:", np.round(precision_score(y_test, test_output_round, average=target), 3))
    print("recall_score:", np.round(recall_score(y_test, test_output_round, average=target), 3))
    print("f1_score:", np.round(f1_score(y_test, test_output_round, average=target), 3))
    print("roc_auc_score_ovo_micro:", np.round(roc_auc_score(y_test, test_output_round, average=target), 3))