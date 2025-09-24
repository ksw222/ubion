from sklearn.datasets import load_breast_cancer
breast_cancer = load_breast_cancer()
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

x = breast_cancer.data
y = breast_cancer.target

model = Sequential()
model.add(Dense(64, input_dim=30, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model.fit(x, y, batch_size=10, epochs=10)

print(model.summary)