import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import Sequential
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense,Dropout

from sklearn.datasets import load_diabetes
data=load_diabetes()
x=data.data.astype(float)
y=data.target

x_train,y_train,x_test,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


print(x_train[:3])

model=Sequential()
model.add(Dense(128,activation="relu"))
model.add(Dense(64,activation="relu"))
model.add(Dense(10,activation="sigmoid"))


model.add(Dropout(0.1))


model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss=tf.keras.losses.MeanSquaredError,
              metrics=[tf.keras.metrics.Accuracy,tf.keras.metrics.Precision])


model.fit(x_train,y_train,
          epochs=50,batch_size=2,steps_per_epoch=200
          ,verbose=2,validation_steps=50,validation_split=0.2)


model.evaluate(x_test,y_test)




