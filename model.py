from __future__ import annotations
import tensorflow as tf
import math
from tensorflow.keras import layers,regularizers
from .configurations import Config
from .data import IMAGE_SHAPE,NUM_CLASSES

def  _dense_unit(x,units,dropout:float,l2:float) -> tf.Tensor:
    skip=x
    y=layers.Dense(units,use_bias=False,kernel_initializer="he_normal",kernel_regularizer=regularizers.l2(l2),)(x)
    y=layers.BatchNormalization()(y)
    y=layers.Activation("swish")(y)
    y=layers.Dropout(dropout)(y)
    if skip[-1]==units:
        y=layers.add([skip,y])

    return y

def build_model(cfg:Config):
    inputs=layers.Input(shape=IMAGE_SHAPE,name="image")
    x=layers.Flatten(name="flatten")(inputs)
    for units in Config.hidden_units:
        x=_dense_unit(units,Config.droput,Config.l2)
    outputs=layers.Dense(NUM_CLASSES,activation="softmax",dtype="float32",name="probs")(x)

    return tf.keras.Model(inputs,outputs,name="Fashion_mlp")

@tf.keras.utils.register_keras_serializable(package="Fashion_ann")
class Warmupcosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self,peak_lr:float,warmup_steps:int,total_steps:int,min_lr:float=1e-6,):
        if total_steps<warmup_steps:
            raise ValueError("Total steps must be more than warmup steps")
        self.peak_lr=float(peak_lr)
        self.warmup_steps=int(warmup_steps)
        self.total_steps=int(total_steps)
        self.min_lr=float(min_lr)

    def __call__(self,step):
        step=tf.cast(step,tf.float32)
        warm=self.peak_lr*step/float(max(1,self.warmup_steps))
        progress=(step-self.warmup_steps)/float(self.total_steps-self.warmup_steps)
        progress=tf.clip_by_value(progress,0.0,1.0)
        cosine=self.min_lr+0.5*(self.peak_lr-self.min_lr)*(1.0+tf.cos(math.pi*progress))
        return tf.where(step<self.warmup_steps,warm,cosine)

    def get_config(self):
        return{
            "peak_lr":self.peak_lr,
            "warmup_steps":self.warmup_steps,
            "total_steps":self.total_steps,
            "min_lr":self.min_lr
        }

        




