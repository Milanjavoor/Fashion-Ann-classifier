from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path
import numpy as np
import tensorflow as tf
from .data import CLASS_NAMES,IMAGE_SIZE,to_model_input

@dataclasses.dataclass(frozen=True)
class Prediction:
    label:str
    index:int
    confidence:float

def validate_images(images):
    arr=np.asarray(images)
    if arr.ndim==2:
        arr=arr[np.newaxis]
    if arr.shape[0]==0:
        raise ValueError("no images provided")
    if arr.ndim != 3 or arr.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"expected images shaped (N, 28, 28) or (28, 28), got {arr.shape}")
    if not np.issubdtype(arr.dtype,np.number):
        raise ValueError("images must be numeric got",arr.dtype)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Images contain Nan or infinite values ")
    if arr.min()<0 or arr.max()>255:
        raise ValueError("pixel values must be between[0,255]")
    return arr

class FashionClassifier:
    def __init__(self,model_path:str| Path):
        path=Path(model_path)
        if not path.exists():
            raise FileNotFoundError(path)
        self._model=tf.keras.models.load_model(path,compile=False)

    def predict(self,images,top_k:int=3)-> list[list[Prediction]]:
        if top_k<1:
            raise ValueError("top_k must be greater than or equal to one")
        arr=validate_images(images)
        probs=self._model.predict(to_model_input(arr),batch_size=256,verbose=0)
        k=min(top_k,probs.shape[1])
        order=np.argsort(-probs,axis=1)[:,:k]
        return[[Prediction(CLASS_NAMES[i],int(i),float(probs[row,i])) for i in order[row]]
                for row in range(arr.shape[0])]

def main(argv:list[str] | None=None)->int:
    p=argparse.ArgumentParser(description="Classify Fashion MNIST images from a .npy file")
    p.add_argument("model",type=Path)
    p.add_argument("images",type=Path,help="(N,28,28) ARRAY")
    p.add_argument("--top-k",type=int,default=3)
    a=p.parse_args(argv)

    clf=FashionClassifier(a.model)
    for i,preds in enumerate(clf.predict(np.load(a.images),top_k=a.top_k)):
        formatted=", ".join(f"{pr.label} ({pr.confidence:.1%})" for pr in preds)
        print(f"[{i}]{formatted}")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
