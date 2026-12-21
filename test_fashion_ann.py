import numpy as np
import pytest_
import tensorflow as tf
from ANN-Fashionclassifier import data,model as model_lib
from .configurations import Config
from .evaluate import expected_calibration_error
from predict import validate_images
from .training import run

def _fake_split()