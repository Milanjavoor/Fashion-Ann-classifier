from __future__ import annotations
import tensorflow as tf
import logging
import sys
import time
from pathlib import Path
from . import data
from .configurations import Config, parse_ags
from.model import build_model, Warmupcosine
from .evaluate import evaluate_model

logger=logging.getLogger("fashionann.train")

def _configure_runtime(cfg:Config)->None:
    tf.keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()
    if cfg.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

def _callbacks(out:Path,cfg:Config)  -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(filepath=(out/"best.keras"),monitor="val_loss",save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=cfg.patience,restore_best_weights=True),
        tf.keras.callbacks.CSVLogger(str(out/"history.csv")),
        tf.keras.callbacks.TensorBoard(log_dir=str(out/"tb"))
    ]

def run(cfg:Config,splits:tuple[data.split,data.split,data.split] | None=None)->dict:
    out=Path(cfg.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(cfg.to_json())
    _configure_runtime(cfg)
    if splits is None:
        splits=data.load_fashion_mnist(cfg.val_frac,cfg.seed)
    train_split,val_split,test_split=splits
    steps_per_epoch=max(1,len(train_split[0])//cfg.batch_size)
    schedule=Warmupcosine(peak_lr=cfg.peak_lr,warmup_steps=steps_per_epoch*cfg.warmup_epochs,
                          total_steps=steps_per_epoch*cfg.epochs,
                          min_lr=cfg.min_lr)
    train_ds=data.make_dataset(train_split,cfg.batch_size,training=True
                               ,augment=cfg.argument,seed=cfg.seed)
    val_ds=data.make_dataset(val_split,cfg.batch_size,training=False)

    net=build_model(cfg)
    net.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=schedule,weight_decay=cfg.weight_decay,clipnorm=1.0),loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing)
                ,metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")])
    net.summary(print_fn=logger.info)

    start=time.time()
    history=net.fit(train_ds,epochs=cfg.epochs,validation_data=val_ds,verbose=2,callbacks=_callbacks(out,cfg))
    net.save(out/"model.keras")(out/"model.tflite").write_bytes(
        tf.lite.TFLiteConverter.from_keras_model(net).convert()
    )
    test_metrics=evaluate_model(net,*test_split,out)
    summary={
        "Best_val_loss":min(history.history["val_loss"]),
        "Best_val_accuracy":max(history.history["val_accuracy"]),
        "epochs_run":len(history.history["loss"]),
        "Test_accuracy":test_metrics["accuracy"],
        "test_macro_f1":test_metrics["macro_f1"],
        "test_ece":test_metrics["expected_calibration_error"]

    }
    (out/"summary.json").write_text(__import__("json").dumps(summary,indent=2))
    logger.info("Summary:%s",summary)
    return summary


def main(argv:list[str] | None=None)->int:
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg=parse_ags(argv)
    run(cfg)
    return 0

if __name__=="__main__":
    sys.exit(main())






    
    

    