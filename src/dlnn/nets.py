"""Small Keras networks for forecast correction. TensorFlow is imported only when these functions run,
so the rest of the package works without it (install with `pip install -e ".[dl]"`)."""
import os

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')   # hide TensorFlow's C++ start-up chatter


def set_seed(seed=0):
    import keras
    import tensorflow as tf
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def build_mlp(X_train, units=64, layers=2, dropout=0.1, l2=1e-4, loss='mse', learning_rate=1e-3):
    """MLP that predicts one number (the rain residual). The first layer standardises the inputs with
    statistics from X_train only (training-only scaling travels with the model)."""
    import keras
    norm = keras.layers.Normalization()
    norm.adapt(np.asarray(X_train, 'float32'))
    model = keras.Sequential([keras.Input(shape=(X_train.shape[1],)), norm])
    for _ in range(layers):
        model.add(keras.layers.Dense(units, activation='relu', kernel_regularizer=keras.regularizers.l2(l2)))
        if dropout:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss=keras.losses.Huber(delta=5.0) if loss == 'huber' else 'mse')
    return model


def fit_early_stopping(model, X_train, y_train, X_val, y_val, max_epochs=300, patience=15, batch_size=512):
    """Train until the validation loss stops improving; keep the best weights. Returns the best epoch."""
    import keras
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)
    hist = model.fit(np.asarray(X_train, 'float32'), np.asarray(y_train, 'float32'),
                     validation_data=(np.asarray(X_val, 'float32'), np.asarray(y_val, 'float32')),
                     epochs=max_epochs, batch_size=batch_size, callbacks=[stop], verbose=0)
    return int(np.argmin(hist.history['val_loss']) + 1)


def predict(model, X):
    """Inference without dropout. A direct call avoids rebuilding a predict function for every model."""
    return model(np.asarray(X, 'float32'), training=False).numpy().ravel()
