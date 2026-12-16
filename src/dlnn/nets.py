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


def make_loss(loss='mse', huber_delta=5.0, quantile=0.5):
    """'mse', 'huber' (delta in mm/day; 5 is the project's fixed choice) or 'quantile' (pinball loss at `quantile`;
    0.5 targets the median, like MAE)."""
    import keras
    if loss == 'huber':
        return keras.losses.Huber(delta=huber_delta)
    if loss == 'quantile':
        def pinball(y, p):
            e = y - keras.ops.reshape(p, keras.ops.shape(y))
            return keras.ops.mean(keras.ops.maximum(quantile * e, (quantile - 1) * e))
        return pinball
    return 'mse'


def build_mlp(X_train, units=64, layers=2, dropout=0.1, l2=1e-4, loss='mse', learning_rate=1e-3, huber_delta=5.0, quantile=0.5):
    """MLP that predicts one number (the rain residual). The first layer standardises the inputs with
    statistics from X_train only (training-only scaling travels with the model). layers=0 gives a linear model."""
    import keras
    norm = keras.layers.Normalization()
    norm.adapt(np.asarray(X_train, 'float32'))
    model = keras.Sequential([keras.Input(shape=(X_train.shape[1],)), norm])
    for _ in range(layers):
        model.add(keras.layers.Dense(units, activation='relu', kernel_regularizer=keras.regularizers.l2(l2)))
        if dropout:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=make_loss(loss, huber_delta, quantile))
    return model


def _f32(X):
    """float32 array, or a list of them for models with several inputs."""
    return [np.asarray(x, 'float32') for x in X] if isinstance(X, (list, tuple)) else np.asarray(X, 'float32')


def build_rnn(seq_train, static_train, units=32, dense=32, dropout=0.2, l2=1e-4, loss='huber', learning_rate=1e-3,
              huber_delta=5.0):
    """SimpleRNN over the revision sequence (runs from 7 days ahead down to lead k, one step per run),
    joined with static inputs, predicting one number (the rain residual).

    seq_train: (rows, steps, features); static_train: (rows, features). Both are standardised inside the
    model with training-only statistics, like build_mlp."""
    import keras
    seq_train, static_train = _f32(seq_train), _f32(static_train)
    seq_in = keras.Input(shape=seq_train.shape[1:], name='runs')
    static_in = keras.Input(shape=static_train.shape[1:], name='static')
    seq_norm = keras.layers.Normalization(axis=-1)
    seq_norm.adapt(seq_train.reshape(-1, seq_train.shape[-1]))
    static_norm = keras.layers.Normalization()
    static_norm.adapt(static_train)
    reg = keras.regularizers.l2(l2)
    h = keras.layers.SimpleRNN(units, kernel_regularizer=reg, recurrent_regularizer=reg)(seq_norm(seq_in))
    h = keras.layers.Concatenate()([h, static_norm(static_in)])
    if dropout:
        h = keras.layers.Dropout(dropout)(h)
    if dense:
        h = keras.layers.Dense(dense, activation='relu', kernel_regularizer=reg)(h)
        if dropout:
            h = keras.layers.Dropout(dropout)(h)
    model = keras.Model([seq_in, static_in], keras.layers.Dense(1)(h))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=make_loss(loss, huber_delta))
    return model


def fit_early_stopping(model, X_train, y_train, X_val, y_val, max_epochs=300, patience=15, batch_size=512, return_history=False,
                       extra_callbacks=()):
    """Train until the validation loss stops improving; keep the best weights. Returns the best epoch, or
    (best epoch, {'loss': [...], 'val_loss': [...]}) with return_history=True (for learning curves).
    X may be one array or a list of arrays (one per model input). extra_callbacks: more Keras callbacks,
    e.g. ReduceLROnPlateau (pass new instances for every model: callbacks keep state)."""
    import keras
    stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)
    hist = model.fit(_f32(X_train), np.asarray(y_train, 'float32'),
                     validation_data=(_f32(X_val), np.asarray(y_val, 'float32')),
                     epochs=max_epochs, batch_size=batch_size, callbacks=[stop, *extra_callbacks], verbose=0)
    best = int(np.argmin(hist.history['val_loss']) + 1)
    return (best, {k: hist.history[k] for k in ('loss', 'val_loss')}) if return_history else best


def predict(model, X):
    """Inference without dropout. A direct call avoids rebuilding a predict function for every model."""
    return model(_f32(X), training=False).numpy().ravel()


def measure_efficiency(build, X_train, y_train, X_val, y_val, X_infer, seed=0, repeats=5):
    """Cost of one model: trainable parameters, training time with early stopping (seconds), best epoch and
    inference time per 1,000 rows (median of `repeats` timed calls, after one warm-up). `build` is a function
    of no arguments returning a compiled Keras model; X may be one array or a list (multi-input models), so a
    GRU or LSTM built like build_rnn can be measured the same way."""
    import time
    set_seed(seed)
    model = build()
    start = time.perf_counter()
    best = fit_early_stopping(model, X_train, y_train, X_val, y_val)
    train_s = time.perf_counter() - start
    rows = len(X_infer[0]) if isinstance(X_infer, (list, tuple)) else len(X_infer)
    predict(model, X_infer)                          # warm-up: the first call traces the graph
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        predict(model, X_infer)
        times.append(time.perf_counter() - start)
    params = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return {'trainable parameters': params, 'training time (s)': train_s, 'best epoch': best,
            'inference per 1,000 rows (ms)': 1000 * float(np.median(times)) / rows * 1000}


QUANTILES = tuple(np.round(np.arange(1, 20) / 20, 2))     # 0.05, 0.10, ..., 0.95


def multi_pinball(quantiles=QUANTILES):
    """Mean pinball loss over several quantiles. Twice this, averaged over evenly spaced levels, approximates the CRPS."""
    import keras
    tau = np.asarray(quantiles, 'float32')[None, :]

    def loss(y, q):
        e = keras.ops.reshape(y, (-1, 1)) - q
        return keras.ops.mean(keras.ops.maximum(tau * e, (tau - 1) * e))
    return loss


def build_quantile_mlp(X_train, quantiles=QUANTILES, units=32, layers=2, dropout=0.2, l2=1e-4, learning_rate=1e-3):
    """MLP with one output per quantile level. Outputs cannot cross: the lowest quantile is a free output and each
    higher one adds a non-negative (softplus) step. Inputs are standardised with training-only statistics."""
    import keras
    norm = keras.layers.Normalization()
    norm.adapt(np.asarray(X_train, 'float32'))
    inp = keras.Input(shape=(X_train.shape[1],))
    h = norm(inp)
    for _ in range(layers):
        h = keras.layers.Dense(units, activation='relu', kernel_regularizer=keras.regularizers.l2(l2))(h)
        if dropout:
            h = keras.layers.Dropout(dropout)(h)
    base = keras.layers.Dense(1)(h)
    steps = keras.layers.Dense(len(quantiles) - 1, activation='softplus')(h)
    out = keras.layers.Concatenate()([base, base + keras.ops.cumsum(steps, axis=1)])
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss=multi_pinball(quantiles))
    return model


def predict_quantiles(model, X):
    """(rows, quantile levels) array, inference without dropout."""
    return np.asarray(model(_f32(X), training=False))


def exceedance_probability(q, threshold, quantiles=QUANTILES):
    """P(Y >= threshold) for a non-negative Y from predicted quantiles (rows x levels), reading an interpolated CDF:
    linear between the quantiles, linear from 0 at 0 mm up to the lowest quantile, and above the highest quantile an
    exponential tail through the top two (so P can fall below 1 - the top level instead of jumping to 0)."""
    q = np.maximum.accumulate(np.asarray(q, float), axis=1)
    tau, t = np.asarray(quantiles, float), float(threshold)
    n = (q < t).sum(axis=1)                         # quantiles strictly below the threshold
    rows = np.arange(len(q))
    above, below = np.minimum(n, len(tau) - 1), np.maximum(n - 1, 0)
    hi, lo = q[rows, above], q[rows, below]
    with np.errstate(divide='ignore', invalid='ignore'):
        cdf = np.where(n == 0, tau[0] * np.minimum(t / np.where(q[:, 0] > 0, q[:, 0], np.inf), 1.0),
                       tau[below] + (tau[above] - tau[below]) * (t - lo) / (hi - lo))
        scale = np.maximum(q[:, -1] - q[:, -2], 0.1)      # mm over which the tail falls by (1 - tau[-1]) / (1 - tau[-2])
        tail = (1 - tau[-1]) * ((1 - tau[-1]) / (1 - tau[-2])) ** ((t - q[:, -1]) / scale)
    return np.where(n == len(tau), tail, 1 - cdf)
