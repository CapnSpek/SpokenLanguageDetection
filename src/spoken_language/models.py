"""Deep learning architectures for Spoken Language Identification (ResTDNN, 2D CNN, LSTM)."""

from __future__ import annotations

_CUSTOM_LAYERS_CACHE = None


def register_custom_layers():
    """Register custom Keras layers so ``load_model()`` works cleanly across processes."""
    import tensorflow as tf
    from keras.saving import register_keras_serializable
    from tensorflow.keras.layers import Layer

    global _CUSTOM_LAYERS_CACHE
    if _CUSTOM_LAYERS_CACHE is not None:
        return _CUSTOM_LAYERS_CACHE

    @register_keras_serializable(package="spoken_language")
    class SpecAugment1D(Layer):
        """Training-time random time and feature masking for 1D speech sequences."""

        def __init__(self, time_mask: int = 25, feat_mask: int = 6, **kwargs):
            super().__init__(**kwargs)
            self.time_mask = int(time_mask)
            self.feat_mask = int(feat_mask)

        def call(self, inputs, training=None):
            if not training:
                return inputs
            shape = tf.shape(inputs)
            t_len, f_len = shape[1], shape[2]

            t = tf.random.uniform([], 0, tf.maximum(1, tf.minimum(self.time_mask, t_len)), dtype=tf.int32)
            t0 = tf.random.uniform([], 0, tf.maximum(1, t_len - t), dtype=tf.int32)
            t_mask = tf.cast((tf.range(t_len) < t0) | (tf.range(t_len) >= t0 + t), inputs.dtype)
            x = inputs * tf.reshape(t_mask, [1, t_len, 1])

            f = tf.random.uniform([], 0, tf.maximum(1, tf.minimum(self.feat_mask, f_len)), dtype=tf.int32)
            f0 = tf.random.uniform([], 0, tf.maximum(1, f_len - f), dtype=tf.int32)
            f_mask = tf.cast((tf.range(f_len) < f0) | (tf.range(f_len) >= f0 + f), inputs.dtype)
            return x * tf.reshape(f_mask, [1, 1, f_len])

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"time_mask": self.time_mask, "feat_mask": self.feat_mask})
            return cfg

    @register_keras_serializable(package="spoken_language")
    class StatsPool1D(Layer):
        """X-vector style temporal statistics pooling (concatenated mean + std over time)."""

        def call(self, inputs):
            mean = tf.reduce_mean(inputs, axis=1)
            var = tf.reduce_mean(tf.square(inputs - tf.expand_dims(mean, 1)), axis=1)
            std = tf.sqrt(var + 1e-6)
            return tf.concat([mean, std], axis=-1)

    _CUSTOM_LAYERS_CACHE = (SpecAugment1D, StatsPool1D)
    return _CUSTOM_LAYERS_CACHE


def get_tdnn_model(input_shape: tuple[int, int], num_classes: int):
    """Build and compile the Residual Dilated TDNN spoken language classifier."""
    import tensorflow as tf
    from tensorflow.keras import Input, Model, regularizers
    from tensorflow.keras.layers import (
        Add,
        BatchNormalization,
        Conv1D,
        Dense,
        Dropout,
        GaussianNoise,
        MaxPool1D,
        ReLU,
        SpatialDropout1D,
    )

    SpecAugment1D, StatsPool1D = register_custom_layers()
    reg = regularizers.l2(3e-4)

    inp = Input(shape=input_shape)
    x = GaussianNoise(0.05)(inp)
    x = SpecAugment1D(
        time_mask=min(25, max(2, input_shape[0] // 8)),
        feat_mask=min(6, max(1, input_shape[1] // 10)),
    )(x)

    x = Conv1D(128, 5, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    # Residual multi-scale dilated TDNN block
    res = x
    x = Conv1D(128, 3, dilation_rate=2, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = SpatialDropout1D(0.15)(x)
    x = Conv1D(128, 3, dilation_rate=3, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = Add()([x, res])
    x = ReLU()(x)
    x = MaxPool1D(2)(x)

    x = Conv1D(192, 3, dilation_rate=2, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = SpatialDropout1D(0.15)(x)

    x = Conv1D(256, 1, padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = StatsPool1D()(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inp, out, name="spoken_language_tdnn")
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def get_conv_model(input_shape: tuple[int, int, int], num_classes: int):
    """Build and compile the 2D CNN spoken language classifier."""
    from tensorflow.keras import Input
    from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=input_shape),
            Conv2D(16, (3, 3), activation="relu", strides=(1, 1), padding="same"),
            Conv2D(32, (3, 3), activation="relu", strides=(1, 1), padding="same"),
            MaxPool2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu", strides=(1, 1), padding="same"),
            Conv2D(128, (3, 3), activation="relu", strides=(1, 1), padding="same"),
            MaxPool2D((2, 2)),
            Dropout(0.5),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dense(num_classes, activation="softmax"),
        ],
        name="spoken_language_cnn",
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def get_recurrent_model(input_shape: tuple[int, int], num_classes: int):
    """Build and compile the LSTM recurrent spoken language classifier."""
    from tensorflow.keras import Input
    from tensorflow.keras.layers import Dense, Dropout, Flatten, LSTM, TimeDistributed
    from tensorflow.keras.models import Sequential

    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(128, return_sequences=True),
            LSTM(128, return_sequences=True),
            Dropout(0.5),
            TimeDistributed(Dense(64, activation="relu")),
            TimeDistributed(Dense(32, activation="relu")),
            TimeDistributed(Dense(16, activation="relu")),
            Flatten(),
            Dense(num_classes, activation="softmax"),
        ],
        name="spoken_language_rnn",
    )
    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model
