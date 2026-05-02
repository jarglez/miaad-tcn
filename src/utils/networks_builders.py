from tensorflow.keras.models import Model, Sequential
from keras.optimizers import Adam
from tensorflow.keras.layers import (
    Dense,
    LSTM,
    GRU,
    SimpleRNN,
    Conv1D,
    MaxPooling1D,
    Flatten,
    Input,
    RepeatVector,
    Dropout
)
from tcn import TCN


def buildRNN(input_shape):
    model = Sequential(
        [SimpleRNN(64, activation="tanh", input_shape=input_shape), Dense(1)]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def buildLSTM(input_shape):
    model = Sequential([LSTM(64, input_shape=input_shape), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    return model


def buildGRU(input_shape):
    model = Sequential([GRU(64, input_shape=input_shape), Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    return model


def buildSeq2Seq(input_shape):
    encoder_inputs = Input(shape=input_shape)
    encoder = LSTM(64, return_state=True)
    encoder_outputs, state_h, state_c = encoder(encoder_inputs)

    decoder_inputs = RepeatVector(1)(encoder_outputs)
    decoder = LSTM(64)(decoder_inputs)

    outputs = Dense(1)(decoder)

    model = Model(encoder_inputs, outputs)
    model.compile(optimizer="adam", loss="mse")
    return model


def buildCNN1D(input_shape):
    model = Sequential(
        [
            Conv1D(64, 3, activation="relu", input_shape=input_shape),
            MaxPooling1D(2),
            Flatten(),
            Dense(50, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


# Original 
# 
#    model = Sequential([
#        TCN(64, input_shape=input_shape),
#        Dense(1)
#    ])
#    model.compile(optimizer='adam', loss='mse')
# Se ajustaron parmetros de la red TCN, se agregó capa densa y dropouts.
# También se agregó métrica para monitoreo
#
def buildTCN(input_shape):
    model = Sequential(
        [
            TCN(
                nb_filters=64,
                kernel_size=3,
                dilations=[1, 2, 4, 8],
                dropout_rate=0.15,
                return_sequences=False,
                input_shape=input_shape,
            ),
            Dense(32, activation="relu"),
            Dropout(0.1),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model
