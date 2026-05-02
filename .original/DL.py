import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Dense, LSTM, GRU, SimpleRNN, Conv1D, MaxPooling1D,
    Flatten, Input, RepeatVector, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping
from tcn import TCN



def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size, -1])   # última columna = target
    return np.array(X), np.array(y)



def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100


def smape(y_true, y_pred):
    return 100 * np.mean(
        2 * np.abs(y_pred - y_true) /
        (np.abs(y_true) + np.abs(y_pred) + 1e-8)
    )



def buildRNN(input_shape):
    model = Sequential([
        SimpleRNN(64, activation='tanh', input_shape=input_shape),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def buildLSTM(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def buildGRU(input_shape):
    model = Sequential([
        GRU(64, input_shape=input_shape),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def buildSeq2Seq(input_shape):
    encoder_inputs = Input(shape=input_shape)
    encoder = LSTM(64, return_state=True)
    encoder_outputs, state_h, state_c = encoder(encoder_inputs)

    decoder_inputs = RepeatVector(1)(encoder_outputs)
    decoder = LSTM(64)(decoder_inputs)

    outputs = Dense(1)(decoder)

    model = Model(encoder_inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model


def buildCNN1D(input_shape):
    model = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=input_shape),
        MaxPooling1D(2),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def buildTCN(input_shape):
    model = Sequential([
        TCN(64, input_shape=input_shape),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model



def plot_all_models(y_true, predictions_dict, N=200):
    plt.figure(figsize=(14, 6))

    plt.plot(y_true[-N:], label="Real", linewidth=3, color='black')

    for name, preds in predictions_dict.items():
        plt.plot(preds[-N:], label=name, alpha=0.8)

    plt.title(f"Comparación de modelos (últimos {N} puntos)")
    plt.legend()
    plt.grid()
    plt.show()



def inverse_transform_target(scaler, values_scaled, n_features):
    temp = np.zeros((len(values_scaled), n_features))
    temp[:, -1] = values_scaled.reshape(-1)
    temp_inv = scaler.inverse_transform(temp)
    return temp_inv[:, -1]



def evaluate_and_plot(
    models,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    scaler, df,
    epochs, batch, plot_points
):
    results = {}
    predictions_all = {}

    for name, model in models.items():
        print(f"Entrenando {name}...")

        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch,
            verbose=1,
            callbacks=[early_stop]
        )

        preds = model.predict(X_test, verbose=0)

        # Inversa del target real
        y_test_inv = inverse_transform_target(
            scaler, y_test, df.shape[1]
        )

        # Inversa de predicciones
        preds_inv = inverse_transform_target(
            scaler, preds.reshape(-1), df.shape[1]
        )

        predictions_all[name] = preds_inv

        results[name] = {
            "MAE": mae(y_test_inv, preds_inv),
            "MSE": mse(y_test_inv, preds_inv),
            "RMSE": rmse(y_test_inv, preds_inv),
            "MAPE": mape(y_test_inv, preds_inv),
            "sMAPE": smape(y_test_inv, preds_inv),
        }

        # Gráfica individual
        plt.figure(figsize=(12, 5))
        plt.plot(y_test_inv[-plot_points:], label="Real")
        plt.plot(preds_inv[-plot_points:], label="Predicción")
        plt.title(
            name + " - Últimos " + str(plot_points) +
            " puntos - Épocas " + str(epochs)
        )
        plt.legend()
        plt.grid()
        fig = plt.gcf()
        fig.savefig(
            name + " - Últimos " + str(plot_points) +
            " puntos - Epocas " + str(epochs) + ".jpeg",
            bbox_inches='tight'
        )
        #plt.show()

    return results, y_test_inv, predictions_all



if __name__ == "__main__":
    # Parámetros
    DATA_PATH = "hour.csv"
    FEATURES = ['temp', 'atemp', 'hum', 'windspeed', 'cnt']

    WINDOW_SIZE = 24

    TRAIN_SIZE = 0.70
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15

    EPOCHS = 1
    BATCH_SIZE = 32
    PLOT_POINTS = 100

    # Lectura del csv
    df = pd.read_csv(DATA_PATH)
    df = df[FEATURES]
    print(df.head())

    # Escalado
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df)

    # Gráfica de la serie original
    plt.figure(figsize=(12, 5))
    plt.plot(df['cnt'])
    plt.title("Serie original (cnt)")
    #plt.show()

    # Creación de secuencias
    X, y = create_sequences(data_scaled, WINDOW_SIZE)


    n = len(X)
    train_end = int(n * TRAIN_SIZE)
    val_end = int(n * (TRAIN_SIZE + VAL_SIZE))

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    print("Shapes:")
    print("X_train:", X_train.shape, "y_train:", y_train.shape)
    print("X_val:", X_val.shape, "y_val:", y_val.shape)
    print("X_test:", X_test.shape, "y_test:", y_test.shape)

    input_shape = X_train.shape[1:]

    # Modelos a entrenar
    models = {
        "RNN": buildRNN(input_shape),
        "LSTM": buildLSTM(input_shape),
        "GRU": buildGRU(input_shape),
        "Seq2Seq": buildSeq2Seq(input_shape),
        "CNN1D": buildCNN1D(input_shape),
        "TCN": buildTCN(input_shape)
    }

    # Entrenamiento y evaluación
    results, y_true_inv, predictions_all = evaluate_and_plot(
        models,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        scaler, df,
        EPOCHS,
        BATCH_SIZE,
        PLOT_POINTS
    )

    # Tabla comparativa
    print("Tabla comparativa:")
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values(by="RMSE")
    print(results_df.round(4))

    # Gráfica comparativa final
    print("Generando gráfica comparativa...")
    plot_all_models(y_true_inv, predictions_all, PLOT_POINTS)