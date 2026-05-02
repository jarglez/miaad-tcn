import pandas as pd
import matplotlib.pyplot as plt
from src.general import create_sequences, evaluate_and_plot
from src.utils.networks_builders import buildTCN
from sklearn.preprocessing import MinMaxScaler

# Parámetros
DATA_PATH = ".data/hour.csv"
FEATURES = ["temp", "atemp", "hum", "windspeed", "cnt"]

WINDOW_SIZE = 250 # Original 24

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

EPOCHS = 50 # Original 1
BATCH_SIZE = 32 # Original 32
PLOT_POINTS = 100 # Original 100

if __name__ == "__main__":
    # Lectura del csv
    df = pd.read_csv(DATA_PATH)
    df = df[FEATURES]
    print(df.head())

    # Escalado
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df)

    # Gráfica de la serie original
    plt.figure(figsize=(12, 5))
    plt.plot(df["cnt"])
    plt.title("Serie original (cnt)")
    plt.savefig(
      "output/originalData.jpeg"
    )
    plt.clf()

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
    models = {"TCN": buildTCN(input_shape)}

    # Entrenamiento y evaluación
    results, y_true_inv, predictions_all = evaluate_and_plot(
        models,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        scaler,
        df,
        EPOCHS,
        BATCH_SIZE,
        PLOT_POINTS,
    )

    # Tabla comparativa
    print("Métricas obtenidas:")
    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values(by="RMSE")
    print(results_df.round(4))
