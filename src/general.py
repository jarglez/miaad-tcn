import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping
from keras.callbacks import History
from src.utils.metrics import mape, smape, mae, rmse, mse


def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, -1])  # última columna = target
    return np.array(X), np.array(y)

def inverse_transform_target(scaler, values_scaled, n_features):
    temp = np.zeros((len(values_scaled), n_features))
    temp[:, -1] = values_scaled.reshape(-1)
    temp_inv = scaler.inverse_transform(temp)
    return temp_inv[:, -1]


def evaluate_and_plot(
    models,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    scaler,
    df,
    epochs,
    batch,
    plot_points,
):
    results = {}
    predictions_all = {}

    for name, model in models.items():
        print(f"Entrenando {name}...")

        early_stop = EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch,
            verbose=1,
            callbacks=[early_stop],
        )
        
        graph_history(history)

        preds = model.predict(X_test, verbose=0)

        # Inversa del target real
        y_test_inv = inverse_transform_target(scaler, y_test, df.shape[1])

        # Inversa de predicciones
        preds_inv = inverse_transform_target(scaler, preds.reshape(-1), df.shape[1])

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
            name + " - Últimos " + str(plot_points) + " puntos - Épocas " + str(epochs)
        )
        plt.legend()
        plt.grid()
        plt.savefig(
            "output/" 
            + name
            + " - Últimos "
            + str(plot_points)
            + " puntos - Epocas "
            + str(epochs)
            + ".jpeg",
            bbox_inches="tight",
        )
        plt.clf()

    return results, y_test_inv, predictions_all

def graph_history(history: History):
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title(
        "Loss vs Val_loss por epoca"
    )
    plt.grid()
    plt.savefig(
        "output/loss_val_loss.jpeg",
        bbox_inches="tight",
    )
    plt.clf()
    return
