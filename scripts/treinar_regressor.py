import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import xgboost as xgb
import joblib


FEATURES = [
    # Features visuais extraídas dos vídeos
    "volume_mediano", "volume_p75",
    "comprimento_mediano", "largura_mediana",
    "altura_mediana", "depth_std_mediano",
    "area_mediana", "razao_aspecto_med",
    "compacidade_med", "n_frames_validos",
    # Features manuais da sua planilha
    "altura_manual_cm",
    "comprimento_manual_cm",
    "largura_manual_cm",
    "circunferencia_cm",
    "largura_garupa_cm",
]


def carregar_e_limpar(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["peso_kg"])

    q1, q3 = df["peso_kg"].quantile([0.25, 0.75])
    iqr = q3 - q1
    df  = df[df["peso_kg"].between(q1 - 3 * iqr, q3 + 3 * iqr)]

    features = [f for f in FEATURES if f in df.columns and df[f].std() > 1e-6]
    df[features] = df[features].fillna(df[features].median())

    print(f"Dataset: {len(df)} amostras, {len(features)} features")
    print(f"Peso — min: {df.peso_kg.min():.1f} | max: {df.peso_kg.max():.1f} | média: {df.peso_kg.mean():.1f} kg")
    return df, features


def gerar_graficos(y, y_pred, importancias, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Real vs predito
    ax = axes[0]
    ax.scatter(y, y_pred, alpha=0.6, color="#378ADD", edgecolors="none")
    lim = [min(y.min(), y_pred.min()) - 2, max(y.max(), y_pred.max()) + 2]
    ax.plot(lim, lim, "k--", linewidth=1)
    ax.set_xlabel("Peso real (kg)")
    ax.set_ylabel("Peso predito (kg)")
    ax.set_title("Real vs Predito")
    mae = mean_absolute_error(y, y_pred)
    r2  = r2_score(y, y_pred)
    ax.text(0.05, 0.92, f"MAE={mae:.1f} kg  R²={r2:.3f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    # Resíduos
    ax = axes[1]
    res = y_pred - y
    ax.hist(res, bins=20, color="#7F77DD", edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Resíduo (kg)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos resíduos")
    ax.text(0.05, 0.92, f"μ={res.mean():.2f}  σ={res.std():.2f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    # Importância
    ax = axes[2]
    top = importancias.head(10)
    ax.barh(top["feature"][::-1], top["importancia_media"][::-1],
            xerr=top["importancia_std"][::-1],
            color="#1D9E75", alpha=0.8, capsize=3)
    ax.set_xlabel("Importância (permutação)")
    ax.set_title("Top features")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/diagnostico.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Gráficos salvos em {output_dir}/diagnostico.png")


def treinar_e_avaliar(df, features, output_dir="modelo/"):
    Path(output_dir).mkdir(exist_ok=True)

    X = df[features].values
    y = df["peso_kg"].values

    modelo = xgb.XGBRegressor(
        n_estimators=300, max_depth=4,
        learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=3,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1,
    )

    kf     = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = cross_val_predict(modelo, X, y, cv=kf)

    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2   = r2_score(y, y_pred)
    mape = np.mean(np.abs((y - y_pred) / np.maximum(y, 1e-6))) * 100

    print(f"\nResultados (validação cruzada 5-fold):")
    print(f"  MAE  = {mae:.2f} kg")
    print(f"  RMSE = {rmse:.2f} kg")
    print(f"  R²   = {r2:.4f}")
    print(f"  MAPE = {mape:.1f}%")

    modelo.fit(X, y)

    imp = permutation_importance(modelo, X, y, n_repeats=20, random_state=42)
    importancias = pd.DataFrame({
        "feature":           features,
        "importancia_media": imp.importances_mean,
        "importancia_std":   imp.importances_std,
    }).sort_values("importancia_media", ascending=False)

    print(f"\nTop 5 features:")
    print(importancias.head(5).to_string(index=False))

    joblib.dump(modelo, f"{output_dir}/modelo_peso.joblib")
    importancias.to_csv(f"{output_dir}/importancia_features.csv", index=False)
    gerar_graficos(y, y_pred, importancias, output_dir)

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape,
            "modelo": modelo, "y_pred": y_pred, "importancias": importancias}


if __name__ == "__main__":
    df, features = carregar_e_limpar("dataset_peso.csv")
    treinar_e_avaliar(df, features, output_dir="modelo/")
    