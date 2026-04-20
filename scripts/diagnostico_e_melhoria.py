import numpy as np
from sklearn.metrics import mean_absolute_error


def diagnosticar_e_agir(resultados, df, features):
    mae  = resultados["mae"]
    r2   = resultados["r2"]
    imp  = resultados["importancias"]
    y    = df["peso_kg"].values
    pred = resultados["y_pred"]
    res  = pred - y

    print("\n=== Diagnóstico ===\n")
    acoes = []

    if r2 < 0.70:
        acoes.append("CRÍTICO: R² < 0.70 — modelo sem poder preditivo suficiente.")
        acoes.append("  → Anotar mais vídeos (meta: 200+ amostras).")
        acoes.append("  → Incluir medidas manuais da planilha como features.")
    elif r2 < 0.85:
        acoes.append("ATENÇÃO: R² entre 0.70 e 0.85 — modelo razoável mas melhorável.")
        acoes.append("  → Adicionar features de postura do animal.")
    else:
        acoes.append("OK: R² >= 0.85 — bom poder preditivo.")

    vies = float(np.mean(res))
    if abs(vies) > 3.0:
        direcao = "superestimando" if vies > 0 else "subestimando"
        acoes.append(f"\nVIÉS: modelo está {direcao} em média {abs(vies):.1f} kg.")
        acoes.append("  → Verificar parâmetros FX/FY/escala do depth.")

    peso_baixo = y < np.percentile(y, 20)
    peso_alto  = y > np.percentile(y, 80)
    mae_baixo  = mean_absolute_error(y[peso_baixo], pred[peso_baixo])
    mae_alto   = mean_absolute_error(y[peso_alto],  pred[peso_alto])

    if mae_baixo > mae * 1.5:
        acoes.append(f"\nERRO ALTO em porcos leves: MAE={mae_baixo:.1f} kg.")
        acoes.append("  → Aumentar amostras de animais leves no dataset.")
    if mae_alto > mae * 1.5:
        acoes.append(f"\nERRO ALTO em porcos pesados: MAE={mae_alto:.1f} kg.")
        acoes.append("  → Aumentar amostras de animais pesados no dataset.")

    features_3d = ["volume_mediano", "volume_p75", "altura_mediana", "depth_std_mediano"]
    for f3d in features_3d:
        row = imp[imp["feature"] == f3d]
        if not row.empty and row["importancia_media"].values[0] < 0.005:
            acoes.append(f"\nFEATURE INATIVA: '{f3d}' com importância ≈ 0.")
            acoes.append("  → Verificar extração do depth para essa feature.")
            break

    instáveis = imp[imp["importancia_std"] > imp["importancia_media"] * 0.5]
    if len(instáveis) > 0:
        nomes = ", ".join(instáveis["feature"].tolist()[:3])
        acoes.append(f"\nFEATURES INSTÁVEIS: {nomes}.")
        acoes.append("  → Considerar remover do modelo.")

    if r2 >= 0.90 and abs(vies) <= 2.0 and mae <= 3.0:
        acoes.append("\nMODELO PRONTO: R² >= 0.90 e MAE <= 3 kg.")
        acoes.append("  → Re-treinar se MAE subir acima de 5 kg em produção.")

    for a in acoes:
        print(a)


if __name__ == "__main__":
    import joblib
    import pandas as pd
    from treinar_regressor import carregar_e_limpar

    df, features     = carregar_e_limpar("dataset_peso.csv")
    modelo           = joblib.load("modelo/modelo_peso.joblib")
    X                = df[features].values
    y_pred           = modelo.predict(X)
    resultados       = {"mae": 0, "r2": 0, "y_pred": y_pred,
                        "importancias": pd.read_csv("modelo/importancia_features.csv")}

    from sklearn.metrics import mean_absolute_error, r2_score
    resultados["mae"] = mean_absolute_error(df["peso_kg"].values, y_pred)
    resultados["r2"]  = r2_score(df["peso_kg"].values, y_pred)

    diagnosticar_e_agir(resultados, df, features)