import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import asdict
from ultralytics import YOLO
from extrair_features_depth import extrair_features_mascara


def processar_video(video_path, depth_path, modelo, video_id, fps_alvo=2):
    cap_rgb   = cv2.VideoCapture(str(video_path))
    cap_depth = cv2.VideoCapture(str(depth_path))

    fps_video = cap_rgb.get(cv2.CAP_PROP_FPS) or 30
    intervalo = max(1, round(fps_video / fps_alvo))

    todas_features = []
    frame_idx = 0

    while True:
        ret_rgb,   frame_rgb   = cap_rgb.read()
        ret_depth, frame_depth = cap_depth.read()

        if not ret_rgb or not ret_depth:
            break

        if frame_idx % intervalo != 0:
            frame_idx += 1
            continue

        depth_map = cv2.cvtColor(frame_depth, cv2.COLOR_BGR2GRAY).astype("uint16")
        results   = modelo(frame_rgb, conf=0.4, verbose=False)[0]

        if results.masks is not None:
            for pid in range(len(results.boxes)):
                mask = results.masks.data[pid].cpu().numpy()
                conf = float(results.boxes.conf[pid])
                feat = extrair_features_mascara(
                    mask=mask, depth_map=depth_map,
                    frame_idx=frame_idx, porco_id=pid,
                    video_id=video_id, confianca=conf,
                )
                if feat is not None:
                    todas_features.append(asdict(feat))

        frame_idx += 1

    cap_rgb.release()
    cap_depth.release()
    return pd.DataFrame(todas_features)


def agregar_por_video(df):
    return df.groupby("video_id").agg(
        volume_mediano      =("volume_m3",      "median"),
        volume_p75          =("volume_m3",      lambda x: x.quantile(0.75)),
        comprimento_mediano =("comprimento_m",  "median"),
        largura_mediana     =("largura_m",      "median"),
        altura_mediana      =("altura_media_m", "median"),
        depth_std_mediano   =("depth_std_m",    "median"),
        area_mediana        =("area_px2",       "median"),
        razao_aspecto_med   =("razao_aspecto",  "median"),
        compacidade_med     =("compacidade",    "median"),
        n_frames_validos    =("frame_idx",      "count"),
    ).reset_index()


def carregar_planilha(planilha_path):
    """Carrega e padroniza os nomes das colunas da planilha."""
    planilha = pd.read_excel(planilha_path)

    planilha = planilha.rename(columns={
        "video_id":               "video_id",
        "Peso (Kg)":              "peso_kg",
        "Altura (cm)":            "altura_manual_cm",
        "Comprimento (cm)":       "comprimento_manual_cm",
        "Largura (cm)":           "largura_manual_cm",
        "Circunferência (cm)":    "circunferencia_cm",
        "Largura de garupa (cm)": "largura_garupa_cm",
        "Nº do animal":           "num_animal",
        "Categoria do animal":    "categoria",
        "Data de coleta":         "data_coleta",
    })

    # Garante que video_id é string para o merge não falhar
    planilha["video_id"] = planilha["video_id"].astype(str).str.strip()

    print(f"Planilha carregada: {len(planilha)} linhas")
    print(f"Colunas: {list(planilha.columns)}\n")
    return planilha


def pipeline_completo(
    pasta_videos,
    planilha_path,
    modelo_path,
    output_path="dataset_peso.csv",
):
    modelo   = YOLO(modelo_path)
    planilha = carregar_planilha(planilha_path)

    dfs = []
    for video_path in Path(pasta_videos).glob("*.mp4"):
        video_id   = video_path.stem
        depth_path = str(video_path).replace(".mp4", "_depth.mp4")

        if not Path(depth_path).exists():
            print(f"Depth não encontrado para {video_id}, pulando.")
            continue

        print(f"Processando {video_id}...")
        df = processar_video(str(video_path), depth_path, modelo, video_id)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        print("Nenhum vídeo processado.")
        return None

    df_todos    = pd.concat(dfs, ignore_index=True)
    df_agregado = agregar_por_video(df_todos)

    # Garante que video_id é string nos dois lados antes do merge
    df_agregado["video_id"] = df_agregado["video_id"].astype(str).str.strip()

    df_final = df_agregado.merge(planilha, on="video_id", how="inner")

    if df_final.empty:
        print("\nATENÇÃO: merge resultou em 0 linhas.")
        print("Verifique se os valores de video_id batem com os nomes dos arquivos.")
        print("video_ids nos vídeos:   ", df_agregado["video_id"].tolist())
        print("video_ids na planilha:  ", planilha["video_id"].tolist())
        return None

    df_final.to_csv(output_path, index=False)
    print(f"\nDataset salvo em {output_path} — {df_final.shape[0]} linhas")
    print(f"Colunas no dataset final: {list(df_final.columns)}")
    return df_final


if __name__ == "__main__":
    pipeline_completo(
        pasta_videos="D:/COLETA_SUÍNOS",           # barras normais
        planilha_path="dados/dados_animais_ordenado.xlsx",  # ajuste para o nome real
        modelo_path="runs/seg/porcos_v1/weights/best.pt",
        output_path="dataset_peso.csv",
    )