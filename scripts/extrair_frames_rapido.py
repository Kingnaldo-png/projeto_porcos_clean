"""
extrair_frames_rapido.py  — versão corrigida
Salva TODOS os frames em datasets/porcos/images/all/
A divisão train/val/test é feita DEPOIS da anotação pelo script
redistribuir_anotados.py
"""

import cv2
import os
import random
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# Tenta importar pyrealsense2 — opcional (só necessário para arquivos .bag)
try:
    import pyrealsense2 as rs
    REALSENSE_OK = True
except ImportError:
    REALSENSE_OK = False


def extrair_video(args):
    video_path, output_dir, fps_alvo = args

    nome = Path(video_path).stem
    frames_coletados = []
    frame_idx = 0
    is_bag = str(video_path).lower().endswith(".bag")

    if is_bag:
        if not REALSENSE_OK:
            return f"ERRO: pyrealsense2 não instalado, não é possível ler .bag: {video_path}"

        pipeline = rs.pipeline()
        config = rs.config()
        rs.config.enable_device_from_file(config, str(video_path), repeat_playback=False)

        try:
            profile = pipeline.start(config)
        except Exception as e:
            return f"ERRO ao abrir .bag {video_path}: {e}"

        playback = profile.get_device().as_playback()
        playback.set_real_time(False)

        fps_video = 30
        for stream in profile.get_streams():
            if stream.stream_type() == rs.stream.color:
                fps_video = stream.as_video_stream_profile().fps()
                break

        intervalo = max(1, round(fps_video / fps_alvo))

        try:
            while True:
                frames = pipeline.wait_for_frames()
                color_frame = frames.get_color_frame()
                if not color_frame:
                    continue
                if frame_idx % intervalo == 0:
                    frame_rgb = np.asanyarray(color_frame.get_data())
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    frames_coletados.append((frame_idx, frame_bgr))
                frame_idx += 1
        except RuntimeError:
            pass
        finally:
            pipeline.stop()

    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return f"ERRO ao abrir: {video_path}"

        fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
        intervalo = max(1, round(fps_video / fps_alvo))

        while True:
            ret = cap.grab()
            if not ret:
                break
            if frame_idx % intervalo == 0:
                _, frame = cap.retrieve()
                frames_coletados.append((frame_idx, frame))
            frame_idx += 1

        cap.release()

    # ── Salva TUDO em images/all/ — sem divisão ──────────────────────────────
    pasta = Path(output_dir) / "images" / "all"
    pasta.mkdir(parents=True, exist_ok=True)

    salvos = 0
    for (idx, frame) in frames_coletados:
        fname = pasta / f"{nome}_f{idx:06d}.jpg"
        if not fname.exists():          # não sobrescreve se já existir
            cv2.imwrite(str(fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        salvos += 1

    return f"OK: {Path(video_path).name} → {salvos} frames em images/all/"


def extrair_todos(pasta_videos, output_dir, fps_alvo=2, max_workers=4):
    extensoes = {".mp4", ".avi", ".mov", ".mkv", ".bag"}
    videos = [
        p for p in Path(pasta_videos).iterdir()
        if p.suffix.lower() in extensoes
    ]

    if not videos:
        print("Nenhum vídeo encontrado.")
        return

    print(f"Encontrados {len(videos)} vídeos.")
    print(f"Frames serão salvos em: {Path(output_dir) / 'images' / 'all'}")
    print(f"Iniciando extração com {max_workers} workers...\n")

    args = [(v, output_dir, fps_alvo) for v in videos]

    concluidos = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futuros = {executor.submit(extrair_video, a): a[0] for a in args}
        for futuro in as_completed(futuros):
            resultado = futuro.result()
            concluidos += 1
            print(f"[{concluidos}/{len(videos)}] {resultado}")

    total = len(list((Path(output_dir) / "images" / "all").glob("*.jpg")))
    print(f"\nExtração concluída. Total de frames em images/all/: {total}")
    print("Próximo passo: rode anotar_frames_sam.py para anotar os frames.")


if __name__ == "__main__":
    extrair_todos(
        pasta_videos="D:/COLETA_SUÍNOS",
        output_dir="datasets/porcos/",
        fps_alvo=2,
        max_workers=4,
    )