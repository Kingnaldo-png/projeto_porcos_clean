import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional


FX    = 424.0
FY    = 424.0
PPX   = 424.0
PPY   = 240.0
ESCALA_DEPTH = 0.001


@dataclass
class FeaturesPorco:
    video_id:        str
    frame_idx:       int
    porco_id:        int
    volume_m3:       float
    comprimento_m:   float
    largura_m:       float
    altura_media_m:  float
    depth_mediana_m: float
    depth_std_m:     float
    n_pontos_3d:     int
    area_px2:        int
    eixo_maior_px:   float
    eixo_menor_px:   float
    razao_aspecto:   float
    compacidade:     float
    confianca_det:   float


def estimar_volume(nuvem_pontos: np.ndarray, resolucao_voxel: float = 0.02) -> float:
    if len(nuvem_pontos) < 10:
        return 0.0
    indices_voxel = np.floor(nuvem_pontos / resolucao_voxel).astype(int)
    voxels_unicos = np.unique(indices_voxel, axis=0)
    return float(len(voxels_unicos) * (resolucao_voxel ** 3))


def extrair_features_mascara(
    mask: np.ndarray,
    depth_map: np.ndarray,
    frame_idx: int,
    porco_id: int,
    video_id: str,
    confianca: float,
    depth_chao_m: Optional[float] = None,
) -> Optional[FeaturesPorco]:

    mask_bin = (mask > 0.5).astype(np.uint8)
    area_px  = int(mask_bin.sum())

    if area_px < 200:
        return None

    # Features 2D
    contornos, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contorno = max(contornos, key=cv2.contourArea)

    if len(contorno) >= 5:
        _, (eixo_menor, eixo_maior), _ = cv2.fitEllipse(contorno)
    else:
        x, y, w, h = cv2.boundingRect(contorno)
        eixo_maior, eixo_menor = float(max(w, h)), float(min(w, h))

    razao_aspecto = eixo_maior / max(eixo_menor, 1e-6)
    perimetro     = cv2.arcLength(contorno, True)
    compacidade   = (4 * np.pi * area_px) / max(perimetro ** 2, 1e-6)

    # Features 3D
    depth_m = depth_map.astype(np.float32) * ESCALA_DEPTH
    depth_m[mask_bin == 0] = 0.0

    pixels_validos = depth_m[(mask_bin == 1) & (depth_m > 0.1)]

    if len(pixels_validos) < 50:
        return None

    depth_mediana = float(np.median(pixels_validos))
    depth_std     = float(np.std(pixels_validos))

    if depth_chao_m is None:
        depth_fora = depth_map.astype(np.float32) * ESCALA_DEPTH
        depth_fora[mask_bin == 1] = 0.0
        pixels_fora  = depth_fora[depth_fora > 0.1]
        depth_chao_m = float(np.percentile(pixels_fora, 90)) if len(pixels_fora) > 100 else depth_mediana + 0.5

    altura_media = max(0.0, depth_chao_m - depth_mediana)

    ys_v, xs_v  = np.where((mask_bin == 1) & (depth_m > 0.1))
    ds_v        = depth_m[ys_v, xs_v]
    xs_3d       = (xs_v - PPX) * ds_v / FX
    ys_3d       = (ys_v - PPY) * ds_v / FY
    nuvem       = np.stack([xs_3d, ys_3d, ds_v], axis=1)

    if len(nuvem) >= 10:
        cov             = np.cov(nuvem[:, :2].T)
        eigvals, _      = np.linalg.eigh(cov)
        comprimento_m   = float(4 * np.sqrt(max(eigvals[1], 0)))
        largura_m       = float(4 * np.sqrt(max(eigvals[0], 0)))
    else:
        comprimento_m = largura_m = 0.0

    volume_m3 = estimar_volume(nuvem)

    return FeaturesPorco(
        video_id=video_id, frame_idx=frame_idx, porco_id=porco_id,
        volume_m3=volume_m3, comprimento_m=comprimento_m, largura_m=largura_m,
        altura_media_m=altura_media, depth_mediana_m=depth_mediana,
        depth_std_m=depth_std, n_pontos_3d=len(pixels_validos),
        area_px2=area_px, eixo_maior_px=float(eixo_maior),
        eixo_menor_px=float(eixo_menor), razao_aspecto=float(razao_aspecto),
        compacidade=float(compacidade), confianca_det=float(confianca),
    )