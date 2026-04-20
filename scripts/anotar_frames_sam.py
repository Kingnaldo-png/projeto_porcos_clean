"""
anotar_frames_sam.py  — versão corrigida
Lê imagens de images/all/ e salva labels em labels/all/
A divisão train/val/test é feita DEPOIS pelo redistribuir_anotados.py
"""

import cv2
import numpy as np
from pathlib import Path
import torch
from segment_anything import sam_model_registry, SamPredictor

# --- Configurações ---
PASTA_IMAGENS  = Path(r"C:\Users\reina\OneDrive\Área de Trabalho\projeto_porcos\datasets\porcos\images\all")
PASTA_LABELS   = Path(r"C:\Users\reina\OneDrive\Área de Trabalho\projeto_porcos\datasets\porcos\labels\all")
SAM_CHECKPOINT = Path(r"C:\Users\reina\OneDrive\Área de Trabalho\projeto_porcos\dados\sam_vit_h.pth")
MODEL_TYPE     = "vit_h"
CLASSE_ID      = 0

# Estado global
pontos_bbox    = []
desenhando     = False
frame_original = None
frame_display  = None
n_anotados     = 0


def mouse_callback(event, x, y, flags, param):
    global pontos_bbox, desenhando, frame_display, frame_original

    if event == cv2.EVENT_LBUTTONDOWN:
        pontos_bbox = [(x, y)]
        desenhando  = True

    elif event == cv2.EVENT_MOUSEMOVE and desenhando:
        frame_display = frame_original.copy()
        desenhar_hud(frame_display)
        cv2.rectangle(frame_display, pontos_bbox[0], (x, y), (0, 255, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        desenhando = False
        pontos_bbox.append((x, y))
        cv2.rectangle(frame_display, pontos_bbox[0], pontos_bbox[1], (0, 255, 0), 2)


def desenhar_hud(img):
    instrucoes = [
        "S: aplicar SAM e salvar porco",
        "D: proxima imagem",
        "A: imagem anterior",
        "C: limpar anotacoes do frame",
        "Q: sair",
    ]
    for i, txt in enumerate(instrucoes):
        cv2.putText(img, txt, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, txt, (10, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    h = img.shape[0]
    contador = f"Porcos anotados: {n_anotados}"
    cv2.putText(img, contador, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
    cv2.putText(img, contador, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 1)


def salvar_yolo_seg(mask, txt_path, classe_id):
    contornos, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contornos:
        return False

    maior_contorno = max(contornos, key=cv2.contourArea)
    epsilon = 0.005 * cv2.arcLength(maior_contorno, True)
    approx  = cv2.approxPolyDP(maior_contorno, epsilon, True)

    if len(approx) < 3:
        return False

    altura, largura = mask.shape
    coords = []
    for ponto in approx:
        x = np.clip(ponto[0][0] / largura, 0.0, 1.0)
        y = np.clip(ponto[0][1] / altura,  0.0, 1.0)
        coords.append(f"{x:.6f} {y:.6f}")

    linha = f"{classe_id} " + " ".join(coords) + "\n"

    with open(txt_path, "a") as f:
        f.write(linha)

    return True


def imread_utf8(caminho_imagem):
    try:
        dados_arquivo = np.fromfile(caminho_imagem, dtype=np.uint8)
        imagem = cv2.imdecode(dados_arquivo, cv2.IMREAD_COLOR)
        return imagem
    except Exception as e:
        print(f"Erro ao ler imagem {caminho_imagem}: {e}")
        return None


def main():
    global frame_original, frame_display, pontos_bbox, n_anotados

    PASTA_LABELS.mkdir(parents=True, exist_ok=True)

    if not PASTA_IMAGENS.exists():
        print(f"ERRO: Pasta de imagens não encontrada: {PASTA_IMAGENS}")
        print("Rode primeiro o extrair_frames_rapido.py!")
        return

    print("Carregando SAM...")
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    sam       = sam_model_registry[MODEL_TYPE](checkpoint=str(SAM_CHECKPOINT))
    sam.to(device=device)
    predictor = SamPredictor(sam)
    print(f"SAM carregado em {device.upper()}\n")

    imagens = sorted(list(PASTA_IMAGENS.glob("*.jpg")))
    if not imagens:
        print(f"Nenhuma imagem encontrada em: {PASTA_IMAGENS}")
        return

    # Só mostra imagens que ainda não têm label (permite retomar de onde parou)
    pendentes   = [p for p in imagens if not (PASTA_LABELS / (p.stem + ".txt")).exists()]
    ja_anotadas = len(imagens) - len(pendentes)

    print(f"Total   : {len(imagens)} imagens em images/all/")
    print(f"Anotadas: {ja_anotadas}")
    print(f"Pendentes: {len(pendentes)}")
    print(f"\nLabels salvos em: {PASTA_LABELS}")
    print("Quando terminar, rode redistribuir_anotados.py para dividir em train/val/test\n")

    if not pendentes:
        print("Todos os frames já estão anotados!")
        print("Rode redistribuir_anotados.py para criar o split train/val/test.")
        return

    cv2.namedWindow("Anotacao SAM", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Anotacao SAM", 1100, 700)
    cv2.setMouseCallback("Anotacao SAM", mouse_callback)

    idx = 0
    while 0 <= idx < len(pendentes):
        img_path = pendentes[idx]
        txt_path = PASTA_LABELS / (img_path.stem + ".txt")

        frame_original = imread_utf8(str(img_path))

        if frame_original is None:
            idx += 1
            continue

        print(f"[{idx+1}/{len(pendentes)}] {img_path.name}")
        predictor.set_image(cv2.cvtColor(frame_original, cv2.COLOR_BGR2RGB))

        frame_display = frame_original.copy()
        desenhar_hud(frame_display)
        pontos_bbox = []
        n_anotados  = 0

        if not txt_path.exists():
            txt_path.touch()

        while True:
            cv2.imshow("Anotacao SAM", frame_display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') and len(pontos_bbox) == 2:
                x1, y1 = pontos_bbox[0]
                x2, y2 = pontos_bbox[1]
                bbox   = np.array([
                    min(x1, x2), min(y1, y2),
                    max(x1, x2), max(y1, y2)
                ])

                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=bbox,
                    multimask_output=False,
                )
                mask = masks[0]

                if salvar_yolo_seg(mask, txt_path, CLASSE_ID):
                    n_anotados += 1
                    print(f"  Porco {n_anotados} salvo → {txt_path.name}")

                    overlay = frame_display.copy()
                    overlay[mask] = (0, 200, 80)
                    frame_display = cv2.addWeighted(overlay, 0.35, frame_display, 0.65, 0)
                    contornos, _  = cv2.findContours(
                        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(frame_display, contornos, -1, (0, 220, 80), 2)
                    desenhar_hud(frame_display)
                else:
                    print("  Máscara inválida, tente novamente.")

                pontos_bbox = []

            elif key == ord('d'):
                if n_anotados == 0:
                    print("  Atenção: nenhum porco anotado neste frame. Pulando...")
                idx += 1
                break

            elif key == ord('a'):
                idx = max(0, idx - 1)
                break

            elif key == ord('c'):
                frame_display = frame_original.copy()
                desenhar_hud(frame_display)
                pontos_bbox   = []
                n_anotados    = 0
                open(txt_path, 'w').close()
                print("  Anotações do frame apagadas.")

            elif key == ord('q'):
                anotados_total = len(list(PASTA_LABELS.glob("*.txt")))
                nao_vazios     = sum(1 for f in PASTA_LABELS.glob("*.txt") if f.stat().st_size > 0)
                print(f"\nAnotação encerrada.")
                print(f"Labels em labels/all/: {anotados_total} ({nao_vazios} com anotações)")
                print("Rode redistribuir_anotados.py para criar o split train/val/test.")
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    anotados_total = len(list(PASTA_LABELS.glob("*.txt")))
    nao_vazios     = sum(1 for f in PASTA_LABELS.glob("*.txt") if f.stat().st_size > 0)
    print(f"\nTodos os frames pendentes foram processados!")
    print(f"Labels em labels/all/: {anotados_total} ({nao_vazios} com anotações)")
    print("Rode redistribuir_anotados.py para criar o split train/val/test.")


if __name__ == "__main__":
    main()