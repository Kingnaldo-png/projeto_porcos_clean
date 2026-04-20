from ultralytics import YOLO
from pathlib import Path


def treinar(
    dataset_yaml="datasets/porcos/porcos.yaml",
    modelo_base="yolov8m-seg.pt",
    epochs=100,
    batch=8,
    imgsz=640,
    project="runs/seg",
    name="porcos_v1",
):
    print(f"Carregando pesos pré-treinados: {modelo_base}")
    model = YOLO(modelo_base)

    print(f"Iniciando fine-tuning...")
    print(f"  Dataset : {dataset_yaml}")
    print(f"  Épocas  : {epochs}")
    print(f"  Batch   : {batch}")
    print(f"  Imagem  : {imgsz}x{imgsz}\n")

    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,               # GPU — mude para "cpu" se necessário
        patience=20,            # early stopping: para se não melhorar em 20 épocas
        save_period=10,         # salva checkpoint a cada 10 épocas
        workers=2,              # threads de carregamento de dados
        # Augmentations úteis para curral
        fliplr=0.5,             # espelha horizontalmente
        degrees=15,             # rotação leve
        hsv_v=0.4,              # variação de brilho (iluminação do curral)
        hsv_h=0.02,             # variação de tonalidade
        mosaic=1.0,             # combina 4 imagens — ótimo para múltiplos porcos
        # Configuração de saída
        project=project,
        name=name,
        exist_ok=True,          # não cria porcos_v1, porcos_v12... se já existir
    )

    best = Path(project) / name / "weights" / "best.pt"
    print(f"\nTreinamento concluído!")
    print(f"Melhor modelo salvo em: {best}")
    print(f"\nMétricas finais:")
    print(f"  mAP50   = {results.results_dict.get('metrics/mAP50(M)', 'N/A'):.4f}")
    print(f"  mAP50-95= {results.results_dict.get('metrics/mAP50-95(M)', 'N/A'):.4f}")

    return model, best


if __name__ == "__main__":
    treinar(
        dataset_yaml="datasets/porcos/porcos.yaml",
        modelo_base="yolov8m-seg.pt",
        epochs=100,
        batch=8,
        imgsz=640,
    )