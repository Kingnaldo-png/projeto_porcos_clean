# corrigir_labels.py
from pathlib import Path
import shutil

base = Path(r"C:/Users/reina/OneDrive/Área de Trabalho/projeto_porcos/datasets/porcos")

# Verifica onde estão os labels de val/test que não têm imagem correspondente
for split in ['val', 'test']:
    label_dir = base / 'labels' / split
    img_dir   = base / 'images' / split
    
    img_stems = {p.stem for p in img_dir.glob('*.jpg')} | {p.stem for p in img_dir.glob('*.png')}
    
    orfaos = []
    for txt in label_dir.glob('*.txt'):
        if txt.stem not in img_stems:
            orfaos.append(txt)
    
    print(f"\n{split}: {len(orfaos)} labels órfãos (sem imagem correspondente)")
    if orfaos:
        print(f"  Exemplo: {orfaos[0].name}")
        # Tenta achar a imagem correspondente em train
        achou = 0
        for txt in orfaos[:5]:
            img_train = base / 'images' / 'train' / (txt.stem + '.jpg')
            if img_train.exists():
                print(f"  ✅ Imagem encontrada em train/: {img_train.name}")
                achou += 1
        if achou > 0:
            print(f"  → As imagens de {split} estão em images/train/ por engano!")