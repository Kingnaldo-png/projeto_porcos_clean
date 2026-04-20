# verificar_labels.py — rode na raiz do projeto
from pathlib import Path

erros = []
for split in ['train', 'val', 'test']:
    label_dir = Path(f'datasets/porcos/labels/{split}')
    img_dir   = Path(f'datasets/porcos/images/{split}')
    
    labels = list(label_dir.glob('*.txt'))
    imgs   = list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png'))
    
    print(f"\n=== {split} ===")
    print(f"  Imagens : {len(imgs)}")
    print(f"  Labels  : {len(labels)}")
    
    # Verifica se cada imagem tem label correspondente
    img_stems  = {p.stem for p in imgs}
    lbl_stems  = {p.stem for p in labels}
    sem_label  = img_stems - lbl_stems
    sem_imagem = lbl_stems - img_stems

    if sem_label:
        print(f"  ⚠️  {len(sem_label)} imagens SEM label: {list(sem_label)[:5]}")
    if sem_imagem:
        print(f"  ⚠️  {len(sem_imagem)} labels SEM imagem correspondente")

    # Verifica conteúdo dos labels
    vazios = 0
    invalidos = 0
    for txt in labels:
        content = txt.read_text().strip()
        if not content:
            vazios += 1
            continue
        for linha in content.splitlines():
            partes = linha.split()
            if len(partes) < 7:   # mínimo: classe + 3 pontos (x1y1 x2y2 x3y3)
                invalidos += 1
                erros.append((txt.name, linha))
                continue
            coords = list(map(float, partes[1:]))
            if any(c < 0 or c > 1 for c in coords):
                invalidos += 1
                erros.append((txt.name, f"coords fora de [0,1]: {linha[:60]}"))

    print(f"  Labels vazios   : {vazios}")
    print(f"  Linhas inválidas: {invalidos}")

if erros:
    print(f"\n🔴 Primeiros 10 erros encontrados:")
    for e in erros[:10]:
        print(f"  {e[0]}: {e[1]}")
else:
    print("\n✅ Nenhum erro de conteúdo encontrado nos labels")