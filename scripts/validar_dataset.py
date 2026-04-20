from pathlib import Path

base = Path("datasets/porcos")
for split in ["train","val","test"]:
    imgs = sorted((base/"images"/split).glob("*.jpg"))
    lbls = sorted((base/"labels"/split).glob("*.txt"))
    missing = []
    empty = []
    for img in imgs:
        lbl = base/"labels"/split/(img.stem + ".txt")
        if not lbl.exists():
            missing.append(img.name)
        elif lbl.stat().st_size == 0:
            empty.append(lbl.name)
    print(f"{split}: images={len(imgs)} labels={len(lbls)}")
    print("  faltam labels (ex):", missing[:10])
    print("  labels vazios (ex):", empty[:10])
    print("-"*40)
