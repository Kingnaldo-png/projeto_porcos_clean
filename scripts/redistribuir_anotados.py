"""
redistribuir_anotados.py
Roda UMA VEZ após terminar todas as anotações no SAM.
Lê os pares (imagem + label) de images/all/ e labels/all/
e distribui em train/val/test de forma segura.
"""

from pathlib import Path
import shutil, random

base = Path(r"C:/Users/reina/OneDrive/Área de Trabalho/projeto_porcos/datasets/porcos")

src_img = base / "images" / "all"
src_lbl = base / "labels" / "all"

# ── Verifica se as pastas fonte existem ──────────────────────────────────────
if not src_img.exists() or not src_lbl.exists():
    print("ERRO: Pastas images/all/ ou labels/all/ não encontradas.")
    print("Rode primeiro extrair_frames_rapido.py e anotar_frames_sam.py")
    exit(1)

# ── Monta pares válidos ───────────────────────────────────────────────────────
IMG_EXTS = {'.jpg', '.jpeg', '.png'}

img_by_stem = {f.stem: f for f in src_img.iterdir() if f.suffix.lower() in IMG_EXTS}
lbl_by_stem = {f.stem: f for f in src_lbl.iterdir() if f.suffix.lower() == '.txt'}

comuns = set(img_by_stem.keys()) & set(lbl_by_stem.keys())

# Filtra labels vazios (frames pulados sem anotar)
pares = [
    (lbl_by_stem[s], img_by_stem[s])
    for s in comuns
    if lbl_by_stem[s].stat().st_size > 0
]

print(f"Imagens em images/all/  : {len(img_by_stem)}")
print(f"Labels  em labels/all/  : {len(lbl_by_stem)}")
print(f"Pares válidos (anotados): {len(pares)}")

if len(pares) == 0:
    print("\nNenhum par válido encontrado. Verifique se as anotações foram salvas.")
    exit(1)

# ── Calcula split ─────────────────────────────────────────────────────────────
random.seed(42)
random.shuffle(pares)
n       = len(pares)
n_train = int(n * 0.70)
n_val   = int(n * 0.15)

splits = {
    'train': pares[:n_train],
    'val':   pares[n_train:n_train + n_val],
    'test':  pares[n_train + n_val:],
}

print(f"\nDistribuição:")
for split, lista in splits.items():
    print(f"  {split:5}: {len(lista)} pares")

# ── Cria pastas destino e copia ───────────────────────────────────────────────
print("\nCopiando arquivos...")
for split, lista in splits.items():
    img_dst = base / "images" / split
    lbl_dst = base / "labels" / split
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    # Limpa o que havia antes neste split
    for f in img_dst.iterdir(): f.unlink()
    for f in lbl_dst.iterdir(): f.unlink()

    for txt, img in lista:
        shutil.copy2(img, img_dst / img.name)
        shutil.copy2(txt, lbl_dst / txt.name)

print("\n✅ Split train/val/test criado com sucesso!")
print("\nVerificando resultado final:")
for split in ['train', 'val', 'test']:
    n_img = len(list((base / 'images' / split).glob('*')))
    n_lbl = len(list((base / 'labels' / split).glob('*')))
    ok = "✅" if n_img == n_lbl else "❌ DIVERGÊNCIA"
    print(f"  {split:5}: {n_img} imagens | {n_lbl} labels  {ok}")

print("\nPróximo passo: rode treinar_yolo.py")