from pathlib import Path
import re
import kagglehub
import pandas as pd

# 1. Localizar data.json en caché (ya descargado)
base_path = Path(kagglehub.dataset_download("eddous/moonboard"))
json_path = base_path / "datasets" / "moonboard_database_compressed_topo_dataset" / "data.json"

df = pd.read_json(json_path)
print(f"Total cargado: {len(df)} bloques")
print("\nSetups disponibles:\n", df["MoonBoardHoldSetup"].value_counts())
print("\nÁngulos disponibles:\n", df["MoonboardConfiguration"].value_counts())

# 2. Extraer número de repeticiones desde RepeatText
def parse_repeats(text):
    if not isinstance(text, str) or "Be the first" in text:
        return 0
    if "once" in text.lower():
        return 1
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else 0

df["Repeats"] = df["RepeatText"].apply(parse_repeats)

# 3. Extraer listas limpias de presas desde Moves
df["Holds"] = df["Moves"].apply(
    lambda moves: [m["Position"] for m in moves] if isinstance(moves, list) else []
)
df["StartHolds"] = df["Moves"].apply(
    lambda moves: [m["Position"] for m in moves if m.get("IsStart")] if isinstance(moves, list) else []
)
df["EndHolds"] = df["Moves"].apply(
    lambda moves: [m["Position"] for m in moves if m.get("IsEnd")] if isinstance(moves, list) else []
)
df["NumMoves"] = df["Holds"].apply(len)

# 4. Conservar solo columnas útiles para modelado y guardar comprimido
cols_utiles = [
    "Name", "Grade", "Method", "IsBenchmark", "IsMaster",
    "IsAssessmentProblem", "MoonBoardHoldSetup", "MoonboardConfiguration",
    "Repeats", "NumMoves", "Holds", "StartHolds", "EndHolds"
]
df_clean = df[cols_utiles].copy()

Path("data/processed").mkdir(parents=True, exist_ok=True)
out_path = Path("data/processed/moonboard_clean.csv.gz")
df_clean.to_csv(out_path, index=False, compression="gzip")

size_mb = out_path.stat().st_size / (1024 * 1024)
print(f"\nArchivo listo para GitHub: {out_path} ({size_mb:.2f} MB)")