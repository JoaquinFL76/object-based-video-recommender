"""Selección determinista de vídeos externos de Wikimedia Commons para el test externo.

Las reglas se fijan antes de descargar y de predecir. Después, el autor confirma o
descarta cada etiqueta mirando la página del vídeo, sin ver ninguna predicción.
"""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PER_CLASS = 30
MAX_PER_AUTHOR = 2
SALT = "externo-2026"
INCLUDE = {
    "Rowing": r"rowing|regatta|scull|coxed|coxless|aviron|rudern|roei|canottaggio|\bremo\b",
    "Biking": r"cycling|cyclist|bicycl|\bbike|\bbikes|\bmtb\b|bmx|velo|fiets|radfahr|ciclis",
    "HorseRiding": r"(?:horse|equestr|dressage|show ?jump|cavalier|jockey|cheval|paard|pferd|caballo).*(?:rid|jump|dressage|equestr|cavalier|jockey|gallop|eventing|race|reit)"
                   r"|(?:rid|jump|dressage|cavalier|jockey|eventing|reit).*(?:horse|cheval|paard|pferd|caballo)"
                   r"|equitation|hippique|springconcours|reitkunst|piaffe|manege|buzkashi|te paard|saddlebred",
}
# Material de archivo anterior a 1960, contenido científico, animaciones y escenas sin la actividad.
COMMON = (r"archiv|newsreel|polygoon|open beelden|bioscoop|journaal|\b18\d\d\b|\b19[0-5]\d\b|animat|lego|museum|statue|"
          r"interview|ceremony|medal|toy|model\b|tutorial|police|fans|spectator|crowd|parade|pone\.|protein|cell|zebrafish|"
          r"diameter|endoscop|microscop|journal|experiment")
EXCLUDE = {
    "Rowing": r"launch|recovery|steps|carry|boathouse|indoor|ergometer|machine|kayak|canoe|dragon ?boat|gondola|coracle|paddle ?board|\bsup\b|skating",
    "Biking": r"motor|scooter|repair|assembl|parking|bike ?share|sharing|station|tram|train|\bcar\b|traffic|crossing|unicycle|expo",
    "HorseRiding": r"carriage|\bcart\b|wagon|harness|trotting|sulky|plough|grazing|foal|stable|\bvet\b|carousel|merry|tram|train|rail|"
                   r"electri|coracle|bicycl|pulled|vehicle|encierro|encerro|bull|toro",
}
FREE = r"^(cc by|cc0|public domain|cc-by|cc by-sa)"


def main():
    rows = pd.DataFrame(json.loads((HERE / "commons_candidatos.json").read_text(encoding="utf-8")))
    text = (rows.title + " " + rows.description.fillna("")).str.lower()
    selected = []
    for category, pattern in INCLUDE.items():
        part = rows[rows.category.eq(category)].copy()
        words = text[part.index]
        keep = words.str.contains(pattern) & ~words.str.contains(EXCLUDE[category]) & ~words.str.contains(COMMON)
        part = part[keep & part.duration.between(5, 900) & part.license.str.lower().str.match(FREE)]
        part = part[(part.derivative.fillna("") != "") | (part["size"] <= 50e6)].drop_duplicates("title")
        part["author"] = part.artist.fillna("").str.lower().str.replace(r"[^a-z0-9]", "", regex=True).replace("", "desconocido")
        part["order"] = [hashlib.sha256(f"{SALT}:{t}".encode()).hexdigest() for t in part.title]
        chosen, per = [], collections.Counter()
        for row in part.sort_values("order").itertuples():
            if per[row.author] < MAX_PER_AUTHOR:
                per[row.author] += 1
                chosen.append(row.Index)
            if len(chosen) == PER_CLASS:
                break
        selected.append(part.loc[chosen])
    out = pd.concat(selected).drop(columns="order")
    # Segmento fijo de 10 s desde el segundo 2; los vídeos de 5 a 14 s se usan enteros.
    out["segment_start"] = out.duration.map(lambda d: 2.0 if d >= 14 else 0.0)
    out["segment_end"] = [s + 10.0 if d >= 14 else d for s, d in zip(out.segment_start, out.duration)]
    out["download"] = [d if isinstance(d, str) and d else u for d, u in zip(out.derivative, out.url)]
    out["label_confirmed"] = ""
    out.to_csv(HERE / "videos_externos_candidatos.csv", index=False)
    sys.stdout.reconfigure(encoding="utf-8")
    for category, part in out.groupby("category"):
        print(f"== {category}: {len(part)} vídeos, {part.author.nunique()} autores")
        for row in part.itertuples():
            print(f"  {row.duration:6.0f}s | {row.title[5:95]}")


if __name__ == "__main__":
    main()
