import zipfile
from pathlib import Path

zip_path = Path(
    "datasets/handwritten/extracted/"
    "Nepali-Handwritten-Characters-Dataset-main/"
    "Nepali-Handwritten-Characters.zip"
)

output = Path("datasets/handwritten/raw")

# Remove the previous incorrect extraction
old_data = output / "data"
if old_data.exists():
    import shutil
    shutil.rmtree(old_data)

with zipfile.ZipFile(zip_path) as archive:
    count = 0

    for info in archive.infolist():
        name = info.filename

        if not name.startswith("data/"):
            continue
        if info.is_dir() or "__MACOSX" in name or "/._" in name:
            continue
        if not name.lower().endswith(".jpg"):
            continue

        parts = name.split("/")
        parts[2] = parts[2].encode("cp437").decode("utf-8")

        destination = output.joinpath(*parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.read(info))
        count += 1

print("Actual images extracted:", count)