"""Fetch the recommended FEV Favorita Stores daily Parquet and verify its hash."""

import hashlib
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main/favorita_stores/1D/train-00000-of-00001.parquet"
DESTINATION = ROOT / "data" / "favorita_stores_1D_autogluon.parquet"
EXPECTED_SHA256 = "67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b"


def main():
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to overwrite {DESTINATION}")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary = DESTINATION.with_suffix(".parquet.part")
    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != EXPECTED_SHA256:
            raise ValueError(f"Unexpected FEV Parquet SHA-256: {digest.hexdigest()}")
        temporary.replace(DESTINATION)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Fetched and verified {DESTINATION}")


if __name__ == "__main__":
    main()
