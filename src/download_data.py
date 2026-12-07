"""Télécharge les données UCI Heart Disease et vérifie leur empreinte.

    python -m src.download_data

Les fichiers sont déjà versionnés dans data/raw/ ; ce script permet de les retrouver
à la source et de prouver qu'ils n'ont pas été modifiés.
"""

import hashlib
import sys
import urllib.request

from src.config import DATA_DIR

SOURCE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{site}.data"
# Empreintes SHA-256 des fichiers téléchargés le 4 décembre 2026 (fins de ligne Unix).
SHA256 = {
    "cleveland": "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
    "hungarian": "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    "switzerland": "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    "va": "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
}


def sha256(content: bytes) -> str:
    return hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for site, expected in SHA256.items():
        path = DATA_DIR / f"{site}.csv"
        if not path.exists():
            with urllib.request.urlopen(SOURCE.format(site=site), timeout=60) as response:
                path.write_bytes(response.read())
        ok = sha256(path.read_bytes()) == expected
        failed |= not ok
        print(f"{site:12s} {'OK' if ok else 'EMPREINTE DIFFÉRENTE'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
