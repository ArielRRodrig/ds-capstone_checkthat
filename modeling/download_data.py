"""Download the official CheckThat! 2022 Task 1A English splits into data/.

    python -m modeling.download_data            # or: make data
    python -m modeling.download_data --force    # re-download even if the files exist

Source: https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab
(task1/data/subtasks-english/).
"""

import argparse
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

from modeling.config import DATA_DIR, SPLITS

logger = logging.getLogger(__name__)

BASE_URL = (
    "https://gitlab.com/checkthat_lab/clef2022-checkthat-lab/clef2022-checkthat-lab"
    "/-/raw/main/task1/data/subtasks-english"
)
ARCHIVES = [
    f"{BASE_URL}/CT22_english_1A_checkworthy.zip",  # train, dev, dev_test
    f"{BASE_URL}/test/CT22_english_1A_checkworthy_test_gold.zip",  # gold test labels
]


def download(dest: Path = DATA_DIR, force: bool = False) -> list[Path]:
    """Fetch the archives and extract the .tsv files flat into `dest`."""
    wanted = {p.name for p in SPLITS.values()}
    if not force and all((dest / name).exists() for name in wanted):
        logger.info("All splits already in %s (use --force to re-download)", dest)
        return [dest / name for name in sorted(wanted)]

    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for url in ARCHIVES:
        logger.info("Downloading %s", url)
        with urllib.request.urlopen(url, timeout=60) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        for member in archive.namelist():
            name = Path(member).name  # the gold archive stores an absolute path: keep the file name only
            if name in wanted:
                (dest / name).write_bytes(archive.read(member))
                written.append(dest / name)
    missing = wanted - {p.name for p in written}
    if missing:
        raise RuntimeError(f"Not found in the archives: {sorted(missing)}")
    logger.info("Wrote %d files to %s", len(written), dest)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dest", type=Path, default=DATA_DIR, help="target folder (default: data/)")
    parser.add_argument("--force", action="store_true", help="re-download even if the files exist")
    args = parser.parse_args()
    download(args.dest, args.force)


if __name__ == "__main__":
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    main()
