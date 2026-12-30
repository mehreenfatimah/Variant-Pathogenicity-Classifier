"""
01_download_clinvar.py

Downloads the ClinVar variant_summary.txt.gz tab-delimited release from NCBI.
This is the authoritative public source for ClinVar's benign/pathogenic
variant classifications used throughout this project.

Source: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
File is large (~450-500 MB compressed) and is NOT checked into this repo.
Run this script once to populate data/variant_summary.txt.gz.
"""
import os
import urllib.request

URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
DEST = os.path.join(os.path.dirname(__file__), "..", "data", "variant_summary.txt.gz")


def report(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0 and (block_num % 2000 == 0 or downloaded >= total_size):
        pct = 100 * downloaded / total_size
        print(f"{downloaded/1e6:.1f} MB / {total_size/1e6:.1f} MB ({pct:.1f}%)")


def main():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    print(f"Downloading {URL} -> {DEST}")
    urllib.request.urlretrieve(URL, DEST, reporthook=report)
    print("Done:", os.path.getsize(DEST) / 1e6, "MB")


if __name__ == "__main__":
    main()
