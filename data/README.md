# Data provenance

The analyses use the FY2010–FY2019 approval extract from the US Small Business Administration's 7(a) FOIA release dated 30 September 2026. The SBA catalogue provides the field dictionary and identifies the source as a US Government work.

- [SBA dataset and data dictionary](https://data.sba.gov/dataset/7a-504-foia)
- [Pinned SBA CSV](https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_FY2010_FY2019_asof_260930.csv)
- SHA-256 `39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2`

Run `python scripts/download_data.py` following package setup. The script verifies the download and places it at `data/raw/sba-7a.csv`. The published tables contain aggregate results. Ingestion selects source columns by name and omits borrower and lender names, addresses and IDs.
