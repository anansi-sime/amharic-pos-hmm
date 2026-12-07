# Data sources and provenance

Recorded: 2026-12-07

## Environment
- Python 3.12 recommended 
- Exact package versions: see requirements.txt


## WIC
- File: data/raw/wic.vert.gz (1.3 MB, committed to this repository)
- SHA-256: b15d9bbd299f184cc0c4c48cd4176da197e99bebc47ccec766cfa8ecf0723f35
- Verified: gzip integrity test passed; the unzipped content is identical to a separate file wic.vert
- Source: https://nlp.fi.muni.cz/projects/habit/download/wic.vert.gz (link in the Assignment-2 PDF)

## GPAC
- File: data/raw/gpac/GPAC.txt (1,063,098,071 bytes, about 1 GB). NOT committed: it exceeds GitHub's 100 MB file limit.
- SHA-256: 977706859188f7598ca97a29d7203d86926c11ede591fba31915c74ae9eabcfa
- Encoding: UTF-8
- Format finding: the file contains no newline characters (wc -l reports 0); it must be read in chunks and split into sentences by our own code
- Dataset source: https://drive.google.com/file/d/1jEOAORylTBAiNKes_JerD6gFF7cnLFyr/view (Dataset link in the Assignment-2 PDF; same file as in the earlier course assignment)
- Paper: https://www.mdpi.com/2078-2489/12/1/20 (DOI https://doi.org/10.3390/info12010020)
- How to obtain: download from the Dataset link, save as data/raw/gpac/GPAC.txt, then verify the SHA-256 above

## How to verify a file
- Linux:   sha256sum <file>
- macOS:   shasum -a 256 <file>
- Windows (PowerShell): Get-FileHash <file> -Algorithm SHA256

## Raw data policy
Raw files are never edited. WIC is small and is committed. GPAC is downloaded separately.
The GPAC sentences we select for Task 6 will be committed later as a small extract, together
with the script and random seed that produced it.