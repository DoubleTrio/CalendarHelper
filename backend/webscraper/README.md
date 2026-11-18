# Webscraper

Run from `backend/experiments/webscraper/`.

```sh
python3 main.py --city houston --category arts --limit 5 --require-date-text --headed

python3 main.py --all --per-category 20 --limit 18 --max-pages 2 --require-date-text

python main.py --all --per-category 65 --limit 60 --require-date-text
```

## Flags

| Flag | Description |
| --- | --- |
| `--city houston` | Search near one city. Nearby venues are allowed. |
| `--cities houston chicago` | Choose search areas when using `--all`. |
| `--category arts` | Choose a category for a single-area run. |
| `--all` | Search all categories across the chosen areas, or all areas by default. |
| `--per-category 20` | Overall category target with `--all`, including existing records. Music/nightlife target half as many. |
| `--limit 18` | Maximum new event links examined per search page. In single-category mode, also sets the target number of additional records. |
| `--max-pages 2` | Maximum search-result pages visited per area/category. |
| `--require-date-text` | Keep images only when Tesseract OCR detects date-like text. Requires `tesseract`. |
| `--headed` | Show the browser window. |
| `--output collected` | Folder for images and metadata; defaults to the script’s `collected/` folder. |


## Gallery server

```sh
python3 build_picker.py
python3 -m http.server 8080 --bind 127.0.0.1 --directory collected
```
