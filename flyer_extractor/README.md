# Flyer extractor

Reads a flyer image and returns its title, date, time, location, description and recurrence (if any).

Three small neural networks do the reading, and a few rules find the recurrence:
1. `LineDetector` (U-Net) finds where the text lines are.
2. `LineRecognizer` (CNN + BiLSTM + CTC) reads each line.
3. `LineTagger` (character CNN + BiGRU) labels each line as title, description, location, date, time, contact or other.
4. Recurrence ("Every Tuesday", "Sundays", "first Thursday of every month", ...) comes from rules in `Flyer_Classification.py`.

## Files
- `Flyer_DataLoader.py`  data loading and the training targets for all three models
- `Flyer_Net.py`         the three networks
- `Flyer_Classification.py`  settings, training, testing, and reading a flyer
- `requirements.txt`
- `README.md`

## Setup
    python -m pip install -r requirements.txt

## Dataset
Use the digital flyer dataset (`flyer_dataset_digital`): a folder containing `annotations.jsonl` and an `images/` folder.
Limitation: the flyers are all AI-generated using Claude. They are all axis aligned and do not account for crooked photographs of flyers.

Current dataset has 500 flyers.
To generate a larger dataset:
    python generator/generate.py --n 8000 --out flyer_dataset_big --seed 11 --capture digital

## Run
Run everything from inside this folder (the files import each other by name).

1. Open `Flyer_Classification.py` and set `DATA_PATH`.
   Currently: `DATA_PATH = './flyer_dataset'`.
2. Train and test all three models:

       python Flyer_Classification.py

   This prints a forward-pass check, then training progress for each of the three models, a results table,
   an end-to-end test on the test flyers (exact match and character error rate per field), and three example
   extractions. The trained models are saved in `results/` (`det.pt`, `ocr.pt`, `tagger.pt`, `charset.json`).
3. Read a flyer with the trained models:

       python Flyer_Classification.py extract path/to/flyer.png

   It prints the lines it found with their tags, then the title, date, time, location, description and recurrence.
   `extract` needs the `results/` folder from step 2, so run it from the same folder.

## Settings
At the top of `Flyer_Classification.py`: `DET_SETTINGS`, `OCR_SETTINGS` and `TAGGER_SETTINGS` (epochs, learning rate,
batch size), `DET_SIZE`, and `LOG_INTERVAL`. If you run out of GPU memory, lower the detector batch size or `DET_SIZE`
(keep it a multiple of 16). If the data loader workers give you trouble (for example on Windows), set `NUM_WORKERS = 0`
in `Flyer_DataLoader.py`.

To check the data loaders alone: `python Flyer_DataLoader.py path/to/flyer_dataset_digital`

## Notes
- The three networks have not been trained or run yet, so expect to fix an error or two on the first run.
- Date and time are returned as printed, not converted to a standard format.
- Recurrence is only reported as the date field's recurrence in the test score. If the title or description implies
  it (for example "Weekly jam"), `extract` also reports it and says where it was found.
