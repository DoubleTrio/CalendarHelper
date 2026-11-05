# Complex synthetic event-flyer dataset, 1000 images

Same format as flyer_dataset_complex (works with the v3 code: Flyer_DataLoader.get_lines / order_lines / crop_quad).
All names, venues and contacts are invented. No title, location or description is shared with flyer_dataset_complex,
flyer_dataset_digital or the first flyer_dataset (checked at generation time), so it can be mixed with them.

- images/ (1000 JPEGs, 900x1080 .. 1920x1080; ~30% downscaled like email previews)
- annotations.jsonl  one record per image: fields, lines (quad, curved, char_quads for curved words), words, split, style
- fields.csv, stats.json, preview_with_boxes.jpg
- generator/  python generate2.py --n 1000 --out new --seed 5 --exclude <old folders> [--resume] [--extra-fonts "C:\Windows\Fonts"]

10 layouts (templates): speakers, arch (curved title), invite, poster, retro, stamp (curved date/time), collage (tilted notes),
split (photo + text column), ribbon (tilted banners), typeposter (giant stacked type). 52 event types.
67% of flyers have a description; 33% have curved text; 16% have tilted text blocks.
Splits are 81/9/10 (train/val/test). To use it with the v3 code: DATA_PATH = ['flyer_dataset_complex', 'flyer_dataset_complex_1000'].

Known limitation: with the v3 reading-order rule, 44 flyers (curved date/time on the 'stamp' layout) come out in the wrong word
order when their fields are rebuilt from the ground-truth lines (956/1000 flyers reproduce all five fields exactly).
