# Synthetic event-flyer dataset (500 images)

- images/            JPEG flyers
- annotations.jsonl  one JSON record per image: fields{title,description,location,day,time} with text, bbox [x0,y0,x1,y1], per-line boxes + quads;
                     words[] with text, bbox, quad, label (title|description|location|day|time|contact|other); style metadata; split
- fields.csv         flat table: image, split, event_category, title, description, location, day, time
- preview_with_boxes.jpg  contact sheet with word boxes colour-coded by label
- stats.json         diversity statistics
- generator/         code to regenerate or scale up: python generator/generate.py --n 5000 --out big --seed 11 --capture digital

Notes: all names/venues/contacts are invented. `text` is the text as printed (case preserved as rendered).
On photographed/scanned flyers, bbox is the axis-aligned bound of a warped box; use `quad` for tight boxes.
Split is random; hold out event_category values if you want to test generalization.
Capture mode: digital (no photo\/scan simulation); only email-style resizing and JPEG recompression.
