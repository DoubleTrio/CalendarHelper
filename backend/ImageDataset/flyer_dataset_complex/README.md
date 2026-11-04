# Complex synthetic event-flyer dataset (500 images)

All names, venues, contacts and descriptions are invented. Layouts: speakers-on-gradient, arched title on dark panel,
invitation with big illustration, photo poster, retro pills, circular stamp (curved date/time), collage (tilted notes).

Files
- images/                 JPEGs (various sizes; ~30% are downscaled like email-client previews)
- annotations.jsonl       one record per image (see below)
- fields.csv              image, split, event_category, template, title, description, location, day, time
- preview_with_boxes.jpg  contact sheet with word quads drawn by label colour
- stats.json              counts and generation stats
- generator/              code to regenerate / scale up:
      python generator/generate2.py --n 5000 --out big --seed 7 [--extra-fonts "C:\Windows\Fonts"]
  (needs Pillow, numpy, opencv-python; run from inside generator/ or keep the files together)

Record keys
- image, width, height, split (train/val/test), event_category, has_description, style{template, mood, title_font, has_curved_text, has_rotated_text}
- fields.{title,description,location,day,time}: text (as printed, reading order), bbox [x0,y0,x1,y1], lines[], normalized values for day/time/location.
  description.text is "" (bbox null) when the flyer has no description.
- words[] / lines[]: text, label (title|description|location|day|time|contact|other), quad (4 corner points, tilted with the text),
  bbox (axis-aligned bound), curved (bool). Curved text is stored one word per entry and additionally has
  polygon (convex hull) and char_quads (one quad per glyph). Words carry line_group, lines carry id/group.
- contact_text: all text labelled contact.

Notes
- Straight lines are whole lines; text on arcs is split into words. Group words with line_group to rebuild a line.
- Photos are procedural (not real photographs) and fonts are limited to what the generation machine has.
- Training code written for the first dataset (flyer_extractor_v2) assumes un-rotated lines and needs changes to use this data.
