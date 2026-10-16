"""Content engine for synthetic event flyers.

Everything here is invented: names, venues, phone numbers, addresses.
Each call to `make_event(rng)` returns a dict with the five target fields
(title, description, location, day, time) plus distractor text (contact, other).
"""
import datetime as dt
import re

# --------------------------------------------------------------------------
# Generic pools
# --------------------------------------------------------------------------
FIRST = ["Amara", "Liam", "Sofia", "Kenji", "Priya", "Mateo", "Zainab", "Oliver", "Chloe", "Tariq", "Ingrid",
         "Mateusz", "Aisha", "Diego", "Hana", "Jonah", "Leila", "Marcus", "Noor", "Rafael", "Sienna", "Tomas",
         "Yuki", "Beatrix", "Callum", "Dalia", "Emeka", "Fiona", "Gustavo", "Harriet", "Ibrahim", "Jun", "Katya",
         "Lorenzo", "Mei", "Nadia", "Omar", "Paloma", "Quentin", "Rosa", "Silas", "Thandi", "Ursula", "Viktor",
         "Wren", "Ximena", "Yara", "Zeke", "Abel", "Bianca", "Cormac", "Delphine", "Elias", "Farah", "Greta"]
LAST = ["Okafor", "Lindqvist", "Banerjee", "Castellano", "Whitfield", "Nakamura", "Abernathy", "Delacroix", "Haddad",
        "Kowalski", "Mbeki", "Oyelaran", "Petrov", "Quintero", "Rasmussen", "Sandoval", "Tanaka", "Underhill",
        "Vasquez", "Winterbourne", "Yilmaz", "Zielinski", "Ferreira", "Gallagher", "Hargreaves", "Iyer", "Jovanovic",
        "Kellerman", "Lamarche", "Moreau", "Novak", "O'Connell", "Pemberton", "Rahimi", "Sorensen", "Thackeray",
        "Ushakov", "Valdez", "Wexler", "Xu", "Yamamoto", "Zhao", "Brightwater", "Calloway", "Duarte", "Eriksen"]
PLACE = ["Maple", "Harbor", "Juniper", "Copper Kettle", "Blue Heron", "Lantern", "Ironwood", "Saffron", "Willow",
         "Cobalt", "Summit", "Meridian", "Driftwood", "Marigold", "Old Mill", "Bellwether", "Starling", "Granite",
         "Alder", "Foxglove", "Tidewater", "Osprey", "Larkspur", "Amber", "Nightingale", "Cedar Hollow", "Silverleaf",
         "Redwood", "Pelican", "Quarry", "Magnolia", "Zephyr", "Kestrel", "Orchard", "Highland", "Sunnyside",
         "Verdant", "Fable", "Atlas", "Ember", "Moonstone", "Hawthorn", "Basalt", "Citrine", "Birchwood", "Windmill",
         "Pinecrest", "Cinder", "Wayfarer", "Papermill", "Brass Bell", "Thistle", "Lagoon", "Monarch", "Gable"]
SEASON = ["Spring", "Summer", "Autumn", "Winter", "Harvest", "Midsummer", "Midwinter", "Twilight", "Sunrise"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

ADJ = ["Velvet", "Hollow", "Midnight", "Paper", "Electric", "Rusty", "Golden", "Quiet", "Wild", "Neon", "Slow",
       "Crooked", "Sunday", "Lonesome", "Crimson", "Salt", "Static", "Gentle", "Thunder", "Faded", "Burning", "Silver"]
NOUN_PL = ["Foxes", "Lanterns", "Rivers", "Ghosts", "Sparrows", "Engines", "Tides", "Wolves", "Satellites", "Pilots",
           "Mirrors", "Moths", "Ramblers", "Anchors", "Kites", "Orchards", "Comets", "Bandits", "Echoes"]
NOUN = ["Fox", "Lantern", "River", "Ghost", "Sparrow", "Engine", "Tide", "Wolf", "Satellite", "Pilot", "Mirror",
        "Moth", "Anchor", "Kite", "Orchard", "Comet", "Echo", "Harbor", "Garden"]


def band(r):
    p = r.randint(0, 4)
    if p == 0:
        return f"The {r.choice(ADJ)} {r.choice(NOUN_PL)}"
    if p == 1:
        return f"{r.choice(ADJ)} {r.choice(NOUN)}"
    if p == 2:
        return f"{r.choice(FIRST)} & The {r.choice(NOUN_PL)}"
    if p == 3:
        return f"{r.choice(NOUN)} {r.choice(NOUN)}"
    return f"{r.choice(FIRST)} {r.choice(LAST)} Trio"


def person(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def org(r):
    return f"{r.choice(LAST)} {r.choice(['Foundation', 'Society', 'Collective', 'Guild', 'Association', 'Council', 'Alliance', 'Trust', 'League', 'Club'])}"


def slug(r, words=None):
    w = words or r.choice(PLACE)
    return re.sub(r"[^a-z0-9]", "", w.lower())


GLOBAL_SLOTS = {
    "BAND": band, "BAND2": band, "PERSON": person, "PERSON2": person, "ORG": org,
    "SEASON": SEASON, "N": lambda r: str(r.randint(2, 48)),
    "ORD": lambda r: r.choice(["2nd", "3rd", "4th", "5th", "7th", "9th", "10th", "12th", "15th", "20th", "25th"]),
    "PLACEW": PLACE,
}

# --------------------------------------------------------------------------
# Venues & cities
# --------------------------------------------------------------------------
VENUE_KINDS = {
    "hall": ["Community Hall", "Town Hall", "Grange Hall", "Memorial Hall", "Assembly Rooms", "Parish Hall", "Village Hall",
             "Civic Center", "Social Hall"],
    "theatre": ["Theatre", "Playhouse", "Opera House", "Auditorium", "Black Box Theatre", "Performing Arts Center",
                "Little Theater", "Palace Cinema"],
    "bar": ["Taproom", "Brewing Co.", "Pub", "Wine Bar", "Cellar", "Social Club", "Tavern", "Lounge", "Ale House",
            "Distillery", "Rooftop Bar", "Speakeasy"],
    "cafe": ["Café", "Roastery", "Tea House", "Bakery", "Bookshop Café", "Coffee Collective", "Diner", "Bistro"],
    "library": ["Public Library", "Library Annex", "Reading Room", "Branch Library", "Learning Commons"],
    "park": ["Park", "Gardens", "Commons", "Pier", "Riverside Lawn", "Amphitheater", "Meadow", "Beach Pavilion",
             "Bandstand", "Lakeside Pavilion", "Botanical Garden", "Trailhead"],
    "sport": ["Recreation Center", "Sports Complex", "Stadium", "Fieldhouse", "Ice Rink", "Velodrome", "Climbing Gym",
              "Aquatic Center", "Athletic Grounds", "Gymnasium", "Skate Park"],
    "campus": ["Lecture Hall B", "Student Union", "Engineering Hall", "Science Building, Room 204", "Faculty Club",
               "Alumni Center", "Humanities Auditorium", "Library Atrium", "Innovation Lab"],
    "school": ["Elementary School", "High School Gym", "Middle School Cafeteria", "Academy Courtyard", "Montessori School",
               "Preparatory School Hall"],
    "gallery": ["Gallery", "Art Space", "Museum", "Studio", "Atelier", "Warehouse", "Print Shop", "Loft", "Cultural Center"],
    "faith": ["Chapel", "Cathedral", "Meeting House", "Community Temple", "Unity Church", "Fellowship Hall", "Mosque Hall",
              "Gurdwara Hall"],
    "market": ["Market Square", "Farmers' Market", "Harbor Market", "Fairgrounds", "Plaza", "Night Market", "Old Town Square",
               "Exhibition Grounds", "Flea Market Lot"],
    "conf": ["Convention Center", "Grand Ballroom", "Innovation Hub", "Co-working Loft", "Tech Campus", "Business Park Atrium",
             "Conference Hotel", "Startup Garage"],
    "farm": ["Farm", "Orchard", "Vineyard", "Ranch", "Barn", "Greenhouse", "Apiary", "Pumpkin Patch", "Lavender Fields"],
    "health": ["Health Centre", "Wellness Center", "Community Clinic", "Yoga Loft", "Senior Center", "Hospital Atrium"],
    "club": ["Club", "Ballroom", "Nightclub", "Warehouse Venue", "Dance Hall", "Music Hall", "Underground", "Roller Rink"],
    "street": ["Main Street", "Station Plaza", "Waterfront Promenade", "Old Quarter", "Arts District", "Harbor Walk"],
    "shop": ["Hardware & Supply", "Bike Shop", "Garden Center", "Hobby Store", "Comic & Game Shop", "Record Store",
             "Pet Supply", "Bookshop", "Auto Garage"],
}
STYLES = ["us", "uk", "au", "es", "de", "fr", "br", "in", "jp", "ng"]
CITY_PRE = {"us": ["Oak", "Pine", "Silver", "Red", "Lake", "River", "Stone", "Fair", "Green", "Mill", "Bay", "Cedar", "Eagle"],
            "uk": ["Ash", "Brad", "Cross", "Hollin", "Wes", "Stan", "Kings", "North", "Elm", "Hart", "Thorn", "Wick"],
            "au": ["Wattle", "Coolabah", "Banksia", "Murray", "Yarra", "Kookaburra", "Bellbird", "Red Gum"]}
CITY_SUF = {"us": ["ford", "ton", "ville", "field", "dale", "haven", "port", "burg", "wood", "brook", "side"],
            "uk": ["ham", "by", "wick", "chester", "bury", "mouth", "worth", "ley", "stead", "cott"],
            "au": [" Creek", " Heights", " Bay", " Vale", " Junction", " Point", " Flats"]}
CITY_FIXED = {
    "es": ["Santa Rosalía", "Villa del Mar", "San Isidro", "Puerto Claro", "Valdelinares", "La Esperanza", "Monteverde Alto"],
    "de": ["Neuburg", "Lindenau", "Bergheim", "Sonnental", "Eichstadt", "Waldkirchen", "Rosenfeld"],
    "fr": ["Saint-Aurélien", "Belle-Rive", "Montfleury", "Val-d'Argent", "Clairmont", "Sainte-Odile"],
    "br": ["Vila Serena", "Porto Alegria", "São Tadeu", "Campo Belo", "Bela Aurora", "Rio Pequeno"],
    "in": ["Rajnagar", "Kaveripuram", "Sundarbagh", "Lakshmipur", "Harsiddh", "Neelgiri", "Madhavgarh"],
    "jp": ["Hoshimachi", "Midorigaoka", "Sakuradai", "Aoba-ku", "Takamori", "Kitazawa", "Minato-ward"],
    "ng": ["Ikorodu Heights", "Oloibiri", "Abeokuta Central", "Nsukka Ridge", "Calabar Bay", "Ogbomosho North"],
}
STREET_NAMES = ["Willow", "Maple", "Harbor", "Mill", "Church", "Station", "Orchard", "Bridge", "Canal", "Foundry", "Lantern",
                "Primrose", "Quarry", "Rosewood", "Sycamore", "Tannery", "Union", "Victoria", "Windsor", "Elm", "Birch",
                "Cannery", "Daffodil", "Fountain", "Garrison", "Hickory", "Ivy", "Jasmine", "Kiln", "Liberty"]
US_STATES = ["OR", "WA", "CO", "MN", "VT", "NC", "TX", "NM", "OH", "MI", "GA", "ME", "AZ", "WI", "NY", "PA", "CA", "FL", "IA"]
LANDMARKS = ["the clock tower", "the north gate", "the fountain", "the main entrance", "the old bandstand", "parking lot C",
             "the boathouse", "the east pavilion", "the stone bridge", "the visitor center", "the big oak tree"]


def city(r, style):
    if style in CITY_PRE:
        return r.choice(CITY_PRE[style]) + r.choice(CITY_SUF[style])
    return r.choice(CITY_FIXED[style])


def street_address(r, style):
    n = r.randint(2, 1899)
    s = r.choice(STREET_NAMES)
    if style == "us":
        return f"{n} {s} {r.choice(['St', 'Ave', 'Blvd', 'Rd', 'Lane', 'Way', 'Dr'])}"
    if style in ("uk", "au"):
        return f"{n % 200 + 1} {s} {r.choice(['Road', 'Street', 'Lane', 'Terrace', 'Close', 'Parade'])}"
    if style == "es":
        return f"Calle {s} {n % 120 + 1}"
    if style == "de":
        return f"{s}straße {n % 90 + 1}"
    if style == "fr":
        return f"{n % 80 + 1} Rue de la {s}"
    if style == "br":
        return f"Rua {s}, {n}"
    if style == "in":
        return f"{n % 300 + 1}, {s} Road"
    if style == "jp":
        return f"{r.randint(1, 5)}-{r.randint(1, 20)}-{r.randint(1, 30)} {s}-dori"
    return f"{n % 90 + 1} {s} Crescent"


def postcode(r, style):
    if style == "us":
        return f"{r.choice(US_STATES)} {r.randint(10000, 99950)}"
    if style == "uk":
        return f"{r.choice('ABCDEFGHKLMNPRSTW')}{r.choice('ABDEHKMNRSTW')}{r.randint(1, 9)} {r.randint(1, 9)}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}"
    if style == "au":
        return f"{r.choice(['NSW', 'VIC', 'QLD', 'WA', 'SA', 'TAS'])} {r.randint(2000, 7999)}"
    if style == "de":
        return str(r.randint(10000, 99999))
    if style == "fr":
        return str(r.randint(10000, 95999))
    if style == "es":
        return str(r.randint(10000, 52999))
    return ""


def venue_name(r, kind, cty):
    vt = r.choice(VENUE_KINDS[kind])
    p = r.randint(0, 4)
    if kind == "street":
        return f"{r.choice(PLACE)} {vt}" if p < 3 else f"{cty} {vt}"
    if p == 0:
        return f"{r.choice(PLACE)} {vt}"
    if p == 1:
        return f"The {r.choice(PLACE)} {vt}"
    if p == 2:
        return f"{r.choice(LAST)} {vt}"
    if p == 3:
        return f"{cty} {vt}"
    return f"{r.choice(PLACE)} & {r.choice(PLACE)} {vt}"


def make_location(r, kinds, virtual=False, handle_slug=None):
    """Return (text, meta). Text may contain \\n for deliberate line breaks."""
    if virtual:
        h = handle_slug or slug(r)
        opts = [
            "Live on Zoom", "Online · Link in bio", f"Streaming live on Twitch @{h}", "Virtual event – Microsoft Teams",
            f"Online via Google Meet", "Free webinar, join from anywhere", f"YouTube Live · youtube.com/{h}",
            "Livestream on our Discord server", "Remote – link sent after registration"]
        return r.choice(opts), {"kind": "virtual"}
    style = r.choice(STYLES) if r.random() < 0.55 else "us"
    cty = city(r, style)
    kind = r.choice(kinds)
    v = venue_name(r, kind, cty)
    addr = street_address(r, style)
    pc = postcode(r, style)
    region = f"{cty}, {pc}" if pc and style in ("us", "au") else (f"{pc} {cty}" if pc and style in ("de", "fr", "es") else
                                                                  (f"{cty} {pc}" if pc else cty))
    fmt = r.choice(["venue", "venue_addr", "venue_addr", "multi", "multi", "venue_city", "meet", "addr_only", "venue_city_long"])
    if fmt == "venue":
        t = v
    elif fmt == "venue_addr":
        t = f"{v}, {addr}"
    elif fmt == "multi":
        t = f"{v}\n{addr}\n{region}"
    elif fmt == "venue_city":
        t = f"{v} · {cty}"
    elif fmt == "venue_city_long":
        t = f"{v}\n{cty}"
    elif fmt == "meet":
        t = f"Meet at {r.choice(LANDMARKS)}, {v}" if kind in ("park", "farm", "market", "sport", "street") else f"{v}, {addr}"
    else:
        t = f"{addr}, {cty}"
    return t, {"kind": kind, "city": cty, "venue": v}


# --------------------------------------------------------------------------
# Date / time
# --------------------------------------------------------------------------
def ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def make_day(r, weekend=None):
    """Return (text, rendered_variants, meta). rendered_variants gives 'stacked' for date-badge layouts."""
    base = dt.date(2026, 10, 20)
    for _ in range(50):
        d = base + dt.timedelta(days=r.randint(0, 420))
        if weekend is None or (d.weekday() >= 5) == weekend:
            break
    wd, mo, dd = WEEKDAYS[d.weekday()], MONTHS[d.month - 1], d.day
    meta = {"iso": d.isoformat(), "weekday": wd, "month": mo, "day": dd, "year": d.year}
    if r.random() < 0.07:  # recurring
        t = r.choice([f"Every {wd}", f"Every {wd} night", f"Weekly on {wd}s", f"{wd}s", f"Each {wd}"])
        return t, None, {"recurring": True, "weekday": wd}
    if r.random() < 0.06:  # range
        d2 = d + dt.timedelta(days=r.randint(1, 2))
        a = f"{wd[:3]}–{WEEKDAYS[d2.weekday()][:3]}, {MONTHS[d.month - 1][:3]} {dd}–{d2.day}" if d.month == d2.month else \
            f"{MONTHS[d.month - 1][:3]} {dd} – {MONTHS[d2.month - 1][:3]} {d2.day}"
        meta["end_iso"] = d2.isoformat()
        return a, None, meta
    m3, w3 = mo[:3], wd[:3]
    fm = r.choice(["full", "full", "short", "caps", "dmy", "us_num", "ord", "wd_d_m", "month_first", "year"])
    if fm == "full":
        t = f"{wd}, {mo} {dd}"
    elif fm == "short":
        t = f"{w3}, {m3} {dd}"
    elif fm == "caps":
        t = f"{w3.upper()} {dd} {m3.upper()}"
    elif fm == "dmy":
        t = f"{dd} {mo} {d.year}"
    elif fm == "us_num":
        t = f"{d.month}/{dd}/{d.year}" if r.random() < 0.5 else f"{w3} {d.month}/{dd}"
    elif fm == "ord":
        t = f"{wd} {ordinal(dd)} {mo}"
    elif fm == "wd_d_m":
        t = f"{wd} {dd} {mo}"
    elif fm == "month_first":
        t = f"{mo} {ordinal(dd)}"
    else:
        t = f"{wd}, {mo} {dd}, {d.year}"
    stacked = [w3.upper(), str(dd), m3.upper()] if r.random() < 0.5 else [m3.upper(), str(dd), w3.upper()]
    return t, stacked, meta


def _h12(h, m, ampm_style):
    suf = "AM" if h < 12 else "PM"
    hh = h % 12 or 12
    core = f"{hh}:{m:02d}" if (m or ampm_style in ("colon",)) else f"{hh}"
    if ampm_style == "lower":
        return f"{core}{suf.lower()}"
    if ampm_style == "dots":
        return f"{core} {suf[0].lower()}.m.".replace("a.m.", "a.m.").replace("p.m.", "p.m.")
    return f"{core} {suf}"


def make_time(r, starts, durs):
    h = r.choice(starts)
    m = r.choice([0, 0, 0, 30, 30, 15, 45])
    dur = r.choice(durs)
    eh = (h + int(dur)) % 24
    em = m + (30 if dur % 1 else 0)
    if em >= 60:
        em -= 60
        eh = (eh + 1) % 24
    meta = {"start_24h": f"{h:02d}:{m:02d}", "end_24h": f"{eh:02d}:{em:02d}"}
    fm = r.choice(["single", "single", "range", "range", "range24", "doors", "to", "single24", "lower", "noon"])
    if fm == "single":
        t = _h12(h, m, "std")
    elif fm == "lower":
        t = _h12(h, m, "lower")
    elif fm == "range":
        t = f"{_h12(h, m, 'std')} – {_h12(eh, em, 'std')}"
    elif fm == "to":
        t = f"{_h12(h, m, 'lower')} to {_h12(eh, em, 'lower')}"
    elif fm == "range24":
        t = f"{h:02d}:{m:02d} – {eh:02d}:{em:02d}"
    elif fm == "single24":
        t = f"{h:02d}:{m:02d}"
    elif fm == "doors":
        dh = h - 1 if h > 1 else h
        t = f"Doors {_h12(dh, m, 'std')} · Starts {_h12(h, m, 'std')}"
        meta["doors_24h"] = f"{dh:02d}:{m:02d}"
    else:
        if h == 12 and m == 0:
            t = "Noon"
        else:
            t = _h12(h, m, "std")
    return t, meta


# --------------------------------------------------------------------------
# Contact / extras
# --------------------------------------------------------------------------
def make_contact(r, name_hint=None):
    p = person(r)
    s = slug(r, name_hint or r.choice(PLACE))
    area = r.choice(["555", "555", "555"])
    kinds = {
        "phone_us": lambda: f"Call {r.choice(['212', '303', '415', '503', '612', '704', '919', '206'])}-{area}-{r.randint(1000, 1999)}" if r.random() < 0.5 else f"Call ({r.choice(['212', '303', '415', '503', '612', '704'])}) {area}-{r.randint(1000, 1999)}",
        "phone_uk": lambda: f"Tel: 07700 900{r.randint(100, 999)}",
        "phone_intl": lambda: f"+{r.choice(['61', '34', '49', '55', '91', '234'])} {r.randint(100, 999)} {r.randint(1000, 9999)} {r.randint(100, 999)}",
        "email": lambda: f"{r.choice(['hello', 'info', 'rsvp', 'events', 'tickets', 'contact'])}@{s}.{r.choice(['org', 'com', 'net', 'co', 'ca'])}",
        "web": lambda: f"www.{s}{r.choice(['events', '', 'tix', 'arts'])}.{r.choice(['com', 'org', 'info'])}",
        "social": lambda: f"@{s}{r.choice(['', '_events', 'live', '_'])}",
        "named": lambda: f"Questions? Contact {p.split()[0]} at {p.split()[0].lower()}@{s}.org",
        "rsvp": lambda: f"RSVP: {p} · 555-01{r.randint(10, 99)}",
        "multi": lambda: f"www.{s}.org  |  @{s}",
    }
    k = r.choice(list(kinds))
    return kinds[k](), k


PRICES = ["Free admission", "Free entry", "Tickets $15", "Tickets $25 · Kids free", "Suggested donation $5", "Pay what you can",
          "All ages", "21+ only", "Limited to 40 seats", "Bring a dish to share", "Registration required", "$10 at the door",
          "Early bird $18", "Entry £8", "Adults €12 · Students €6", "Donations welcome", "$5 per entry", "Family friendly",
          "Wheelchair accessible", "Free parking", "Rain or shine", "BYOB", "Sold out last year!", "Cash bar", "Members free"]
KICKERS = {"day": ["DATE", "WHEN", "DAY", "Save the date"], "time": ["TIME", "AT", "TIME", "Starts"],
           "location": ["WHERE", "LOCATION", "VENUE", "ADDRESS", "Find us at"]}

# --------------------------------------------------------------------------
# Event types
# --------------------------------------------------------------------------
GENERIC_CALLS = ["All ages welcome.", "Bring a friend!", "Please arrive 15 minutes early.", "Refreshments provided.",
                 "Space is limited — reserve your spot.", "Everyone is welcome.", "Hope to see you there!",
                 "Come as you are.", "Spread the word.", "Rain or shine.", "Dress comfortably.", "Don't miss it!",
                 "Newcomers especially welcome.", "Open to the public."]

EVENTS = []


def E(cat, emoji, mood, kinds, titles, hooks, details, calls=None, slots=None, starts=(18, 19, 20), durs=(2, 3),
      weekend=None, price=None, virtual=0.0):
    EVENTS.append(dict(cat=cat, emoji=emoji, mood=mood, kinds=kinds, titles=titles, hooks=hooks, details=details,
                       calls=calls or [], slots=slots or {}, starts=starts, durs=durs, weekend=weekend,
                       price=price, virtual=virtual))


E("indie_concert", ["🎸", "🎤", "🎶"], ["grunge", "retro", "bold"], ["bar", "club", "theatre"],
  ["{BAND} Live", "An Evening with {BAND}", "{BAND} + {BAND2}", "{SEASON} Sessions: {BAND}", "Amplified Nights Vol. {N}",
   "{BAND} Album Release Show"],
  ["{BAND} bring their {genre} sound to town for one night only.",
   "Hear songs from {BAND}'s new record, {album}, played live for the first time.",
   "A night of {genre} featuring {BAND} and special guests.",
   "Three bands, one stage, zero filler: {genre} at its loudest."],
  ["{BAND2} opens the show with a short acoustic set.", "Expect {genre} with {adj} harmonies and a very loud encore.",
   "Limited-edition vinyl and tour shirts will be on sale at the merch table.",
   "Local favorite {BAND2} warms up the crowd."],
  slots={"genre": ["dream-pop", "garage rock", "alt-country", "post-punk", "folk", "psychedelic soul", "math rock",
                   "shoegaze", "bluegrass", "synth-pop"],
         "album": ["'Paper Skies'", "'Low Tide Radio'", "'Everything Glows'", "'Northbound'", "'Small Hours'", "'Static Hymns'"],
         "adj": ["soaring", "jangly", "crunchy", "dreamy", "gritty", "shimmering"]},
  starts=(19, 20, 21), durs=(3, 4), price=["Tickets $15", "$10 at the door", "21+ only", "All ages", "Tickets $22 advance"])

E("classical", ["🎻", "🎼", "🎹"], ["elegant", "formal"], ["theatre", "faith", "hall", "campus"],
  ["{comp} by Candlelight", "{SEASON} Strings", "The {PLACEW} Chamber Orchestra Presents {comp}", "An Evening of {comp} & {comp2}",
   "{PERSON}, Piano Recital", "{ORD} Annual Chamber Music Festival"],
  ["The {PLACEW} Quartet performs {comp}'s beloved {work} alongside {comp2}'s {work2}.",
   "Pianist {PERSON} returns with an all-{comp} program.",
   "A seasonal program of {comp} and {comp2}, performed by a full chamber ensemble.",
   "Young musicians from the regional conservatory perform works by {comp} and {comp2}."],
  ["A short interval with wine and cheese follows the first half.", "Program notes will be available at the door.",
   "Doors open one hour early for a pre-concert talk.", "All proceeds support music education in local schools."],
  ["Seating is unreserved.", "Please silence your phones.", "Dress code: smart casual."],
  slots={"comp": ["Brahms", "Vivaldi", "Dvořák", "Debussy", "Mozart", "Schubert", "Fauré", "Satie", "Haydn", "Grieg"],
         "comp2": ["Ravel", "Bach", "Tchaikovsky", "Elgar", "Chopin", "Bartók", "Handel", "Sibelius"],
         "work": ["String Quartet No. 2", "Spring Suite", "Piano Trio", "Moonlight Variations", "Nocturnes", "Serenade"],
         "work2": ["Nocturne in E", "Four Seasons", "Clarinet Quintet", "Pavane", "Water Music", "Waltzes"]},
  starts=(14, 16, 19), durs=(2, 3), price=["Tickets $30", "Students free", "Adults €18 · Students €8", "Suggested donation $20"])

E("jazz_night", ["🎷", "🎺", "🎹"], ["elegant", "retro"], ["bar", "cafe", "club"],
  ["{PERSON} Quartet", "Late Night Jazz at {PLACEW}", "Blue Note Tuesdays", "{BAND} Plays the Standards", "Jazz & Gin Social",
   "The {PLACEW} Jam Session"],
  ["Smooth sets of {style} from the {PLACEW} house band.", "Come for the {style}, stay for the {drink}.",
   "{PERSON} leads an intimate quartet through {style} favorites.", "Weekly jam: bring your horn and sit in."],
  ["Two sets nightly with a half-hour break in between.", "Craft cocktails and small plates are served all evening.",
   "Special guest vocalist joins for the second set.", "Open jam after the headline set, all instruments welcome."],
  slots={"style": ["bebop", "cool jazz", "bossa nova", "swing", "hard bop", "Latin jazz", "ballads"],
         "drink": ["gin cocktails", "red wine", "espresso martinis", "mocktails", "small-batch bourbon"]},
  starts=(19, 20, 21), durs=(2, 3), price=["No cover", "$12 cover", "Reservations recommended", "21+ only"])

E("open_mic", ["🎤", "📖", "✍️"], ["playful", "grunge", "earthy"], ["cafe", "bar", "library", "gallery"],
  ["Open Mic Night", "Poetry Slam: {SEASON} Edition", "Words & Wine", "The {PLACEW} Storytelling Hour", "Spoken Word Wednesdays",
   "Verse & Vinyl Open Mic"],
  ["Sign up to read, sing, or tell a story in front of a friendly crowd.", "Local poets compete for the {PLACEW} Golden Mic.",
   "Five minutes, one stage, and an audience that's on your side.", "A relaxed night of original songs, stories and verse."],
  ["Host {PERSON} keeps things moving and the snacks flowing.", "Sign-up sheet opens at the door; first come, first served.",
   "The featured reader this month is {PERSON}.", "Judges are chosen from the audience, so bring your loudest friends."],
  starts=(18, 19, 20), durs=(2, 3), price=["Free entry", "Free to perform", "$5 per entry", "Donations welcome"])

E("dance_party", ["🪩", "💃", "🎧"], ["bold", "techy", "festive"], ["club", "bar", "gallery"],
  ["{PLACEW} Disco Night", "Glow Party: {N} Years of {PLACEW}", "Silent Disco", "DJ {FIRSTN} Spins All Night",
   "Throwback Thursday: {decade}s Dance Party", "Midnight Bass Warehouse"],
  ["Dance the night away to {decade}s hits, deep house and a few surprises.", "DJ {FIRSTN} takes over the decks for a marathon set.",
   "Put on your glitter and join {N} DJs across two rooms.", "Headphones on, volume up: a silent disco for the whole neighborhood."],
  ["Glow sticks are free for the first 100 guests.", "Costume contest at midnight with prizes.",
   "Coat check and water station available all night.", "Visuals by local projection artists."],
  slots={"decade": ["70", "80", "90", "00"], "FIRSTN": FIRST},
  starts=(21, 22), durs=(4, 5), price=["21+ only", "$20 cover", "Free before 10 PM", "Tickets $12"])

E("theatre_play", ["🎭", "🎟️"], ["elegant", "formal", "retro"], ["theatre", "school", "campus", "hall"],
  ["{PLACEW} Players Present: '{play}'", "'{play}'", "Opening Night: '{play}'", "'{play}' — A New Play by {PERSON}",
   "Student Production: '{play}'"],
  ["A {adj} new play about {theme}.", "Directed by {PERSON}, this {adj} production explores {theme}.",
   "The {PLACEW} Players bring a {adj} comedy about {theme} to the stage.", "A one-act drama about {theme}."],
  ["Runs approximately two hours with one intermission.", "Features a cast of twelve local performers.",
   "Original score composed by {PERSON}.", "Post-show talkback with the cast and crew."],
  ["Mature themes; recommended for ages 13+.", "Tickets available online and at the box office."],
  slots={"play": ["The Last Ferry", "Salt and Honey", "A House of Clocks", "The Understudy's Revenge", "Midnight in the Orchard",
                  "Letters from Tomorrow", "The Lighthouse Keeper", "Two Doors Down"],
         "adj": ["moving", "hilarious", "haunting", "uplifting", "razor-sharp", "heartwarming"],
         "theme": ["an inheritance gone wrong", "three sisters and a broken lighthouse", "life after the factory closes",
                   "a small-town election", "a family reunion that goes sideways", "memory, loss and tea",
                   "two strangers stuck on a night train"]},
  starts=(19, 20, 14), durs=(2, 3), price=["Tickets $18", "Students $8", "Pay what you can", "Tickets £14"])

E("standup", ["😂", "🎙️"], ["bold", "playful", "grunge"], ["bar", "club", "cafe", "theatre"],
  ["Laugh Riot: {PERSON} Live", "Comedy Night at {PLACEW}", "Stand-Up Showcase", "Punchlines & Pints", "{PERSON}: The 'Please Clap' Tour",
   "Roast Battle: {SEASON} Finals"],
  ["Five comedians, one microphone and absolutely no heckling policy.", "Headliner {PERSON} brings an hour of brand-new material.",
   "The funniest people in {PLACEW} County take the stage.", "Laugh until your face hurts at our monthly showcase."],
  ["Hosted by {PERSON2}, with two openers and a surprise guest.", "Two-drink minimum, unlimited giggles.",
   "Material is for mature audiences only.", "Audience members may be gently picked on."],
  starts=(19, 20, 21), durs=(2,), price=["Tickets $15", "21+ only", "$10 at the door", "Two-drink minimum"])

E("film_screening", ["🎬", "🍿", "📽️"], ["retro", "minimal", "grunge"], ["theatre", "park", "library", "campus", "gallery"],
  ["Movies Under the Stars: '{film}'", "Classic Cinema Night: '{film}'", "Short Film Showcase {N}", "Documentary Screening: '{film}'",
   "Midnight Movie: '{film}'"],
  ["We're screening the cult favorite '{film}' on a giant outdoor screen.", "Watch '{film}' on the big screen with the community.",
   "An evening of {N} short films by emerging local directors.", "A free screening of the documentary '{film}', followed by a panel."],
  ["Bring blankets and lawn chairs; popcorn is on us.", "Director {PERSON} will answer questions after the credits.",
   "Concessions benefit the local film society.", "Subtitles will be provided."],
  slots={"film": ["The Long Road Home", "Paper Lanterns", "Neon Meridian", "Salt Flats", "Where the River Bends", "Quiet Machines",
                  "The Cartographer", "Last Train to Marigold"]},
  starts=(19, 20, 21), durs=(2, 3), price=["Free admission", "Tickets $9", "Bring a blanket", "All ages"])

E("art_exhibit", ["🖼️", "🎨"], ["minimal", "elegant", "bold"], ["gallery", "cafe", "library", "campus"],
  ["Opening Reception: '{show}'", "'{show}' — New Works by {PERSON}", "{SEASON} Art Walk", "Student Art Show {N}",
   "Gallery Night: {PLACEW} Open Studios"],
  ["Join us for the opening of '{show}', a solo exhibition of {medium} by {PERSON}.",
   "Over {N} local artists show their latest {medium}.",
   "Wander through open studios and meet the makers behind the {medium}.", "A group show exploring {theme} through {medium}."],
  ["The artist will give a short talk at the opening.", "Light refreshments and live acoustic music.",
   "Works will be available for purchase.", "The exhibition continues through the end of the month."],
  slots={"show": ["Fragments of Light", "Tidal Memory", "Soft Machines", "Everything Is Weather", "Quiet Geometry", "Small Ruins",
                  "Of Salt and Thread"],
         "medium": ["oil paintings", "ceramics", "mixed-media collage", "photography", "textile art", "linocut prints", "watercolors",
                    "sculpture"],
         "theme": ["memory", "migration", "the city at night", "climate", "home", "water"]},
  starts=(17, 18, 11), durs=(2, 3), price=["Free admission", "Free entry", "Wine & cheese provided"])

E("craft_fair", ["🧶", "🪡", "🛍️"], ["earthy", "playful", "festive"], ["market", "hall", "school", "park"],
  ["{SEASON} Makers' Market", "{PLACEW} Craft Fair", "Handmade Holiday Bazaar", "Artisan Alley", "The {ORD} Annual Craft & Quilt Show",
   "Indie Vendor Fair"],
  ["Shop over {N} local makers selling {goods}.", "Find one-of-a-kind {goods} and gifts made right in our neighborhood.",
   "Stalls of {goods}, hot cider and live folk music."],
  ["Demonstrations of {craft} run all afternoon.", "Kids can try a free {craft} workshop at the back table.",
   "A portion of vendor fees supports the community arts fund.", "Food trucks will be parked outside."],
  slots={"goods": ["pottery, jewelry and textiles", "hand-poured candles and soaps", "knitwear and leather goods",
                   "prints, zines and stationery", "woodwork and metalwork", "ceramics and dried flowers"],
         "craft": ["weaving", "block printing", "candle-making", "wheel throwing", "embroidery", "bookbinding"]},
  starts=(9, 10, 11), durs=(5, 6, 7), weekend=True, price=["Free admission", "Free entry", "Free parking", "Family friendly"])

E("farmers_market", ["🥕", "🍎", "🧺"], ["earthy", "playful"], ["market", "park", "farm", "street"],
  ["{PLACEW} Farmers' Market", "Opening Day: {SEASON} Market", "Harvest Market & Music", "Saturday Fresh Market", "Night Market at {PLACEW}"],
  ["Fresh {produce}, baked goods and more, direct from local growers.", "The season's first {produce} are in!",
   "Over {N} vendors, live music and the best {produce} in the county."],
  ["Bring your own bags and arrive early for the best picks.", "Cooking demos with chef {PERSON} at 11.",
   "EBT and market tokens gladly accepted.", "Dogs on leashes are welcome."],
  slots={"produce": ["strawberries", "heirloom tomatoes", "sweet corn", "apples and pears", "wild mushrooms", "peaches", "squash and pumpkins"]},
  starts=(8, 9, 10), durs=(4, 5), weekend=True, price=["Free entry", "EBT accepted", "Rain or shine", "Dog friendly"])

E("food_festival", ["🌮", "🍜", "🍕"], ["bold", "festive", "playful"], ["park", "market", "street", "club"],
  ["{PLACEW} Taco Fest", "Street Food Weekend", "Chili Cook-Off {N}", "Noodle Night Market", "The Great {PLACEW} BBQ Smoke-Off",
   "Dumpling Festival", "Pie & Ice Cream Social"],
  ["Sample dishes from {N} food trucks and local kitchens.", "Taste your way through {food} from around the neighborhood.",
   "Teams battle it out for the title of best {food}.", "A celebration of {food}, with plenty of seconds."],
  ["Vote for your favorite with a tasting ticket.", "Live bands on two stages and a kids' zone.",
   "Vegetarian and vegan options at every stall.", "Eating contest at 3 PM — are you brave enough?"],
  slots={"food": ["tacos", "noodles", "chili", "smoked brisket", "dumplings", "apple pie", "wood-fired pizza", "street snacks"]},
  starts=(11, 12, 16), durs=(4, 6), weekend=True, price=["Tasting tickets $10", "Free entry", "Family friendly", "$5 per entry"])

E("tasting", ["🍷", "🍺", "🧀"], ["elegant", "grunge", "earthy"], ["bar", "farm", "cafe", "gallery"],
  ["{SEASON} Wine Tasting", "Brewers' Showcase", "Cheese & Cider Evening", "Whiskey Flight Night", "{PLACEW} Cellar Door Open Day",
   "Coffee Cupping Class"],
  ["Sample {N} small-batch {drink} paired with local bites.", "Meet the makers behind our favorite {drink}.",
   "A guided tasting of regional {drink}, led by {PERSON}.", "An evening to sip, swirl and learn about {drink}."],
  ["Includes a take-home glass.", "Tasting notes and food pairings provided.", "Designated driver tickets available.",
   "Reservations are limited to 30 guests."],
  slots={"drink": ["wines", "ales and lagers", "ciders", "single malts", "roasts", "natural wines", "meads"]},
  starts=(17, 18, 19), durs=(2, 3), price=["21+ only", "Tickets $35", "Reservations required", "Limited to 30 guests"])

E("cooking_class", ["🍳", "🥖", "🥟"], ["playful", "earthy", "minimal"], ["cafe", "gallery", "hall", "farm", "shop"],
  ["Hands-On {dish} Workshop", "Cooking with {PERSON}: {dish}", "Kids in the Kitchen: Bake Day", "Sourdough 101", "Learn to Make {dish}"],
  ["Learn to make {dish} from scratch with chef {PERSON}.", "A relaxed, hands-on class where you'll cook and eat {dish}.",
   "Beginners welcome: we'll walk you through every step of {dish}."],
  ["All ingredients and aprons are provided.", "Take home your creations and a printed recipe card.",
   "Classes are limited to {N} students.", "Vegetarian option available on request."],
  slots={"dish": ["fresh pasta", "dumplings", "sourdough bread", "Thai curry", "French pastries", "tamales", "sushi rolls", "hand-pulled noodles"]},
  starts=(10, 14, 18), durs=(2, 3), price=["Tickets $45", "$30 per person", "Registration required", "Limited to 12 seats"])

E("bake_sale", ["🧁", "🍪", "🥧"], ["playful", "festive"], ["school", "faith", "hall", "park"],
  ["Bake Sale for {cause}", "Cupcakes for a Cause", "The {PLACEW} Pie Auction", "Cookie Walk", "Pancake Breakfast Fundraiser"],
  ["Cakes, cookies and pies baked by our neighbors to support {cause}.", "All proceeds go to {cause}.",
   "Help us raise {amount} for {cause} — one brownie at a time."],
  ["Gluten-free and nut-free options available.", "Hot coffee and cocoa served all morning.",
   "Bring cash — a few cards accepted too.", "Volunteers needed; ask at the door."],
  slots={"cause": ["the new school library", "the youth soccer league", "our local animal shelter", "the fire department's toy drive",
                   "the marching band trip", "the community garden"],
         "amount": ["$2,000", "$5,000", "$1,500", "$800"]},
  starts=(8, 9, 10), durs=(3, 4), weekend=True, price=["Free admission", "Donations welcome", "$5 per entry"])

E("fun_run", ["🏃", "👟", "🏅"], ["bold", "playful", "techy"], ["park", "sport", "street"],
  ["{PLACEW} 5K Fun Run", "Turkey Trot {N}K", "Color Run for {cause}", "Sunrise Half Marathon", "Moonlight 10K", "Run for {cause}"],
  ["Lace up for a {dist} through the scenic {PLACEW} trails.", "Run, jog or walk — all paces welcome.",
   "A {dist} fun run raising money for {cause}.", "Race the sunrise on a flat, fast {dist} course."],
  ["Finisher medals and a post-race breakfast for everyone.", "Chip timing and age-group awards.",
   "Strollers and dogs welcome on the course.", "Packet pickup starts one hour before the gun."],
  slots={"dist": ["5K", "10K", "half marathon", "3-mile loop", "family 2K"],
         "cause": ["children's literacy", "clean water", "cancer research", "the park conservancy", "veterans' housing"]},
  starts=(6, 7, 8), durs=(3,), weekend=True, price=["Registration $30", "Entry $25", "Kids run free", "Registration required"])

E("yoga_wellness", ["🧘", "🌿", "☮️"], ["minimal", "earthy"], ["health", "park", "gallery", "farm"],
  ["Sunrise Yoga in the Park", "{SEASON} Wellness Retreat", "Sound Bath & Stretch", "Mindfulness Morning", "Breathwork Workshop"],
  ["Restore your body and quiet your mind with a {style} session led by {PERSON}.", "A gentle {style} class for every level.",
   "Spend a day away from screens with yoga, meditation and herbal tea."],
  ["Bring your own mat and a water bottle.", "Mats are available to borrow.", "No experience necessary.",
   "Ends with a guided sound bath."],
  slots={"style": ["vinyasa", "yin", "restorative", "hatha", "chair yoga", "meditation"]},
  starts=(6, 7, 9, 17), durs=(1, 2), price=["Pay what you can", "Free community class", "$15 drop-in", "Registration required"])

E("outdoor_group", ["🚴", "🥾", "🛶"], ["earthy", "bold"], ["park", "street", "sport"],
  ["Community Bike Ride", "Guided Hike: {PLACEW} Ridge", "Paddle the {PLACEW} River", "Birdwatching Walk", "Trail Day: Learn to Climb",
   "Moonlight Kayak"],
  ["Join a group {activity} through {PLACEW} and beyond.", "A beginner-friendly {activity} with a local guide.",
   "Explore the best of the region on a leisurely {activity}."],
  ["Total distance about {N} miles at an easy pace.", "Helmets required; loaners available.",
   "Meet at the trailhead and bring plenty of water.", "Snacks and trail mix provided at the halfway point."],
  slots={"activity": ["bike ride", "hike", "paddle", "nature walk", "guided climb"]},
  starts=(7, 8, 9, 16), durs=(2, 3, 4), weekend=True, price=["Free", "Free to join", "Helmets required", "All levels"])

E("cleanup", ["♻️", "🌳", "🧤"], ["earthy", "bold", "playful"], ["park", "street", "farm", "school"],
  ["{PLACEW} Creek Cleanup Day", "Neighborhood Tree Planting", "Earth Day Beach Sweep", "Repair Café", "Community Garden Work Party"],
  ["Roll up your sleeves and help us restore {PLACEW}.", "Volunteers needed: gloves, bags and snacks are on us.",
   "Join your neighbors to plant {N} new trees along the avenue."],
  ["We'll provide all tools; wear closed-toe shoes.", "Pizza lunch for all volunteers afterwards.",
   "Students can earn community service hours.", "Bring a reusable water bottle."],
  starts=(8, 9, 10), durs=(3, 4), weekend=True, price=["Free", "Volunteers welcome", "All ages"])

E("charity_gala", ["🥂", "🎩", "✨"], ["elegant", "formal"], ["conf", "gallery", "hall", "club"],
  ["The {PLACEW} Gala", "{ORD} Annual Benefit Dinner", "A Night for {cause}", "Black & Gold Charity Auction", "Masquerade for {cause}"],
  ["An elegant evening of dinner, dancing and a silent auction to benefit {cause}.", "Join us in celebrating {N} years of service to {cause}.",
   "Dress to impress and give generously: all proceeds support {cause}."],
  ["Black tie optional.", "Live music by {BAND} and a three-course dinner.", "Emceed by {PERSON}.", "Bid on getaways, art and one-of-a-kind experiences."],
  slots={"cause": ["children's hospitals", "the regional food bank", "arts education", "wildlife rescue", "senior services"]},
  starts=(18, 19), durs=(4,), price=["Tickets $120", "Table of 8: $800", "Black tie optional", "RSVP required"])

E("tech_meetup", ["💻", "🤖", "⚙️"], ["techy", "minimal"], ["conf", "campus", "cafe", "shop"],
  ["{PLACEW} Dev Meetup #{N}", "AI in the Real World: A Panel", "Hack Night", "Cloud Native Lightning Talks", "Intro to {topic}",
   "{N}-Hour Hackathon"],
  ["Talks, demos and pizza for {topic} enthusiasts.", "Spend a weekend building something with {topic}.",
   "Hear from engineers using {topic} in production.", "A friendly night of {topic} for all skill levels."],
  ["Speakers: {PERSON} and {PERSON2}.", "Lightning talks are five minutes — sign up on arrival.",
   "Bring a laptop; Wi-Fi and power provided.", "Prizes for the top three projects."],
  slots={"topic": ["machine learning", "Rust", "open-source hardware", "data visualization", "cybersecurity basics", "web accessibility",
                   "robotics", "Kubernetes"]},
  starts=(17, 18, 9), durs=(2, 3, 6), price=["Free with RSVP", "Free pizza", "Registration required", "Free"], virtual=0.15)

E("lecture", ["🎓", "🔬", "📚"], ["formal", "minimal", "elegant"], ["campus", "library", "hall"],
  ["Distinguished Lecture: {PERSON}", "Science Talk: {topic}", "The {PLACEW} Lecture Series", "Public Seminar on {topic}",
   "History Hour: {topic}"],
  ["Professor {PERSON} discusses {topic} and what it means for our community.", "A public talk on {topic}, presented by the Department of {dept}.",
   "An accessible introduction to {topic} for curious minds."],
  ["A Q&A session follows the presentation.", "Light refreshments served in the lobby.",
   "Part of the {PLACEW} Lecture Series.", "The lecture will be recorded and posted online."],
  slots={"topic": ["the Future of Coastal Cities", "Deep-Sea Ecosystems", "Medieval Trade Routes", "Quantum Computing", "Urban Gardening",
                   "Sleep and Memory", "Renewable Energy", "Lost Languages"],
         "dept": ["History", "Physics", "Environmental Studies", "Linguistics", "Biology", "Urban Planning"]},
  starts=(17, 18, 19, 12), durs=(1, 2), price=["Free and open to the public", "Free admission", "Registration required"], virtual=0.15)

E("author_event", ["📚", "🖋️", "📖"], ["elegant", "minimal", "earthy"], ["library", "shop", "cafe", "campus"],
  ["Meet the Author: {PERSON}", "Book Launch: '{book}'", "Author Reading & Signing", "In Conversation: {PERSON} & {PERSON2}", "Mystery Writers' Night"],
  ["{PERSON} reads from the new novel '{book}'.", "Celebrate the release of '{book}' with the author.",
   "Two award-winning writers discuss craft, deadlines and coffee."],
  ["Copies will be available for purchase and signing.", "Q&A and book signing follow the reading.",
   "Wine and cheese reception to follow.", "Presented in partnership with the {ORG}."],
  slots={"book": ["The Salt Cartographer", "Nine Winters", "What the River Kept", "A Small Fire", "The Orchard Letters", "Glass Houses"]},
  starts=(18, 19, 14), durs=(1, 2), price=["Free admission", "Free entry", "Books available on site"])

E("kids_event", ["🎈", "🧸", "🤹"], ["playful", "festive", "bold"], ["library", "park", "school", "hall", "cafe"],
  ["Family Fun Day", "Puppet Show: '{puppet}'", "Story Time with {PERSON}", "Kids' Carnival", "Little Scientists Saturday", "Toddler Tunes"],
  ["Face painting, bouncy castles and games for kids of all ages.", "Little ones will love this interactive puppet show, '{puppet}'.",
   "A morning of songs, stories and sing-alongs for toddlers and their grown-ups.", "Hands-on experiments for curious kids aged 5–10."],
  ["Free snacks and juice boxes for all kids.", "Magician {PERSON} performs at noon.",
   "Please bring a grown-up; strollers welcome.", "Costumes encouraged!"],
  slots={"puppet": ["The Dragon Who Hated Baths", "Captain Pickle's Voyage", "Moon Bear's Big Sleep", "The Very Brave Turnip"]},
  starts=(10, 11, 14), durs=(1, 2, 3), weekend=True, price=["Free", "Free admission", "Ages 3–8", "Family friendly"])

E("school_event", ["🏫", "🔭", "📝"], ["playful", "formal", "bold"], ["school", "campus"],
  ["{PLACEW} Elementary Science Fair", "Spring Open House", "PTA Fall Fundraiser Night", "Robotics Team Showcase", "School Talent Show",
   "Back-to-School Bash"],
  ["Students show off their best projects on {topic}.", "Tour the classrooms and meet the teachers at our open house.",
   "Support our PTA with a night of games, food and raffles.", "Our students take the stage for an evening of music, dance and comedy."],
  ["Parents and neighbors are invited to vote for the People's Choice award.", "Free tutoring information available at the welcome table.",
   "All funds raised go to classroom supplies.", "Pizza dinner served at 5:30."],
  slots={"topic": ["volcanoes, rockets and recycling", "renewable energy", "robotics", "the solar system", "plant biology"]},
  starts=(17, 18, 9), durs=(2, 3), price=["Free admission", "Family friendly", "$5 dinner"])

E("career_fair", ["💼", "🤝", "📈"], ["formal", "techy", "bold"], ["conf", "campus", "hall"],
  ["{PLACEW} Career Fair", "Networking Mixer for Professionals", "Hiring Day: {N}+ Employers", "Women in {field} Breakfast", "Startup Pitch Night"],
  ["Meet recruiters from over {N} regional employers in {field}.", "Make connections over coffee at our monthly professionals' mixer.",
   "Five founders pitch to a panel of local investors."],
  ["Bring copies of your résumé.", "Free LinkedIn headshots on site.", "Business casual dress.", "Panel discussion at 11 AM."],
  slots={"field": ["engineering", "healthcare", "design", "finance", "manufacturing", "public service"]},
  starts=(9, 10, 17, 18), durs=(2, 3, 4), weekend=False, price=["Free registration", "Free", "Registration required"], virtual=0.1)

E("garden_workshop", ["🌻", "🪴", "🌷"], ["earthy", "playful", "minimal"], ["farm", "park", "library", "shop", "gallery"],
  ["Plant Swap & Seed Share", "Pruning Masterclass", "Build a Raised Bed", "Pollinator Garden Workshop", "{SEASON} Bulb Planting Day"],
  ["Trade cuttings, seedlings and gardening tips with fellow plant lovers.", "Learn how to {skill} from master gardener {PERSON}.",
   "A hands-on session to help you grow a thriving {thing}."],
  ["Bring plants to swap — or come empty-handed and leave with some.", "Gloves and tools provided.",
   "Take home a seed packet and care guide.", "Tea and cake served in the greenhouse."],
  slots={"skill": ["prune fruit trees", "build a compost bin", "start seeds indoors", "plan a pollinator border"],
         "thing": ["vegetable patch", "balcony garden", "herb garden", "native meadow"]},
  starts=(9, 10, 13), durs=(2, 3), weekend=True, price=["Free", "$12 per person", "Registration required", "All ages"])

E("pet_event", ["🐶", "🐱", "🐾"], ["playful", "bold", "earthy"], ["park", "shop", "market", "hall"],
  ["Pet Adoption Day", "Dog Park Splash Party", "Paws in the Park", "Canine Costume Contest", "Fur-ever Home Fair", "Cat Café Takeover"],
  ["Meet adoptable dogs and cats from {N} area rescues.", "A splashy afternoon for pups and their people.",
   "Strut your stuff in the annual pet costume parade."],
  ["Free microchip checks and nail trims.", "Local vendors with treats and toys.", "Adoption fees are reduced for the day.",
   "All dogs must be leashed and vaccinated."],
  starts=(10, 11, 12), durs=(3, 4), weekend=True, price=["Free entry", "Dog friendly", "Family friendly", "Adoption fees waived"])

E("car_show", ["🚗", "🏁", "🏍️"], ["retro", "bold", "grunge"], ["market", "street", "park", "shop"],
  ["Classic Car Show & Swap Meet", "{PLACEW} Hot Rod Rally", "Cars & Coffee", "Vintage Motorcycle Meet", "Truck & Tractor Pull"],
  ["See {N}+ classics, hot rods and muscle cars up close.", "Bring your ride or just come to admire hundreds of beauties.",
   "Early-morning coffee, doughnuts and great cars."],
  ["People's choice trophies awarded at 2 PM.", "Swap meet vendors welcome; booth spaces are limited.",
   "Oldies on the PA and a food truck row.", "Proceeds support the local auto-shop program."],
  starts=(7, 8, 9), durs=(4, 5), weekend=True, price=["Spectators free", "Show cars $15", "Free spectator parking"])

E("sports_tournament", ["⚽", "🏀", "♟️"], ["bold", "techy", "playful"], ["sport", "school", "park", "campus"],
  ["{PLACEW} {sport} Tournament", "Charity {sport} Showdown", "Youth {sport} Clinic", "{SEASON} {sport} Open", "Beach {sport} Bash"],
  ["Form a team of {N} and compete for the {PLACEW} Cup.", "Pro players run drills for young athletes in this one-day clinic.",
   "A friendly but fierce {sport} tournament raising money for the youth league."],
  ["Teams of 4–6; register before the deadline.", "Trophies for the top three teams.", "Concessions open all day.",
   "Referees provided; bring your own water."],
  slots={"sport": ["Soccer", "Basketball", "Volleyball", "Pickleball", "Chess", "Dodgeball", "Ultimate Frisbee", "Softball"]},
  starts=(9, 10, 12), durs=(4, 6, 8), weekend=True, price=["Team entry $60", "Registration required", "Spectators free", "Free to watch"])

E("game_night", ["🎲", "🧠", "🃏"], ["playful", "retro", "bold"], ["bar", "cafe", "shop", "library"],
  ["Trivia Night: {topic} Edition", "Board Game Bash", "Pub Quiz Champions League", "Bingo Night", "Tabletop RPG Meetup", "Murder Mystery Dinner"],
  ["Form a team and test your knowledge of {topic}.", "Dozens of games on the shelves and friendly folks to teach you.",
   "Whodunit? Solve the mystery over a three-course dinner."],
  ["Prizes for the top three teams.", "Teams of up to six players.", "Snacks and drinks at the bar.", "Beginners welcome — we'll teach you the rules."],
  slots={"topic": ["Movies", "Geography", "the 90s", "Science", "Pop Music", "Local History", "Food & Drink"]},
  starts=(18, 19, 20), durs=(2, 3), price=["Free to play", "$5 per team", "No entry fee", "21+ only"])

E("esports", ["🎮", "🕹️", "👾"], ["techy", "grunge", "bold"], ["campus", "shop", "conf", "club"],
  ["{PLACEW} LAN Party", "Smash Bros. Bracket Night", "Retro Arcade Tournament", "Esports Showdown {N}", "Speedrun Marathon for {cause}"],
  ["Bring your console and join the bracket for cash prizes.", "Compete in {N} different games over one chaotic weekend.",
   "Classic cabinets, new challengers and one very large leaderboard."],
  ["Pizza and energy drinks provided.", "Sign-ups open at the door; streams run all night.",
   "Cosplay contest at midnight.", "Proceeds go to {cause}."],
  slots={"cause": ["Games for Good", "Children's Hospital", "the school robotics team"]},
  starts=(12, 17, 18), durs=(5, 6, 8), weekend=True, price=["Entry $10", "Free to spectate", "Bring your own controller"], virtual=0.1)

E("cultural_festival", ["🏮", "🪔", "🎆"], ["festive", "bold", "playful"], ["park", "market", "hall", "street", "faith"],
  ["Lantern Festival", "Diwali Night Market", "Harvest Moon Festival", "Cultural Heritage Day", "Carnaval de {PLACEW}", "Lunar New Year Fair",
   "Día de los Muertos Celebration"],
  ["A joyful evening of {thing} to celebrate our community's traditions.", "Food, dance and {thing} for the whole family.",
   "Come celebrate with {thing}, stalls and performances from local groups."],
  ["Free henna, face painting and crafts for kids.", "Traditional dance performances all afternoon.",
   "Dozens of food stalls serving homemade favorites.", "Fireworks at dusk."],
  slots={"thing": ["lights, music and sweets", "drumming and dance", "lanterns and lion dancers", "food stalls and live music", "storytelling and dance"]},
  starts=(16, 17, 18), durs=(4, 5), weekend=True, price=["Free admission", "Free entry", "Family friendly", "Open to all"])

E("holiday_event", ["🎄", "🎃", "🎆"], ["festive", "playful", "elegant"], ["street", "park", "market", "hall", "faith"],
  ["Holiday Lights Parade", "Tree Lighting Ceremony", "Haunted Hayride", "New Year's Eve Countdown", "Spring Egg Hunt", "Fourth of July Picnic",
   "Winter Wonderland Market"],
  ["Warm up with cocoa and carols as the lights come on.", "Dress up and tour the spookiest trails in town.",
   "Ring in the new year with live music, snacks and a midnight toast.", "Hundreds of eggs, one giant bunny and lots of candy."],
  ["Santa arrives by fire truck at 6 PM.", "Costume contest for kids and adults.", "Hot cider and doughnuts available.",
   "Bring a canned good for the food bank."],
  starts=(16, 17, 18, 20), durs=(2, 3), price=["Free", "Free admission", "$8 per person", "Family friendly"])

E("town_hall", ["🏛️", "🗳️", "📢"], ["formal", "minimal", "bold"], ["hall", "library", "school", "faith"],
  ["Town Hall Meeting", "Public Forum: {topic}", "City Council Open Session", "Neighborhood Association Meeting", "Community Budget Workshop"],
  ["Share your thoughts on {topic} at this open community forum.", "Residents are invited to hear updates and ask questions about {topic}.",
   "Your voice matters: help shape plans for {topic}."],
  ["Council members {PERSON} and {PERSON2} will be present.", "Public comments limited to three minutes.",
   "Childcare and translation services available on request.", "Refreshments provided by the neighborhood association."],
  slots={"topic": ["the new bike lanes", "park improvements", "school funding", "downtown parking", "the library expansion", "flood preparedness"]},
  starts=(18, 19), durs=(2,), weekend=False, price=["Open to the public", "Free", "All residents welcome"], virtual=0.1)

E("health_clinic", ["🩺", "💉", "❤️"], ["minimal", "formal", "earthy"], ["health", "faith", "school", "hall", "library"],
  ["Community Blood Drive", "Free Health Screening Day", "Flu Shot Clinic", "Senior Wellness Fair", "CPR & First Aid Class"],
  ["Roll up your sleeve and save up to three lives.", "Free blood pressure, glucose and cholesterol checks for all adults.",
   "Learn lifesaving skills from certified instructors."],
  ["Walk-ins welcome; appointments get priority.", "Please eat and hydrate before donating.", "Bring a photo ID.",
   "Free snacks and a thank-you gift for every donor."],
  starts=(9, 10, 12), durs=(4, 6), price=["Free", "Free screening", "Appointments recommended", "No insurance needed"])

E("language_exchange", ["🌍", "🗣️", "💬"], ["playful", "minimal", "earthy"], ["cafe", "library", "bar", "campus"],
  ["Language Exchange Night", "Conversation Café: {lang}", "Polyglot Meetup", "Spanish & Tea", "{lang} for Beginners"],
  ["Practice {lang} with native speakers in a relaxed setting.", "Swap languages and make new friends over coffee.",
   "A weekly meetup for learners at every level."],
  ["Look for the table with the colorful flags.", "Name tags list the languages you speak and want to learn.",
   "Free conversation prompts for shy beginners.", "Free tea and biscuits."],
  slots={"lang": ["French", "Spanish", "Japanese", "Portuguese", "German", "Arabic", "Korean", "English"]},
  starts=(18, 19, 10), durs=(2,), price=["Free", "Free entry", "Donations welcome"])

E("dance_class", ["💃", "🕺", "🩰"], ["playful", "retro", "festive"], ["club", "hall", "faith", "gallery", "health"],
  ["{style} Social Night", "Beginner {style} Class", "Contra Dance at {PLACEW}", "Swing Dance Social", "Ballroom Basics with {PERSON}"],
  ["Learn the basics of {style} in a friendly beginners' lesson, followed by open dancing.", "No partner needed — we rotate!",
   "Live band, wooden floors and a whole lot of twirling."],
  ["Lesson at the start, social dancing after.", "Wear comfortable shoes with smooth soles.",
   "Dance with someone new each song.", "Live music by {BAND}."],
  slots={"style": ["Salsa", "Swing", "Tango", "Bachata", "Waltz", "Line Dance", "Folk"]},
  starts=(18, 19, 20), durs=(2, 3), price=["$10 at the door", "First class free", "Students $5", "Drop-ins welcome"])

E("fashion_show", ["👗", "🧵", "👠"], ["elegant", "bold", "minimal"], ["gallery", "club", "conf", "campus", "market"],
  ["Vintage Clothing Swap", "{SEASON} Runway Show", "Thrift & Style Pop-Up", "Sustainable Fashion Night", "Student Designers Showcase"],
  ["Swap your closet castoffs for someone else's treasures.", "Local designers debut their {SEASON} collections on the runway.",
   "A night of thrifted, upcycled and handmade fashion."],
  ["Bring up to ten clean items to swap.", "Live DJ and a pop-up tailor on site.",
   "Meet the designers after the show.", "Leftover clothes are donated to charity."],
  starts=(17, 18, 19), durs=(2, 3), price=["Free to swap", "Tickets $20", "Free entry"])

E("astronomy", ["🔭", "🌙", "🪐"], ["techy", "elegant", "minimal"], ["park", "campus", "library", "farm"],
  ["Star Party at {PLACEW} Observatory", "Meteor Shower Watch", "Telescope Night", "Total Eclipse Viewing", "Constellations for Kids"],
  ["Peer through powerful telescopes at planets, nebulae and the moon.", "Lie back and watch the {event} under dark skies.",
   "Local astronomers guide you through the night sky."],
  ["Dress warmly and bring a red flashlight.", "Telescopes provided; bring your own if you have one.",
   "Cloudy night? We'll move indoors for a planetarium show.", "Hot chocolate served."],
  slots={"event": ["Perseids", "Geminids", "Leonids", "lunar eclipse"]},
  starts=(20, 21), durs=(2, 3), price=["Free", "Family friendly", "$5 suggested donation", "All ages"])

E("maker_workshop", ["🔧", "🛠️", "🤖"], ["techy", "playful", "bold"], ["conf", "library", "campus", "shop", "school"],
  ["Maker Faire {PLACEW}", "Robotics Workshop for Teens", "Soldering 101", "3D Printing Open House", "Build Your Own Birdhouse", "Repair Day"],
  ["Build, tinker and invent at our hands-on workshop.", "Learn to solder your first circuit in under an hour.",
   "Demos, projects and tools for makers of all ages."],
  ["All materials provided.", "Take home what you build.", "Ages 10 and up; under 12 with an adult.", "Safety glasses required."],
  starts=(10, 13, 18), durs=(2, 3, 4), price=["Materials fee $10", "Free", "Registration required", "Limited to 20 seats"], virtual=0.05)

E("expo_show", ["🏡", "💍", "🪑"], ["formal", "elegant", "festive"], ["conf", "market", "hall"],
  ["{PLACEW} Home & Garden Show", "Bridal Expo {N}", "Antiques Weekend", "Boat & Outdoor Show", "Craft Beer & Cider Expo"],
  ["{N} exhibitors showcasing the latest in design, décor and outdoor living.", "Everything you need for the big day, under one roof.",
   "Browse, haggle and discover treasures from {N} dealers."],
  ["Free seminars run every hour.", "Enter to win a grand prize giveaway.", "Discount tickets online.", "Kids under 12 enter free."],
  starts=(10, 11), durs=(6, 7), weekend=True, price=["Tickets $12", "Kids under 12 free", "Free parking", "Adults $8"])

E("sale", ["🏷️", "📦", "🪑"], ["bold", "playful", "retro"], ["street", "school", "faith", "shop"],
  ["Giant Neighborhood Yard Sale", "Estate Sale: {PERSON} Collection", "Community Garage Sale Day", "Flea Market Sunday", "Rummage Sale"],
  ["Dozens of households open their garages for one big sale.", "Furniture, tools, books and vintage finds at bargain prices.",
   "Everything must go: the contents of a lifetime of collecting."],
  ["Maps available at the corner of {STREETN} and Main.", "Cash only.", "Early birds welcome.", "Proceeds benefit the youth fund."],
  slots={"STREETN": STREET_NAMES},
  starts=(7, 8, 9), durs=(5, 6), weekend=True, price=["Cash only", "Free admission", "Free parking"])

E("photo_walk", ["📷", "✏️", "🎨"], ["minimal", "earthy", "elegant"], ["street", "park", "gallery", "cafe"],
  ["Sunrise Photo Walk", "Urban Sketchers Meetup", "Plein Air Painting Day", "Street Photography Workshop", "Golden Hour Portrait Session"],
  ["Explore the old quarter with camera in hand, guided by {PERSON}.", "Bring a sketchbook and draw the city together.",
   "Learn to see light and composition on a relaxed walk."],
  ["All skill levels and cameras welcome, phones included.", "Bring your own materials; a few spares to share.",
   "We'll finish with coffee and a photo review.", "Wear comfortable shoes."],
  starts=(6, 7, 9, 16), durs=(2, 3), price=["Free", "$20 per person", "Registration required"])

E("history_tour", ["👻", "🏰", "🗺️"], ["grunge", "retro", "earthy"], ["street", "park", "gallery", "hall"],
  ["Ghost Walk of Old {PLACEW}", "Historic District Walking Tour", "Haunted Pub Crawl", "Lantern Tour of the Old Cemetery", "Secret Tunnels Tour"],
  ["Follow your guide through the shadowy lanes and hear tales of {thing}.", "Discover the hidden stories behind the city's oldest streets.",
   "A spine-tingling evening of local legends and {thing}."],
  ["Tour lasts about 90 minutes and covers 1.5 miles.", "Meet at the old fountain; look for the lantern.",
   "Not recommended for young children.", "Tours leave on the hour."],
  slots={"thing": ["smugglers and sea captains", "unsolved mysteries", "lost gold", "ghostly sightings", "forgotten architects"]},
  starts=(19, 20, 10, 14), durs=(1, 2), price=["Tickets $15", "Reservations required", "Free for locals", "Cash or card"])

E("karaoke", ["🎤", "🎶", "🌟"], ["festive", "bold", "playful"], ["bar", "club", "cafe"],
  ["Karaoke Night", "Sing Your Heart Out", "Karaoke Battle Royale", "Duet Night", "Rock 'n' Roll Karaoke with a Live Band"],
  ["Grab the mic and belt out your favorites.", "Live band backs you up on a thousand songs.",
   "Shy? Don't worry — everyone's a star at {PLACEW}."],
  ["Drink specials until 10.", "Prizes for best performance.", "Song list available online.", "Group songs encouraged."],
  starts=(20, 21), durs=(3, 4), price=["No cover", "21+ only", "Free entry"])

E("webinar", ["💡", "🖥️", "📊"], ["techy", "minimal", "formal"], ["conf"],
  ["Free Webinar: {topic}", "Masterclass: {topic}", "Live Workshop — {topic}", "{topic}: Ask Me Anything", "Online Bootcamp: {topic}"],
  ["Join {PERSON} for a live session on {topic}.", "A practical, hands-on workshop on {topic}.",
   "Learn the fundamentals of {topic} from the comfort of your home."],
  ["Recording will be sent to all registrants.", "Live Q&A in the final 20 minutes.", "Slides and templates provided.", "Certificate of completion."],
  slots={"topic": ["Budgeting for Beginners", "Freelance Taxes", "Remote Team Culture", "Public Speaking", "Photography Basics", "Resume Writing",
                   "Sourdough Starter", "Beginner Python"]},
  starts=(12, 13, 18, 19), durs=(1, 2), price=["Free", "Free with registration", "$15"], virtual=1.0)

E("birthday_party", ["🎂", "🎉", "🎈"], ["playful", "festive", "bold"], ["bar", "hall", "park", "cafe", "club"],
  ["{FIRSTN}'s {age}th Birthday Bash", "{FIRSTN} Turns {age}!", "Surprise Party for {FIRSTN}", "{FIRSTN}'s {age}th: Dinner & Dancing",
   "Pool Party: {FIRSTN} is {age}"],
  ["Join us to celebrate {FIRSTN}'s big day with cake, music and friends.", "It's {FIRSTN}'s {age}th birthday — come party!",
   "Shhh! A secret party for {FIRSTN}. Please don't tell."],
  ["Bring a favorite photo or memory to share.", "Gifts optional; your presence is the present.",
   "Please RSVP so we can order enough cake.", "Dress code: your brightest outfit."],
  slots={"FIRSTN": FIRST, "age": ["6", "10", "30", "40", "50", "60", "70", "80", "90"]},
  starts=(14, 17, 18, 19), durs=(3, 4), price=None)

E("reunion_party", ["🎓", "👶", "💐"], ["festive", "elegant", "playful"], ["hall", "bar", "gallery", "club", "faith"],
  ["Class of {yr} Reunion", "Baby Shower for {FIRSTN}", "Retirement Party: {FIRSTN} {LASTN}", "Graduation Celebration for {FIRSTN}",
   "Bridal Shower for {FIRSTN}", "Family Reunion: The {LASTN}s"],
  ["Reconnect with old friends and share a few stories.", "Help us celebrate {FIRSTN} with food, games and good company.",
   "After {N} years of service, it's time to say congratulations!"],
  ["Light dinner and drinks provided.", "Bring a photo or yearbook for the memory wall.", "Registry details on the invitation.",
   "Please RSVP by the end of the month."],
  slots={"yr": ["1996", "2001", "2006", "2011", "2016"], "FIRSTN": FIRST, "LASTN": LAST},
  starts=(14, 17, 18), durs=(3, 4), price=None)

E("fair_rodeo", ["🎡", "🐎", "🐄"], ["festive", "retro", "bold"], ["farm", "market", "park"],
  ["{PLACEW} County Fair", "Fishing Derby", "Annual Rodeo & BBQ", "Fall Harvest Festival & Corn Maze", "Strawberry Festival"],
  ["Rides, livestock shows, funnel cake and old-fashioned fun.", "Try your luck at our annual fishing derby for kids and adults.",
   "Cowboys and cowgirls compete in barrel racing, roping and more."],
  ["Pie-baking contest at noon.", "Free pony rides for under-10s.", "Live country music each night.", "Parking is $5 per vehicle."],
  starts=(10, 11), durs=(7, 8), weekend=True, price=["Admission $8", "Kids under 5 free", "Free parking", "Family friendly"])

E("recital", ["🎹", "🎻", "🥁"], ["elegant", "playful", "minimal"], ["school", "faith", "hall", "theatre"],
  ["Spring Piano Recital", "{PLACEW} Youth Orchestra Concert", "Winter Choir Concert", "Student Showcase Night", "School Band Spectacular"],
  ["Our students share what they've learned this year in a program of solos and ensemble pieces.", "The {PLACEW} Youth Orchestra performs its {SEASON} program.",
   "Voices of all ages unite in a concert of seasonal favorites."],
  ["Reception with cookies and punch follows.", "Programs available at the door.", "Please keep little ones quiet during the performances.",
   "Donations support the music scholarship fund."],
  starts=(14, 18, 19), durs=(1, 2), price=["Free admission", "Donations welcome", "Free"])

E("book_club", ["📚", "☕", "🧣"], ["earthy", "minimal", "elegant"], ["library", "cafe", "shop"],
  ["Book Club: '{book}'", "Cozy Reads Club", "Knit & Natter", "Sci-Fi Book Swap", "Writers' Circle"],
  ["This month we're discussing '{book}'. New members always welcome.", "Bring your knitting and a friend for an afternoon of chat.",
   "Share your work-in-progress with a friendly circle of writers."],
  ["Copies of the book are available at the front desk.", "Tea and biscuits provided.", "We meet on the first Thursday of every month.",
   "No need to have finished the book!"],
  slots={"book": ["The Winter Orchard", "Beneath a Paper Moon", "All the Quiet Rooms", "The Cartographer's Daughter", "Salt Road"]},
  starts=(10, 14, 18, 19), durs=(1, 2), price=["Free", "Free to join", "No experience needed"])


# --------------------------------------------------------------------------
# Filling templates
# --------------------------------------------------------------------------
_SLOT = re.compile(r"\{([A-Za-z0-9_]+)\}")


def fill(tpl, slots, r, memo):
    def repl(m):
        k = m.group(1)
        if k in memo and k in ("PERSON", "PERSON2", "BAND", "BAND2", "FIRSTN", "LASTN", "PLACEW", "age", "topic", "dish", "book", "film",
                               "show", "cause", "play", "puppet"):
            return memo[k]
        src = slots.get(k, GLOBAL_SLOTS.get(k))
        if src is None:
            return m.group(0)
        v = src(r) if callable(src) else r.choice(src)
        memo[k] = v
        return v

    return _SLOT.sub(repl, tpl)


def make_event(r, allow_cats=None):
    ev = r.choice([e for e in EVENTS if allow_cats is None or e["cat"] in allow_cats])
    memo = {}
    slots = ev["slots"]
    title = fill(r.choice(ev["titles"]), slots, r, memo)
    # description sentences: 1 hook (+ optional detail) (+ optional call)
    hook = fill(r.choice(ev["hooks"]), slots, r, memo)
    sents = [hook]
    if r.random() < 0.8:
        sents.append(fill(r.choice(ev["details"]), slots, r, memo))
    if r.random() < 0.45:
        pool = ev["calls"] + GENERIC_CALLS if ev["calls"] and r.random() < 0.6 else GENERIC_CALLS
        sents.append(r.choice(pool))
    # drop duplicates while preserving order
    seen, out = set(), []
    for s in sents:
        if s not in seen:
            out.append(s)
            seen.add(s)
    virtual = r.random() < ev["virtual"]
    loc, lmeta = make_location(r, ev["kinds"], virtual=virtual)
    day, stacked, dmeta = make_day(r, ev["weekend"])
    tm, tmeta = make_time(r, ev["starts"], ev["durs"])
    contact, ckind = make_contact(r)
    extras = []
    if ev["price"]:
        extras.append(r.choice(ev["price"]))
    elif r.random() < 0.5:
        extras.append(r.choice(PRICES))
    if r.random() < 0.3:
        extras.append(f"Presented by {org(r)}")
    return dict(category=ev["cat"], mood=ev["mood"], emoji=ev["emoji"], title=title, description_sentences=out,
                location=loc, location_meta=lmeta, day=day, day_stacked=stacked, day_meta=dmeta, time=tm, time_meta=tmeta,
                contact=contact, contact_kind=ckind, extras=extras)
