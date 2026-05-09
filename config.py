FEATURE_TYPES = {
    "A": {"name": "球场范围", "geometry": "polygon", "required": True,  "has_index": False, "has_hole": False},
    "O": {"name": "球洞范围", "geometry": "polygon", "required": True,  "has_index": False, "has_hole": True},
    "T": {"name": "球洞T台", "geometry": "line",    "required": True,  "has_index": False, "has_hole": True},
    "I": {"name": "IP点/线", "geometry": "line",    "required": False, "has_index": False, "has_hole": True},
    "F": {"name": "球道范围", "geometry": "polygon", "required": False, "has_index": True,  "has_hole": True},
    "G": {"name": "果岭范围", "geometry": "polygon", "required": True,  "has_index": True,  "has_hole": True},
    "B": {"name": "沙坑",   "geometry": "polygon", "required": False, "has_index": True,  "has_hole": True},
    "W": {"name": "水域",   "geometry": "polygon", "required": False, "has_index": True,  "has_hole": True},
}

FEATURE_COLORS_BGR = {
    "A": (200, 200, 200),
    "O": (255, 180, 180),
    "T": (255, 100, 0),
    "I": (0, 0, 255),
    "F": (144, 238, 144),
    "G": (0, 200, 0),
    "B": (100, 180, 210),
    "W": (255, 150, 100),
}

FEATURE_CHOICES = [
    "G - 果岭范围",
    "B - 沙坑",
    "F - 球道范围",
    "W - 水域",
    "T - 球洞T台",
]


def get_feature_code(choice_str):
    return choice_str.split(" - ")[0].strip()


def build_filename(course_name, hole_code, feature_type, feature_index=1):
    info = FEATURE_TYPES[feature_type]
    if not info["has_hole"]:
        return f"{course_name}_{feature_type}"
    if info["has_index"]:
        return f"{course_name}_{hole_code}_{feature_type}{feature_index}"
    return f"{course_name}_{hole_code}_{feature_type}"
