import os
from config import FEATURE_TYPES, build_filename

# ---------------------------------------------------------------------------
# KML templates that match the style produced by Google Earth Pro / QGIS
# ---------------------------------------------------------------------------

_KML_POLYGON = '''\
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"
     xmlns:gx="http://www.google.com/kml/ext/2.2"
     xmlns:kml="http://www.opengis.net/kml/2.2"
     xmlns:atom="http://www.w3.org/2005/Atom">
<Document>
\t<name>{name}.kml</name>
\t<StyleMap id="msn_ylw-pushpin">
\t\t<Pair>
\t\t\t<key>normal</key>
\t\t\t<styleUrl>#sn_ylw-pushpin</styleUrl>
\t\t</Pair>
\t\t<Pair>
\t\t\t<key>highlight</key>
\t\t\t<styleUrl>#sh_ylw-pushpin</styleUrl>
\t\t</Pair>
\t</StyleMap>
\t<Style id="sh_ylw-pushpin">
\t\t<IconStyle>
\t\t\t<scale>1.3</scale>
\t\t\t<Icon>
\t\t\t\t<href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href>
\t\t\t</Icon>
\t\t\t<hotSpot x="20" y="2" xunits="pixels" yunits="pixels"/>
\t\t</IconStyle>
\t\t<PolyStyle>
\t\t\t<fill>0</fill>
\t\t</PolyStyle>
\t</Style>
\t<Style id="sn_ylw-pushpin">
\t\t<IconStyle>
\t\t\t<scale>1.1</scale>
\t\t\t<Icon>
\t\t\t\t<href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href>
\t\t\t</Icon>
\t\t\t<hotSpot x="20" y="2" xunits="pixels" yunits="pixels"/>
\t\t</IconStyle>
\t\t<LineStyle>
\t\t\t<color>ff00ffff</color>
\t\t</LineStyle>
\t\t<PolyStyle>
\t\t\t<fill>0</fill>
\t\t</PolyStyle>
\t</Style>
\t<Placemark>
\t\t<name>{name}</name>
\t\t<styleUrl>#msn_ylw-pushpin</styleUrl>
\t\t<Polygon>
\t\t\t<tessellate>1</tessellate>
\t\t\t<outerBoundaryIs>
\t\t\t\t<LinearRing>
\t\t\t\t\t<coordinates>
\t\t\t\t\t\t{coordinates}
\t\t\t\t\t</coordinates>
\t\t\t\t</LinearRing>
\t\t\t</outerBoundaryIs>
\t\t</Polygon>
\t</Placemark>
</Document>
</kml>
'''

_KML_LINE = '''\
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"
     xmlns:gx="http://www.google.com/kml/ext/2.2"
     xmlns:kml="http://www.opengis.net/kml/2.2"
     xmlns:atom="http://www.w3.org/2005/Atom">
<Document>
\t<name>{name}.kml</name>
\t<StyleMap id="msn_ylw-pushpin">
\t\t<Pair>
\t\t\t<key>normal</key>
\t\t\t<styleUrl>#sn_ylw-pushpin</styleUrl>
\t\t</Pair>
\t\t<Pair>
\t\t\t<key>highlight</key>
\t\t\t<styleUrl>#sh_ylw-pushpin</styleUrl>
\t\t</Pair>
\t</StyleMap>
\t<Style id="sh_ylw-pushpin">
\t\t<IconStyle>
\t\t\t<scale>1.3</scale>
\t\t\t<Icon>
\t\t\t\t<href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href>
\t\t\t</Icon>
\t\t\t<hotSpot x="20" y="2" xunits="pixels" yunits="pixels"/>
\t\t</IconStyle>
\t</Style>
\t<Style id="sn_ylw-pushpin">
\t\t<IconStyle>
\t\t\t<scale>1.1</scale>
\t\t\t<Icon>
\t\t\t\t<href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href>
\t\t\t</Icon>
\t\t\t<hotSpot x="20" y="2" xunits="pixels" yunits="pixels"/>
\t\t</IconStyle>
\t\t<LineStyle>
\t\t\t<color>ff00ffff</color>
\t\t</LineStyle>
\t</Style>
\t<Placemark>
\t\t<name>{name}</name>
\t\t<styleUrl>#msn_ylw-pushpin</styleUrl>
\t\t<LineString>
\t\t\t<tessellate>1</tessellate>
\t\t\t<coordinates>
\t\t\t\t{coordinates}
\t\t\t</coordinates>
\t\t</LineString>
\t</Placemark>
</Document>
</kml>
'''


def _format_coords(geo_coords):
    """[(lon, lat), ...] -> KML coordinate string"""
    return " ".join(f"{lon},{lat},0" for lon, lat in geo_coords)


def export_feature(feature, course_name, output_dir):
    """Write one feature to a KML file. Returns the file path."""
    name = build_filename(
        course_name,
        feature.get("hole", ""),
        feature["type"],
        feature.get("index", 1),
    )
    coords_str = _format_coords(feature["geo_coords"])
    geom = FEATURE_TYPES[feature["type"]]["geometry"]

    template = _KML_POLYGON if geom == "polygon" else _KML_LINE
    content = template.format(name=name, coordinates=coords_str)

    filepath = os.path.join(output_dir, f"{name}.kml")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return filepath


def export_all(features, course_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    return [export_feature(f, course_name, output_dir) for f in features]
