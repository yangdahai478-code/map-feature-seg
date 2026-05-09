import numpy as np


class GeoTransform:
    """Pixel coordinate <-> geographic coordinate (WGS84) mapping."""

    def __init__(self, bounds, image_shape):
        """
        bounds: (west, south, east, north) — longitude/latitude in degrees
        image_shape: (height, width, ...) of the source image
        """
        self.west, self.south, self.east, self.north = bounds
        self.height = image_shape[0]
        self.width = image_shape[1]

    # ------------------------------------------------------------------
    @classmethod
    def from_geotiff(cls, filepath):
        import rasterio

        with rasterio.open(filepath) as ds:
            bounds = (ds.bounds.left, ds.bounds.bottom,
                      ds.bounds.right, ds.bounds.top)
            image = ds.read()
            image = np.transpose(image, (1, 2, 0))  # (C,H,W) -> (H,W,C)
            if image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)
            elif image.shape[2] == 4:
                image = image[:, :, :3]
            if image.dtype != np.uint8:
                lo, hi = image.min(), image.max()
                if hi > lo:
                    image = ((image - lo) / (hi - lo) * 255).astype(np.uint8)
                else:
                    image = np.zeros_like(image, dtype=np.uint8)
            return cls(bounds, image.shape), image

    # ------------------------------------------------------------------
    def pixel_to_geo(self, x, y):
        """(pixel_x, pixel_y) -> (longitude, latitude)"""
        lon = self.west + (x / self.width) * (self.east - self.west)
        lat = self.north - (y / self.height) * (self.north - self.south)
        return lon, lat

    def pixels_to_geo(self, pixel_coords):
        return [self.pixel_to_geo(px, py) for px, py in pixel_coords]

    def geo_to_pixel(self, lon, lat):
        x = (lon - self.west) / (self.east - self.west) * self.width
        y = (self.north - lat) / (self.north - self.south) * self.height
        return int(round(x)), int(round(y))
