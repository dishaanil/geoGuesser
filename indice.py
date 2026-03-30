import rasterio
import numpy as np
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
downloads = Path.home() / "Downloads"

B2 = downloads / "NY_B2.tif"   # Blue
B3 = downloads / "NY_B3.tif"   # Green
B4 = downloads / "NY_B4.tif"   # Red
B8 = downloads / "NY_B8.tif"   # NIR
B11 = downloads / "NY_B11.tif" # SWIR

# Output files
NDVI_OUT = downloads / "NY_NDVI.tif"
NDWI_OUT = downloads / "NY_NDWI.tif"
NDBI_OUT = downloads / "NY_NDBI.tif"
BSI_OUT  = downloads / "NY_BSI.tif"

# -----------------------------
# Read rasters
# -----------------------------
with rasterio.open(B2) as src:
    blue = src.read(1).astype("float32")
    meta = src.meta.copy()

green = rasterio.open(B3).read(1).astype("float32")
red   = rasterio.open(B4).read(1).astype("float32")
nir   = rasterio.open(B8).read(1).astype("float32")
swir  = rasterio.open(B11).read(1).astype("float32")

# Avoid division by zero
eps = 1e-10

# -----------------------------
# Compute indices
# -----------------------------
ndvi = (nir - red) / (nir + red + eps)
ndwi = (green - nir) / (green + nir + eps)
ndbi = (swir - nir) / (swir + nir + eps)
bsi  = ((swir + red) - (nir + blue)) / ((swir + red) + (nir + blue) + eps)

# -----------------------------
# Clip values to [-1, 1]
# -----------------------------
ndvi = np.clip(ndvi, -1, 1)
ndwi = np.clip(ndwi, -1, 1)
ndbi = np.clip(ndbi, -1, 1)
bsi  = np.clip(bsi, -1, 1)

# -----------------------------
# Save outputs
# -----------------------------
meta.update(dtype="float32", count=1, compress="lzw")

def write_raster(path, array):
    with rasterio.open(path, "w", **meta) as dst:
        dst.write(array, 1)

write_raster(NDVI_OUT, ndvi)
write_raster(NDWI_OUT, ndwi)
write_raster(NDBI_OUT, ndbi)
write_raster(BSI_OUT, bsi)

print("✅ NDVI, NDWI, NDBI, and BSI successfully created in Downloads folder.")
