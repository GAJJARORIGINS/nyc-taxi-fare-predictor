import geopandas as gpd
import pandas as pd

# Load the shapefile
zones = gpd.read_file("data/raw/taxi_zones/taxi_zones.shp")

# Convert to standard lat/long coordinate system (WGS84)
zones = zones.to_crs(epsg=4326)

# Compute the center point of each zone
zones["longitude"] = zones.geometry.centroid.x
zones["latitude"] = zones.geometry.centroid.y

# Keep just what we need
centroids = zones[["LocationID", "zone", "borough", "latitude", "longitude"]].copy()
centroids = centroids.sort_values("LocationID").reset_index(drop=True)

# Save as a plain CSV
centroids.to_csv("data/processed/taxi_zone_centroids.csv", index=False)

print(f"Saved {len(centroids)} zone centroids")
print(centroids.head())