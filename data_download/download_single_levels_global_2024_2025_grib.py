import os

import cdsapi


dataset = "reanalysis-era5-single-levels"
request = {
    "product_type": ["reanalysis"],
    "variable": [
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "2m_temperature",
        "mean_sea_level_pressure",
    ],
    "year": ["2024", "2025"],
    "month": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12",
    ],
    "day": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12",
        "13", "14", "15",
        "16", "17", "18",
        "19", "20", "21",
        "22", "23", "24",
        "25", "26", "27",
        "28", "29", "30",
        "31",
    ],
    "time": ["00:00", "06:00", "12:00", "18:00"],
    "data_format": "grib",
    "download_format": "unarchived",
}

out_dir = os.path.join("my_data", "cds_grib")
os.makedirs(out_dir, exist_ok=True)
out_file = os.path.join(out_dir, "single_levels_global_2024_2025.grib")

print(f"Saving to: {out_file}")
client = cdsapi.Client()
client.retrieve(dataset, request, out_file)
print("Download completed")
