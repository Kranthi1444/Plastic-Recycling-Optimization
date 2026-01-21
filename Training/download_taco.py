import pandas as pd
import requests
import os
from tqdm import tqdm

csv_file = "taco/images/all_image_urls.csv"
save_dir = "taco/images"
os.makedirs(save_dir, exist_ok=True)

df = pd.read_csv(csv_file)

# Flatten all columns, keep only strings starting with http
urls = []
for col in df.columns:
    col_data = df[col].dropna().astype(str)
    col_urls = col_data[col_data.str.startswith("http")]
    urls.extend(col_urls.tolist())

# Remove duplicates
urls = list(set(urls))
print(f"Found {len(urls)} unique URLs to download.")

# Download images
for url in tqdm(urls):
    img_name = os.path.basename(url.split("?")[0])
    save_path = os.path.join(save_dir, img_name)
    if os.path.exists(save_path):
        continue
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(r.content)
    except Exception as e:
        print(f"Failed to download {url}: {e}")

print(f"✅ Download completed. All images saved in {save_dir}")
