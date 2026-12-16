"""
Download NASA C-MAPSS Turbofan Engine Degradation Dataset
"""
import urllib.request
import zipfile
import os

def download_cmapss_data():
    """Download and extract NASA C-MAPSS dataset"""
    
    data_dir = 'data'
    url = 'https://data.nasa.gov/docs/legacy/CMAPSSData.zip'
    filename = 'CMAPSSData.zip'
    filepath = os.path.join(data_dir, filename)
    
    # Create the data folder if it does not exist yet
    os.makedirs(data_dir, exist_ok=True)
    
    print("Downloading NASA C-MAPSS dataset...")
    print(f"URL: {url}")
    
    # Download
    if not os.path.exists(filepath):
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"✓ Downloaded to {filepath}")
        except Exception as e:
            # If the link does not work (NASA may change or remove it):
            # 1. Search for "NASA Prognostics Data Repository C-MAPSS"
            #    (or "CMAPSSData" on Kaggle) and download CMAPSSData.zip by hand.
            # 2. Put the zip in the data/ folder (data/CMAPSSData.zip).
            # 3. Run this script again: it will skip the download and extract the zip.
            print(f"✗ Download failed: {e}")
            print("  The link may have changed. Download CMAPSSData.zip manually,")
            print(f"  put it in '{data_dir}/' and run this script again.")
            return
    else:
        print(f"✓ File already exists: {filepath}")
    
    # Extract
    print("Extracting files...")
    with zipfile.ZipFile(filepath, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    print("✓ Extraction complete!")
    
    # List extracted files
    print("\nExtracted files:")
    for file in os.listdir(data_dir):
        if file.endswith('.txt'):
            print(f"  - {file}")

if __name__ == "__main__":
    download_cmapss_data()
