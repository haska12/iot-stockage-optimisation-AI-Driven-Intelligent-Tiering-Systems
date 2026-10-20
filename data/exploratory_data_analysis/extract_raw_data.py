import zipfile
import tqdm
import pandas as pd
from  pathlib import Path
 

path_raw_data="data/raw_data_ziped/Cloud_Disk_dataset.zip"
PREFIX = "Cloud_Disk_dataset/disk_load_data/"
COLUMN_NAMES = ['timestamp', 'read_IOPS', 'read_bandwidth', 'write_IOPS', 'write_bandwidth', 'disk_usage']
output_dir = Path("./data/raw_data")
import zipfile
import pandas as pd
from tqdm import tqdm

def get_data_from_zip_file(path_raw_data, data_limit=100):
    df_r = []
    total_rows = 0
    
    with zipfile.ZipFile(path_raw_data, "r") as zf:
        members = [m for m in zf.namelist() if m.startswith(PREFIX) and not m.endswith("/")]
        if not members:
            raise FileNotFoundError("No files found! Check ZIP path and prefix.")

        for member in tqdm(members, desc="Processing disks"):
            with zf.open(member) as f:
                df = pd.read_csv(f, header=None, names=COLUMN_NAMES)
                df['volume_id'] = member[len(PREFIX):].replace('/', '__')
                #df['timestamp'] = pd.to_datetime(df['timestamp'], unit='us')
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                df = df.sort_values('timestamp').reset_index(drop=True)
                
                remaining_rows = data_limit - total_rows
                
                if len(df) >= remaining_rows:
                    df_r.append(df.iloc[:remaining_rows])
                    break
                else:
                    df_r.append(df)
                    total_rows += len(df)

    return pd.concat(df_r, ignore_index=True) if df_r else pd.DataFrame(columns=COLUMN_NAMES)

if __name__ == "__main__":
    df=get_data_from_zip_file(path_raw_data,data_limit=10_000_000)        
    print(df.describe())
    df.to_parquet(output_dir/'raw_10M_data.parquet')
