import webdataset as wds

url = "https://huggingface.co/datasets/orion-ai-lab/Kuro-Siwo-Webdataset/resolve/main/test_GRD/shard-00000.tar"
print(f"Streaming from {url}...")

try:
    # Use pipe: curl to ensure it uses HTTP streaming without downloading everything first
    dataset = wds.WebDataset(f"pipe:curl -s -L '{url}'").decode()
    
    count = 0
    for sample in dataset:
        count += 1
        print(f"Sample {count}: {sample.get('__key__')}")
        if 'flood_vv.npy' in sample:
            print(f"  VV shape: {sample['flood_vv.npy'].shape}")
        if count >= 3:
            break
            
    print("Success! HTTP Streaming works.")
except Exception as e:
    print(f"Error: {e}")
