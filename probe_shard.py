"""Quick probe to understand the tar shard structure and file sizes."""
import tarfile
import os
import sys

shard = "./local/test_GRD/shard-00000.tar"
print(f"Probing {shard} ({os.path.getsize(shard)/1e9:.1f} GB)")
print(f"Opening in streaming mode 'r|'...")
sys.stdout.flush()

count = 0
sample_ids = set()
with tarfile.open(shard, 'r|') as tar:
    for member in tar:
        count += 1
        base = os.path.basename(member.name)
        if '.' in base:
            sid = base.split('.', 1)[0]
            sample_ids.add(sid)
        
        if count <= 30:
            print(f"  [{count:4d}] {member.name:60s} size={member.size:>12,} bytes  isfile={member.isfile()}")
            sys.stdout.flush()
        
        if count == 30:
            print(f"\n  ... (showing first 30 members)")
            print(f"  Unique sample IDs so far: {sorted(sample_ids)[:10]}...")
            sys.stdout.flush()
        
        # Stop after reading enough to understand
        if count >= 100:
            print(f"\n  Stopped after {count} members. Unique samples: {len(sample_ids)}")
            print(f"  Sample IDs: {sorted(sample_ids)[:20]}")
            sys.stdout.flush()
            break

print(f"\nTotal members read: {count}, unique samples: {len(sample_ids)}")
