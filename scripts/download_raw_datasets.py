#!/usr/bin/env python3
"""Download raw public Knowledge Graph and Multi-Hop GraphRAG datasets into `$CREST_DATA/_staging/`.

Uses concurrent HTTP-Range downloads and selective remote-ZIP extraction (ZIP32 & ZIP64)
to fetch only graph topology, entity/relation mappings, and QA splits (~760 MB total)
directly from HuggingFace Datasets and Stanford SNAP OGB repositories.
"""
from __future__ import annotations

import concurrent.futures
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.paths import DATA_ROOT

STAGE_ROOT = DATA_ROOT / "_staging"


def resolve_final_url_and_size(url: str) -> Tuple[str, int]:
    """Resolve HTTP 302 redirects and obtain total byte length via a 1-byte Range probe."""
    req = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.url
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.split("/")[-1])
        else:
            total = int(resp.headers.get("Content-Length", "0"))
    return final_url, total


def fetch_byte_range_chunk(url: str, start: int, end: int, retries: int = 6) -> bytes:
    """Fetch inclusive byte range [start, end] using curl with automatic retries."""
    expected = end - start + 1
    for attempt in range(retries):
        try:
            proc = subprocess.run(
                [
                    "curl", "-sS", "-f", "-L",
                    "--connect-timeout", "15",
                    "--max-time", "120",
                    "-A", "Mozilla/5.0",
                    "-r", f"{start}-{end}",
                    url,
                ],
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and len(proc.stdout) == expected:
                return proc.stdout
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed fetching range {start}-{end} from {url[:90]} after {retries} retries")


def download_range_parallel(
    url: str,
    start: int,
    end: int,
    workers: int = 16,
    chunk_bytes: int = 2 * 1024 * 1024,
    label: str = "",
) -> bytes:
    """Download [start, end] inclusive across concurrent HTTP Range connections."""
    total_len = end - start + 1
    if total_len <= 0:
        return b""
    if total_len <= 512 * 1024:
        return fetch_byte_range_chunk(url, start, end)

    cdn_url, _ = resolve_final_url_and_size(url)
    ranges = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + chunk_bytes - 1)
        ranges.append((cur, nxt))
        cur = nxt + 1

    t0 = time.perf_counter()
    out_chunks: List[bytes] = [b""] * len(ranges)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as pool:
        fut_to_idx = {
            pool.submit(fetch_byte_range_chunk, cdn_url, s, e): i
            for i, (s, e) in enumerate(ranges)
        }
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            out_chunks[idx] = fut.result()
    dt = max(1e-3, time.perf_counter() - t0)
    if label:
        print(f"  [RangeDL] {label}: {total_len/1e6:.2f} MB in {dt:.1f}s ({(total_len/1e6)/dt:.2f} MB/s)")
    return b"".join(out_chunks)


def download_full_file_parallel(url: str, dst: Path, workers: int = 16):
    if dst.exists() and dst.stat().st_size > 128:
        print(f"  [Skip existing] {dst.name} ({dst.stat().st_size/1e6:.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    cdn_url, total = resolve_final_url_and_size(url)
    assert total > 0, f"Could not determine size for {url}"
    data = download_range_parallel(cdn_url, 0, total - 1, workers=workers, label=dst.name)
    dst.write_bytes(data)


def parse_remote_zip_cd(url: str) -> Tuple[str, int, List[Dict]]:
    """Read Central Directory (ZIP32 & ZIP64) of a remote ZIP archive."""
    cdn_url, total = resolve_final_url_and_size(url)
    tail_len = min(total, 131072)
    tail = fetch_byte_range_chunk(cdn_url, total - tail_len, total - 1)
    eocd_idx = tail.rfind(b"PK\x05\x06")
    assert eocd_idx >= 0, f"EOCD not found in {url}"
    _, _, _, _, total_entries, cd_size, cd_offset, _ = struct.unpack("<4sHHHHIIH", tail[eocd_idx:eocd_idx + 22])

    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or total_entries == 0xFFFF:
        loc_idx = eocd_idx - 20
        _, _, z64_off, _ = struct.unpack("<4sIQI", tail[loc_idx:loc_idx + 20])
        z64 = fetch_byte_range_chunk(cdn_url, z64_off, z64_off + 55)
        total_entries, cd_size, cd_offset = struct.unpack("<QQQ", z64[32:56])

    cd = download_range_parallel(cdn_url, cd_offset, cd_offset + cd_size - 1, workers=8, label=f"{url.split('/')[-1]}:CD")
    entries = []
    pos = 0
    while pos < len(cd):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            break
        comp_method = struct.unpack("<H", cd[pos + 10:pos + 12])[0]
        comp_sz32, uncomp_sz32, fn_len, ex_len, cm_len = struct.unpack("<IIHHH", cd[pos + 20:pos + 34])
        off32 = struct.unpack("<I", cd[pos + 42:pos + 46])[0]
        fname = cd[pos + 46:pos + 46 + fn_len].decode("utf-8", "ignore")
        extra = cd[pos + 46 + fn_len:pos + 46 + fn_len + ex_len]

        uncomp_sz, comp_sz, local_off = uncomp_sz32, comp_sz32, off32
        if uncomp_sz32 == 0xFFFFFFFF or comp_sz32 == 0xFFFFFFFF or off32 == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                tag, esz = struct.unpack("<HH", extra[ep:ep + 4])
                edata = extra[ep + 4:ep + 4 + esz]
                ep += 4 + esz
                if tag == 0x0001:
                    zp = 0
                    if uncomp_sz32 == 0xFFFFFFFF:
                        uncomp_sz = struct.unpack("<Q", edata[zp:zp + 8])[0]
                        zp += 8
                    if comp_sz32 == 0xFFFFFFFF:
                        comp_sz = struct.unpack("<Q", edata[zp:zp + 8])[0]
                        zp += 8
                    if off32 == 0xFFFFFFFF:
                        local_off = struct.unpack("<Q", edata[zp:zp + 8])[0]
                        zp += 8
                    break

        entries.append({
            "name": fname,
            "method": comp_method,
            "comp_size": comp_sz,
            "uncomp_size": uncomp_sz,
            "local_offset": local_off,
        })
        pos += 46 + fn_len + ex_len + cm_len
    return cdn_url, total, entries


def extract_zip_entries_from_slice(buf: bytes, slice_start: int, selected: List[Dict], out_root: Path):
    """Unpack selected ZIP entries directly from a downloaded contiguous byte slice."""
    for ent in selected:
        if ent["name"].endswith("/"):
            continue
        rel_off = ent["local_offset"] - slice_start
        assert buf[rel_off:rel_off + 4] == b"PK\x03\x04", f"Bad local header for {ent['name']}"
        fn_len, ex_len = struct.unpack("<HH", buf[rel_off + 26:rel_off + 30])
        data_start = rel_off + 30 + fn_len + ex_len
        comp_data = buf[data_start:data_start + ent["comp_size"]]
        if ent["method"] == 0:
            raw = comp_data
        elif ent["method"] == 8:
            raw = zlib.decompress(comp_data, -15)
        else:
            raise ValueError(f"Unsupported zip method {ent['method']} on {ent['name']}")
        dst = out_root / ent["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)


def selective_extract_remote_zip(url: str, predicate, out_root: Path, workers: int = 16):
    """Coalesce matching remote ZIP entries into contiguous byte spans and extract to `out_root`."""
    cdn_url, total_sz, entries = parse_remote_zip_cd(url)
    entries_sorted = sorted(entries, key=lambda x: x["local_offset"])
    next_off = {}
    for i, e in enumerate(entries_sorted):
        next_off[e["name"]] = entries_sorted[i + 1]["local_offset"] if i + 1 < len(entries_sorted) else total_sz

    chosen = [e for e in entries_sorted if not e["name"].endswith("/") and predicate(e["name"])]
    if not chosen:
        raise RuntimeError(f"No entries matched in {url}")

    groups: List[Tuple[int, int, List[Dict]]] = []
    for e in chosen:
        s = e["local_offset"]
        e_end = min(next_off[e["name"]] - 1, s + 1024 + len(e["name"].encode()) + e["comp_size"])
        if groups and s - groups[-1][1] <= 2 * 1024 * 1024:
            gs, ge, gl = groups[-1]
            groups[-1] = (gs, max(ge, e_end), gl + [e])
        else:
            groups.append((s, e_end, [e]))

    for gi, (gs, ge, gl) in enumerate(groups):
        buf = download_range_parallel(
            cdn_url, gs, ge, workers=workers,
            label=f"{url.split('/')[-1]}[span {gi+1}/{len(groups)}, {len(gl)} files]",
        )
        extract_zip_entries_from_slice(buf, gs, gl, out_root)


def main():
    t0 = time.perf_counter()
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. ExplaGraphs (Official G-Retriever format: train/val/test.jsonl)
    if not (STAGE_ROOT / "explagraphs" / "train.jsonl").exists():
        print("\n=== [1/8] Downloading ExplaGraphs ===")
        for sp in ["val.jsonl", "test.jsonl", "train.jsonl"]:
            download_full_file_parallel(
                f"https://huggingface.co/datasets/CoShin/discrete_prompting_expla_graphs/resolve/main/{sp}",
                STAGE_ROOT / "explagraphs" / sp,
            )

    # 2. LongBench Multi-Hop QA (hotpotqa.jsonl, 2wikimqa.jsonl, musique.jsonl)
    if not (STAGE_ROOT / "longbench" / "data" / "musique.jsonl").exists():
        print("\n=== [2/8] Downloading LongBench (HotpotQA, 2WikiMQA, MuSiQue) ===")
        selective_extract_remote_zip(
            "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip",
            lambda name: any(k in name for k in ("hotpotqa.jsonl", "2wikimqa.jsonl", "musique.jsonl")),
            STAGE_ROOT / "longbench",
        )

    # 3. WebQSP (rmanluo/RoG-webqsp test shard)
    if not (STAGE_ROOT / "webqsp" / "test-00000.parquet").exists():
        print("\n=== [3/8] Downloading WebQSP (rmanluo/RoG-webqsp) ===")
        download_full_file_parallel(
            "https://huggingface.co/datasets/rmanluo/RoG-webqsp/resolve/main/data/test-00000-of-00002-9ee8d68f7d951e1f.parquet",
            STAGE_ROOT / "webqsp" / "test-00000.parquet",
        )

    # 4. CWQ (rmanluo/RoG-cwq test shard)
    if not (STAGE_ROOT / "cwq" / "test-00000.parquet").exists():
        print("\n=== [4/8] Downloading CWQ (rmanluo/RoG-cwq) ===")
        download_full_file_parallel(
            "https://huggingface.co/datasets/rmanluo/RoG-cwq/resolve/main/data/test-00000-of-00003-e62a559c5d2b56ca.parquet",
            STAGE_ROOT / "cwq" / "test-00000.parquet",
        )

    # 5. OGB-BioKG (93.8K entities, 5.09M triples)
    if not (STAGE_ROOT / "biokg" / "biokg" / "raw" / "triplet-type-list.csv.gz").exists():
        print("\n=== [5/8] Downloading OGB-BioKG ===")
        selective_extract_remote_zip(
            "http://snap.stanford.edu/ogb/data/linkproppred/biokg.zip",
            lambda name: name.startswith("biokg/mapping/") or name.startswith("biokg/raw/"),
            STAGE_ROOT / "biokg",
        )

    # 6. OGB-ArXiv (169.3K CS papers, 1.17M edges + titles/abstracts)
    if not (STAGE_ROOT / "arxiv" / "titleabs.tsv.gz").exists():
        print("\n=== [6/8] Downloading OGB-ArXiv ===")
        selective_extract_remote_zip(
            "http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip",
            lambda name: (name.startswith("arxiv/mapping/") or name.startswith("arxiv/raw/")) and "node-feat" not in name,
            STAGE_ROOT / "arxiv",
        )
        download_full_file_parallel(
            "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz",
            STAGE_ROOT / "arxiv" / "titleabs.tsv.gz",
        )

    # 7. OGB-WikiKG2 (2.50M Wikidata entities, 535 relations, 17.14M triples)
    if not (STAGE_ROOT / "wikikg2" / "wikikg-v2" / "raw" / "edge.csv.gz").exists():
        print("\n=== [7/8] Downloading OGB-WikiKG2 ===")
        selective_extract_remote_zip(
            "http://snap.stanford.edu/ogb/data/linkproppred/wikikg-v2.zip",
            lambda name: name.startswith("wikikg-v2/mapping/") or name.startswith("wikikg-v2/raw/"),
            STAGE_ROOT / "wikikg2",
        )

    # 8. OGB-Products (2.45M Amazon products, 61.86M co-purchase edges)
    if not (STAGE_ROOT / "products" / "products" / "raw" / "edge.csv.gz").exists():
        print("\n=== [8/8] Downloading OGB-Products ===")
        selective_extract_remote_zip(
            "http://snap.stanford.edu/ogb/data/nodeproppred/products.zip",
            lambda name: (name.startswith("products/mapping/") or name.startswith("products/raw/")) and "node-feat" not in name,
            STAGE_ROOT / "products",
        )

    print(f"\n=== ALL RAW DATA PACKAGES READY IN {STAGE_ROOT} ({time.perf_counter()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
