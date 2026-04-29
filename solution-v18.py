# flake8: noqa
import csv
import os
import time
import platform
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

INPUT_DIR = Path("/input/images")
OUTPUT_DIR = Path("/output")
#INPUT_DIR = Path("/path/to/autohdr_large_10000/images")
#OUTPUT_DIR = Path("/path/to/autohdr_large_10000/output/")
SUPPORTED = {".jpg", ".jpeg", ".png"}

# --- Phash settings ---
HASH_SIZE = 8
HASH_THRESHOLD = 12
ABSORPTION_THRESHOLD = 12       # tightened from 15
BRIGHT_PHASH_ABSORPTION_THRESHOLD = 15  # tightened from 18

# --- Bright singleton settings ---
BRIGHT_THRESHOLD = 180

# --- DINOv2 settings ---
SPLIT_GROUP_SIZE = 5
SPATIAL_THRESHOLD = 0.77
CLS_WEIGHT = 0.4
PATCH_WEIGHT = 0.6

# --- Two-tier splitting ---
FAST_SPLIT_MAX_SIZE = 19
FAST_SPLIT_THRESHOLD = 6
MAX_DINOV2_GROUP_SIZE = 50

# --- Timing ---
TOTAL_TIMEOUT_SECONDS = 6600  # 110 minutes

STAGE2_PCT = 0.65
STAGE3_NORMAL_PCT = 0.07
STAGE3_BRIGHT_PCT = 0.25
WRITE_PCT = 0.03

# --- General ---
NUM_WORKERS = (os.cpu_count() // 2) or 8


def log(msg):
    print(msg, flush=True)
    try:
        with open(OUTPUT_DIR / "logs.txt", "a") as f:
            f.write(msg + "\n")
    except:
        pass


def seconds_remaining(deadline):
    return max(0, deadline - time.time())


def format_mins(seconds):
    return f"{seconds/60:.1f}mins"


# ─── Union-Find ───────────────────────────────────────────────────────────────

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        px, py = self.find(x), self.find(y)
        if px == py:
            return
        if self.rank[px] < self.rank[py]:
            px, py = py, px
        self.parent[py] = px
        if self.rank[px] == self.rank[py]:
            self.rank[px] += 1


# ─── Auto-tune threshold ──────────────────────────────────────────────────────

def auto_tune_threshold(hash_matrix, image_count, target_ratio=3.6):
    target_groups = int(image_count / target_ratio)
    log(f"Auto-tuning threshold — target ~{target_groups} groups ({image_count} images / {target_ratio})")

    best_threshold = 12
    best_diff = float("inf")

    for threshold in range(6, 15):
        uf = UnionFind(len(hash_matrix))
        BATCH = 1000

        for batch_start in range(0, len(hash_matrix), BATCH):
            batch_end = min(batch_start + BATCH, len(hash_matrix))
            batch = hash_matrix[batch_start:batch_end]
            dists = np.sum(
                batch[:, None, :] ^ hash_matrix[None, :, :],
                axis=2
            )
            rows, cols = np.where(dists <= threshold)
            for r, c in zip(rows, cols):
                global_r = batch_start + r
                if global_r < c:
                    uf.union(global_r, c)

        roots = set(uf.find(i) for i in range(len(hash_matrix)))
        group_count = len(roots)

        group_sizes = defaultdict(int)
        for i in range(len(hash_matrix)):
            group_sizes[uf.find(i)] += 1
        oversized = sum(1 for s in group_sizes.values() if s > SPLIT_GROUP_SIZE)

        diff = abs(group_count - target_groups)
        log(f"  Threshold {threshold:2d}: {group_count:6d} groups, {oversized:4d} oversized, diff from target={diff}")

        if diff < best_diff:
            best_diff = diff
            best_threshold = threshold

    best_threshold = max(8, min(14, best_threshold))
    log(f"Auto-tuned threshold: {best_threshold}")
    return best_threshold


# ─── Stage 1: Perceptual Hashing ─────────────────────────────────────────────

def hash_chunk(args):
    chunk_paths, chunk_idx = args

    import os
    import time
    import numpy as np
    from PIL import Image, ImageOps
    import imagehash

    def wlog(msg):
        print(msg, flush=True)
        try:
            with open("/output/logs.txt", "a") as f:
                f.write(msg + "\n")
        except:
            pass

    wlog(f"Worker {chunk_idx} starting {len(chunk_paths)} images at {time.strftime('%H:%M:%S')}")
    chunk_start = time.time()

    hashes = []
    brightnesses = []

    for path in chunk_paths:
        try:
            image = Image.open(path).convert("RGB")
            small = image.resize((64, 64), Image.NEAREST)
            img_array = np.array(small)
            brightnesses.append(float(img_array.mean()))
            small_eq = ImageOps.equalize(small)
            h = imagehash.phash(small_eq, hash_size=8)
            hashes.append(h.hash.flatten().astype(np.uint8))
        except Exception as e:
            wlog(f"Worker {chunk_idx} error on {path}: {e} — using zero hash")
            hashes.append(np.zeros(64, dtype=np.uint8))
            brightnesses.append(0.0)

    elapsed = time.time() - chunk_start
    wlog(f"Worker {chunk_idx} done: {len(hashes)} hashes in {elapsed:.1f}s")
    return hashes, brightnesses


def compute_hashes(image_paths):
    log(f"Stage 1: Computing perceptual hashes with {NUM_WORKERS} workers...")
    start = time.time()

    chunk_size = max(1, len(image_paths) // NUM_WORKERS)
    chunks = [
        image_paths[i:i + chunk_size]
        for i in range(0, len(image_paths), chunk_size)
    ]

    log(f"Split {len(image_paths)} images into {len(chunks)} chunks of ~{chunk_size}")
    args = [(chunk, i) for i, chunk in enumerate(chunks)]

    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = pool.map(hash_chunk, args)

    all_hashes = []
    all_brightnesses = []
    for hashes, brightnesses in results:
        all_hashes.extend(hashes)
        all_brightnesses.extend(brightnesses)

    elapsed = time.time() - start
    log(f"Stage 1 complete in {elapsed:.1f}s ({format_mins(elapsed)})")
    return (
        np.array(all_hashes, dtype=np.uint8),
        np.array(all_brightnesses, dtype=np.float32)
    )


def cluster_hashes(hash_matrix, threshold):
    n = len(hash_matrix)
    log(f"Clustering {n} images with threshold {threshold} bits...")
    start = time.time()

    uf = UnionFind(n)
    BATCH = 1000

    for batch_start in range(0, n, BATCH):
        batch_end = min(batch_start + BATCH, n)
        batch = hash_matrix[batch_start:batch_end]

        dists = np.sum(
            batch[:, None, :] ^ hash_matrix[None, :, :],
            axis=2
        )

        rows, cols = np.where(dists <= threshold)

        for r, c in zip(rows, cols):
            global_r = batch_start + r
            if global_r < c:
                uf.union(global_r, c)

        if batch_start % 10000 == 0 and batch_start > 0:
            elapsed = time.time() - start
            log(f"  Clustered {batch_end}/{n} in {elapsed:.1f}s")

    elapsed = time.time() - start
    log(f"Clustering complete in {elapsed:.1f}s")
    return uf


def build_groups(uf, image_paths):
    groups = defaultdict(list)
    for i, path in enumerate(image_paths):
        root = uf.find(i)
        groups[root].append(path)
    return list(groups.values())


# ─── DINOv2 helpers ──────────────────────────────────────────────────────────

def dinov2_chunk(args):
    chunk_paths, chunk_idx = args

    import os
    import time
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoImageProcessor, AutoModel

    def wlog(msg):
        print(msg, flush=True)
        try:
            with open("/output/logs.txt", "a") as f:
                f.write(msg + "\n")
        except:
            pass

    torch.set_num_threads(2)
    wlog(f"DINOv2 worker {chunk_idx} starting {len(chunk_paths)} images at {time.strftime('%H:%M:%S')}")
    chunk_start = time.time()

    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov2-small",
        size={"height": 224, "width": 224}
    )
    model = AutoModel.from_pretrained("facebook/dinov2-small")
    model.eval()

    cls_embeddings = []
    patch_embeddings = []

    for path in chunk_paths:
        try:
            image = Image.open(path).convert("RGB")
            image = ImageOps.equalize(image)
            inputs = processor(images=image, return_tensors="pt")
            with torch.no_grad():
                outputs = model(**inputs)
                cls = outputs.last_hidden_state[:, 0, :]
                cls = cls / cls.norm(p=2, dim=-1, keepdim=True)
                cls_embeddings.append(cls.squeeze().detach().numpy())
                patches = outputs.last_hidden_state[:, 1:, :]
                patches = patches / patches.norm(p=2, dim=-1, keepdim=True)
                patch_embeddings.append(patches.squeeze().detach().numpy())
        except Exception as e:
            wlog(f"DINOv2 worker {chunk_idx} error on {path}: {e}")
            cls_embeddings.append(np.zeros(384))
            patch_embeddings.append(np.zeros((256, 384)))

    elapsed = time.time() - chunk_start
    wlog(f"DINOv2 worker {chunk_idx} done: {len(cls_embeddings)} images in {elapsed:.1f}s")
    return cls_embeddings, patch_embeddings


def get_dinov2_embeddings(image_paths):
    log(f"Computing DINOv2 embeddings for {len(image_paths)} images...")
    start = time.time()

    chunk_size = max(1, len(image_paths) // NUM_WORKERS)
    chunks = [
        image_paths[i:i + chunk_size]
        for i in range(0, len(image_paths), chunk_size)
    ]

    args = [(chunk, i) for i, chunk in enumerate(chunks)]

    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = pool.map(dinov2_chunk, args)

    all_cls = []
    all_patches = []
    for cls_embs, patch_embs in results:
        all_cls.extend(cls_embs)
        all_patches.extend(patch_embs)

    elapsed = time.time() - start
    log(f"DINOv2 embeddings complete in {elapsed:.1f}s")
    return np.array(all_cls), all_patches


def combined_similarity(cls_a, cls_b, patches_a, patches_b):
    cls_sim = float(np.dot(cls_a, cls_b))
    patch_sims = np.sum(patches_a * patches_b, axis=1)
    weights = 1.0 - patch_sims
    weights = weights / (weights.sum() + 1e-8)
    patch_sim = float(np.sum(patch_sims * weights))
    return (CLS_WEIGHT * cls_sim) + (PATCH_WEIGHT * patch_sim)


# ─── Stage 2: Two-tier splitting ─────────────────────────────────────────────

def fast_phash_split(group, hash_matrix, image_paths, threshold):
    path_to_idx = {p: i for i, p in enumerate(image_paths)}
    indices = [path_to_idx[p] for p in group]
    n = len(indices)

    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            dist = int(np.sum(hash_matrix[indices[i]] ^ hash_matrix[indices[j]]))
            if dist <= threshold:
                uf.union(i, j)

    sub_groups = defaultdict(list)
    for k, path in enumerate(group):
        root = uf.find(k)
        sub_groups[root].append(path)

    return list(sub_groups.values())


def split_group_with_dinov2(group_paths, cls_embeddings, patch_embeddings,
                             path_to_idx, spatial_threshold):
    indices = [path_to_idx[p] for p in group_paths]
    n = len(indices)

    distance_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sim = combined_similarity(
                cls_embeddings[indices[i]],
                cls_embeddings[indices[j]],
                patch_embeddings[indices[i]],
                patch_embeddings[indices[j]]
            )
            dist = 1 - sim
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist

    from sklearn.cluster import AgglomerativeClustering
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1 - spatial_threshold
    )
    sub_labels = clustering.fit_predict(distance_matrix)

    sub_groups = defaultdict(list)
    for path, label in zip(group_paths, sub_labels):
        sub_groups[label].append(path)

    return list(sub_groups.values())


def split_oversized_groups(groups, split_size, stage2_deadline,
                            hash_matrix, image_paths, brightnesses):
    medium_groups = [g for g in groups if split_size < len(g) <= FAST_SPLIT_MAX_SIZE]
    large_groups = sorted(
        [g for g in groups if len(g) > FAST_SPLIT_MAX_SIZE],
        key=len,
        reverse=True
    )
    normal = [g for g in groups if len(g) <= split_size]

    log(f"Found {len(medium_groups)} medium groups (8-{FAST_SPLIT_MAX_SIZE}) and {len(large_groups)} large groups (>{FAST_SPLIT_MAX_SIZE})")

    result_groups = list(normal)
    total_fast_splits = 0
    total_dinov2_splits = 0
    skipped = 0

    # --- Fast phash re-split for medium groups ---
    path_to_global_idx = {p: i for i, p in enumerate(image_paths)}
    escalated_to_dinov2 = []

    for group in medium_groups:
        sub_groups = fast_phash_split(group, hash_matrix, image_paths, FAST_SPLIT_THRESHOLD)
        if len(sub_groups) > 1:
            total_fast_splits += 1
            result_groups.extend(sub_groups)
        else:
            # Fast phash couldn't split — escalate to DINOv2 (catches door open/closed)
            escalated_to_dinov2.append(group)

    log(f"Fast phash split: {total_fast_splits}/{len(medium_groups)} medium groups split, {len(escalated_to_dinov2)} escalated to DINOv2 — {format_mins(seconds_remaining(stage2_deadline))} remaining")

    # Combine large groups + escalated medium groups, largest first
    dinov2_groups = sorted(
        large_groups + escalated_to_dinov2,
        key=len,
        reverse=True
    )

    if not dinov2_groups:
        log("No groups for DINOv2 splitting")
        return result_groups

    total_dinov2_images = sum(len(g) for g in dinov2_groups)
    log(f"DINOv2 splitting {len(dinov2_groups)} groups ({total_dinov2_images} images) — {format_mins(seconds_remaining(stage2_deadline))} budget")

    BATCH = 20
    seconds_per_image = None

    i = 0
    while i < len(dinov2_groups):
        if time.time() > stage2_deadline:
            remaining = len(dinov2_groups) - i
            log(f"  Stage 2 deadline reached — skipping {remaining} remaining groups")
            result_groups.extend(dinov2_groups[i:])
            skipped = remaining
            break

        batch = dinov2_groups[i:i + BATCH]

        # Cap each group at MAX_DINOV2_GROUP_SIZE — sample evenly across brightness
        capped_batch = []
        for group in batch:
            if len(group) > MAX_DINOV2_GROUP_SIZE:
                sorted_by_brightness = sorted(
                    group,
                    key=lambda p: brightnesses[path_to_global_idx[p]]
                )
                step = len(sorted_by_brightness) / MAX_DINOV2_GROUP_SIZE
                sampled = [sorted_by_brightness[int(k * step)] for k in range(MAX_DINOV2_GROUP_SIZE)]
                log(f"  Capped group of {len(group)} to {MAX_DINOV2_GROUP_SIZE} for DINOv2")
                capped_batch.append((group, sampled))
            else:
                capped_batch.append((group, group))

        batch_paths = [p for _, sampled in capped_batch for p in sampled]

        # Pre-flight check using measured speed
        if seconds_per_image is not None:
            estimated_time = len(batch_paths) * seconds_per_image
            time_remaining = seconds_remaining(stage2_deadline)
            if estimated_time > time_remaining:
                log(f"  Not enough time for next batch ({len(batch_paths)} images, ~{estimated_time:.0f}s needed, {time_remaining:.0f}s remaining) — stopping")
                result_groups.extend(dinov2_groups[i:])
                skipped = len(dinov2_groups) - i
                break

        batch_start_time = time.time()
        cls_embeddings, patch_embeddings = get_dinov2_embeddings(batch_paths)
        batch_elapsed = time.time() - batch_start_time

        if seconds_per_image is None:
            seconds_per_image = batch_elapsed / len(batch_paths)
            log(f"  Measured speed: {seconds_per_image:.3f}s per image on this server")

        path_to_idx = {p: j for j, p in enumerate(batch_paths)}

        for original_group, sampled_group in capped_batch:
            sub_groups = split_group_with_dinov2(
                sampled_group, cls_embeddings, patch_embeddings,
                path_to_idx, SPATIAL_THRESHOLD
            )

            if len(sub_groups) > 1:
                total_dinov2_splits += 1
                log(f"  Split group of {len(original_group)} into {[len(s) for s in sub_groups]}")

            # If group was capped, assign unsampled images to nearest sub-group by phash
            if len(original_group) > MAX_DINOV2_GROUP_SIZE:
                sampled_set = set(sampled_group)
                unsampled = [p for p in original_group if p not in sampled_set]
                for p in unsampled:
                    p_hash = hash_matrix[path_to_global_idx[p]]
                    best_dist = float("inf")
                    best_sub = 0
                    for si, sg in enumerate(sub_groups):
                        for sp in sg[:3]:
                            d = int(np.sum(hash_matrix[path_to_global_idx[sp]] ^ p_hash))
                            if d < best_dist:
                                best_dist = d
                                best_sub = si
                    sub_groups[best_sub].append(p)

            result_groups.extend(sub_groups)

        i += BATCH

    log(f"Stage 2: Fast splits={total_fast_splits}, DINOv2 splits={total_dinov2_splits}, skipped={skipped}, {format_mins(seconds_remaining(stage2_deadline))} remaining")
    return result_groups


# ─── Stage 3: Singleton absorption ───────────────────────────────────────────

def get_group_representative(group, brightnesses, path_to_idx):
    group_brightnesses = np.array([brightnesses[path_to_idx[p]] for p in group])
    avg_brightness = group_brightnesses.mean()
    closest_idx = int(np.argmin(np.abs(group_brightnesses - avg_brightness)))
    return group[closest_idx]


def get_cls_embeddings_only(image_paths):
    log(f"Computing DINOv2 CLS embeddings for {len(image_paths)} images...")
    start = time.time()

    chunk_size = max(1, len(image_paths) // NUM_WORKERS)
    chunks = [image_paths[i:i + chunk_size] for i in range(0, len(image_paths), chunk_size)]
    args = [(chunk, i) for i, chunk in enumerate(chunks)]

    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = pool.map(dinov2_chunk, args)

    all_cls = []
    for cls_embs, _ in results:
        all_cls.extend(cls_embs)

    elapsed = time.time() - start
    log(f"CLS embeddings done in {elapsed:.1f}s")
    return np.array(all_cls)


def absorb_singletons(groups, hashes, brightnesses, image_paths,
                      absorption_threshold, bright_threshold,
                      bright_phash_absorption_threshold,
                      normal_deadline, overall_deadline):
    path_to_idx = {p: i for i, p in enumerate(image_paths)}

    singletons = [g for g in groups if len(g) == 1]
    proper_groups = [g for g in groups if len(g) > 1]

    if not singletons:
        log("No singletons to absorb")
        return groups

    log(f"Stage 3: {len(singletons)} singletons, {len(proper_groups)} proper groups")

    bright_singletons = []
    normal_singletons = []
    for singleton in singletons:
        path = singleton[0]
        idx = path_to_idx[path]
        if brightnesses[idx] > bright_threshold:
            bright_singletons.append(path)
        else:
            normal_singletons.append(path)

    log(f"  {len(normal_singletons)} normal, {len(bright_singletons)} bright singletons")

    # Separate bright pairs from proper groups
    bright_pairs = []
    stable_groups = []
    for group in proper_groups:
        if (len(group) == 2 and
                all(brightnesses[path_to_idx[p]] > bright_threshold for p in group)):
            bright_pairs.append(group)
        else:
            stable_groups.append(group)

    log(f"  {len(bright_pairs)} bright pairs identified for absorption attempt")

    result_groups = [list(g) for g in stable_groups]

    # --- Pre-compute DINOv2 CLS for bright singletons + bright pair images + group reps ---
    dinov2_cls_map = {}
    if (bright_singletons or bright_pairs) and time.time() < overall_deadline:
        log("Pre-computing DINOv2 CLS embeddings...")

        group_reps = []
        for group in result_groups:
            rep = get_group_representative(group, brightnesses, path_to_idx)
            group_reps.append(rep)

        bright_pair_paths = [p for group in bright_pairs for p in group]

        all_paths_to_embed = list(set(bright_singletons + bright_pair_paths + group_reps))
        log(f"  Embedding {len(all_paths_to_embed)} images (singletons + pairs + reps)")

        cls_embeddings = get_cls_embeddings_only(all_paths_to_embed)

        for path, cls in zip(all_paths_to_embed, cls_embeddings):
            dinov2_cls_map[path] = cls

        log(f"  Pre-computation done — {format_mins(seconds_remaining(overall_deadline))} remaining")

    absorbed = 0
    kept = 0
    skipped_normal = 0
    skipped_bright = 0

    DINOV2_CLS_THRESHOLD = 0.70
    DINOV2_HIGH_CONFIDENCE = 0.85
    N_PHASH_CANDIDATES = 30

    # --- Normal singleton absorption (phash) ---
    for idx_s, path in enumerate(normal_singletons):
        if time.time() > normal_deadline:
            remaining = len(normal_singletons) - idx_s
            log(f"  Normal deadline reached — {remaining} kept as singletons")
            skipped_normal = remaining
            result_groups.extend([[p] for p in normal_singletons[idx_s:]])
            break

        s_idx = path_to_idx[path]
        singleton_hash = hashes[s_idx]

        best_dist = float("inf")
        best_group_idx = None

        for i, group in enumerate(result_groups):
            rep = get_group_representative(group, brightnesses, path_to_idx)
            rep_idx = path_to_idx[rep]
            dist = int(np.sum(hashes[rep_idx] ^ singleton_hash))
            if dist < best_dist:
                best_dist = dist
                best_group_idx = i

        if best_dist <= absorption_threshold:
            result_groups[best_group_idx].append(path)
            absorbed += 1
        else:
            result_groups.append([path])
            kept += 1

    # --- Bright singleton absorption (DINOv2 CLS with phash candidates) ---
    for idx_s, path in enumerate(bright_singletons):
        if time.time() > overall_deadline:
            remaining = len(bright_singletons) - idx_s
            log(f"  Overall deadline reached — {remaining} bright singletons kept")
            skipped_bright = remaining
            result_groups.extend([[p] for p in bright_singletons[idx_s:]])
            break

        s_idx = path_to_idx[path]
        singleton_hash = hashes[s_idx]

        # Phash top N candidates
        group_dists = []
        for i, group in enumerate(result_groups):
            rep = get_group_representative(group, brightnesses, path_to_idx)
            rep_idx = path_to_idx[rep]
            dist = int(np.sum(hashes[rep_idx] ^ singleton_hash))
            group_dists.append((dist, i))

        group_dists.sort(key=lambda x: x[0])
        top_candidates = group_dists[:N_PHASH_CANDIDATES]

        if path in dinov2_cls_map:
            s_cls = dinov2_cls_map[path]
            best_sim = -float("inf")
            best_group_idx = None

            for dist, group_idx in top_candidates:
                rep = get_group_representative(result_groups[group_idx], brightnesses, path_to_idx)
                if rep not in dinov2_cls_map:
                    continue
                rep_cls = dinov2_cls_map[rep]
                sim = float(np.dot(s_cls, rep_cls))

                if sim >= DINOV2_HIGH_CONFIDENCE:
                    best_sim = sim
                    best_group_idx = group_idx
                    break

                if sim > best_sim:
                    best_sim = sim
                    best_group_idx = group_idx

            if best_sim >= DINOV2_CLS_THRESHOLD and best_group_idx is not None:
                result_groups[best_group_idx].append(path)
                absorbed += 1
            else:
                result_groups.append([path])
                kept += 1
        else:
            # Fallback to phash
            best_dist, best_group_idx = top_candidates[0]
            if best_dist <= bright_phash_absorption_threshold:
                result_groups[best_group_idx].append(path)
                absorbed += 1
            else:
                result_groups.append([path])
                kept += 1

    # --- Bright pair absorption (both images must agree on same target group) ---
    pairs_absorbed = 0
    pairs_kept = 0

    for pair in bright_pairs:
        if time.time() > overall_deadline:
            log(f"  Overall deadline reached during bright pair absorption")
            result_groups.extend(bright_pairs[bright_pairs.index(pair):])
            break

        if not all(p in dinov2_cls_map for p in pair):
            result_groups.append(pair)
            pairs_kept += 1
            continue

        # Each image votes for its best group
        votes = []
        for path in pair:
            p_cls = dinov2_cls_map[path]
            best_sim = -float("inf")
            best_group_idx = None

            for i, group in enumerate(result_groups):
                rep = get_group_representative(group, brightnesses, path_to_idx)
                if rep not in dinov2_cls_map:
                    continue
                rep_cls = dinov2_cls_map[rep]
                sim = float(np.dot(p_cls, rep_cls))
                if sim > best_sim:
                    best_sim = sim
                    best_group_idx = i

            votes.append((best_group_idx, best_sim))

        # Both images must agree on the same group and both above threshold
        if (votes[0][0] == votes[1][0] and
                votes[0][0] is not None and
                votes[0][1] >= DINOV2_CLS_THRESHOLD and
                votes[1][1] >= DINOV2_CLS_THRESHOLD):
            result_groups[votes[0][0]].extend(pair)
            pairs_absorbed += 1
        else:
            result_groups.append(pair)
            pairs_kept += 1

    log(f"Stage 3: Absorbed {absorbed} singletons, kept {kept}")
    log(f"  Bright pairs: absorbed {pairs_absorbed}, kept {pairs_kept}")
    log(f"  Skipped normal={skipped_normal} bright={skipped_bright}")
    log(f"  Time remaining: {format_mins(seconds_remaining(overall_deadline))}")
    return result_groups


# ─── Output ───────────────────────────────────────────────────────────────────

def write_predictions(groups, out_path):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "group_id"])
        for group_id, group in enumerate(groups):
            for path in group:
                writer.writerow([os.path.basename(path), group_id])
    log(f"Wrote {sum(len(g) for g in groups)} predictions to {out_path}")


# ─── Diagnose ───────────────────────────────────────────────────────────────────

def diagnose(groups, image_paths, manifest_path):
    if not manifest_path.exists():
        log(f"No manifest found at {manifest_path} — skipping diagnosis")
        return

    reference_buckets = defaultdict(set)
    for row in csv.DictReader(open(manifest_path)):
        reference_buckets[row["group_id"]].add(row["filename"])
    reference = set(frozenset(v) for v in reference_buckets.values())

    predicted = set(frozenset(os.path.basename(p) for p in g) for g in groups)

    exact = 0
    over_split = 0
    over_merge = 0
    other = 0

    log("\n--- DIAGNOSIS ---\n")

    for ref_group in reference:
        if ref_group in predicted:
            exact += 1
            continue

        overlapping = [p for p in predicted if p & ref_group]

        if len(overlapping) > 1:
            over_split += 1
            log(f"OVER-SPLIT (ref size {len(ref_group)}):")
            log(f"  Reference: {sorted(ref_group)}")
            for p in overlapping:
                log(f"  Predicted chunk: {sorted(p)}")
            log("")
        elif len(overlapping) == 1:
            over_merge += 1
            p = overlapping[0]
            log(f"OVER-MERGED (ref size {len(ref_group)}, predicted size {len(p)}):")
            log(f"  Reference:  {sorted(ref_group)}")
            log(f"  Predicted:  {sorted(p)}")
            log("")
        else:
            other += 1
            log(f"NO OVERLAP (ref size {len(ref_group)}):")
            log(f"  Reference: {sorted(ref_group)}")
            log("")

    log(f"--- SUMMARY ---")
    log(f"Exact:       {exact}")
    log(f"Over-split:  {over_split}")
    log(f"Over-merged: {over_merge}")
    log(f"Other:       {other}")
    log(f"Total ref:   {len(reference)}")
    log(f"Score:       {exact/len(reference):.4f}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    overall_deadline = start + TOTAL_TIMEOUT_SECONDS

    log(f"=== SYSTEM INFO ===")
    log(f"CPU count: {os.cpu_count()}")
    log(f"NUM_WORKERS: {NUM_WORKERS}")
    log(f"Platform: {platform.platform()}")
    log(f"Machine: {platform.machine()}")
    log(f"Python: {platform.python_version()}")
    log(f"HASH_SIZE: {HASH_SIZE} ({HASH_SIZE*HASH_SIZE} bits)")
    log(f"HASH_THRESHOLD: {HASH_THRESHOLD} (before auto-tune)")
    log(f"ABSORPTION_THRESHOLD: {ABSORPTION_THRESHOLD}")
    log(f"BRIGHT_THRESHOLD: {BRIGHT_THRESHOLD}")
    log(f"BRIGHT_PHASH_ABSORPTION_THRESHOLD: {BRIGHT_PHASH_ABSORPTION_THRESHOLD}")
    log(f"SPLIT_GROUP_SIZE: {SPLIT_GROUP_SIZE}")
    log(f"FAST_SPLIT_MAX_SIZE: {FAST_SPLIT_MAX_SIZE}")
    log(f"FAST_SPLIT_THRESHOLD: {FAST_SPLIT_THRESHOLD}")
    log(f"MAX_DINOV2_GROUP_SIZE: {MAX_DINOV2_GROUP_SIZE}")
    log(f"SPATIAL_THRESHOLD: {SPATIAL_THRESHOLD}")
    log(f"TOTAL_TIMEOUT: {format_mins(TOTAL_TIMEOUT_SECONDS)}")
    log(f"STAGE2_PCT: {STAGE2_PCT}")
    log(f"STAGE3_NORMAL_PCT: {STAGE3_NORMAL_PCT}")
    log(f"STAGE3_BRIGHT_PCT: {STAGE3_BRIGHT_PCT}")
    log(f"WRITE_PCT: {WRITE_PCT}")
    log(f"===================")

    images = sorted([
        str(p) for p in INPUT_DIR.iterdir()
        if p.suffix.lower() in SUPPORTED
    ])
    log(f"Loaded {len(images)} images from {INPUT_DIR}")

    out_path = OUTPUT_DIR / "predictions.csv"

    # ── Stage 1 ──────────────────────────────────────────────────────────────
    stage1_start = time.time()
    hashes, brightnesses = compute_hashes(images)
    stage1_elapsed = time.time() - stage1_start
    log(f"Hash matrix shape: {hashes.shape}")
    log(f"Stage 1 hashing took {format_mins(stage1_elapsed)} — {format_mins(seconds_remaining(overall_deadline))} remaining")

    best_threshold = auto_tune_threshold(hashes, len(images))
    log(f"Using auto-tuned threshold: {best_threshold}")

    uf = cluster_hashes(hashes, best_threshold)
    groups = build_groups(uf, images)
    log(f"Stage 1 produced {len(groups)} groups")

    write_predictions(groups, out_path)
    log(f"Safety write after Stage 1 — {format_mins(seconds_remaining(overall_deadline))} remaining")

    if time.time() > overall_deadline:
        log("No time remaining after Stage 1 — exiting with Stage 1 predictions")
        log(f"Total time: {format_mins(time.time() - start)}")
        return

    remaining_after_stage1 = seconds_remaining(overall_deadline)
    log(f"Remaining after Stage 1: {format_mins(remaining_after_stage1)}")

    write_budget = remaining_after_stage1 * WRITE_PCT
    stage2_budget = remaining_after_stage1 * STAGE2_PCT
    stage3_normal_budget = remaining_after_stage1 * STAGE3_NORMAL_PCT
    stage3_bright_budget = remaining_after_stage1 * STAGE3_BRIGHT_PCT

    stage2_deadline = time.time() + stage2_budget
    normal_deadline = stage2_deadline + stage3_normal_budget
    bright_deadline = normal_deadline + stage3_bright_budget

    log(f"Time budgets:")
    log(f"  Stage 2 DINOv2:       {format_mins(stage2_budget)}")
    log(f"  Stage 3 normal phash: {format_mins(stage3_normal_budget)}")
    log(f"  Stage 3 bright phash: {format_mins(stage3_bright_budget)}")
    log(f"  Write buffer:         {format_mins(write_budget)}")

    # ── Stage 2 ──────────────────────────────────────────────────────────────
    groups = split_oversized_groups(
        groups, SPLIT_GROUP_SIZE, stage2_deadline,
        hashes, images, brightnesses
    )
    log(f"After Stage 2: {len(groups)} groups — {format_mins(seconds_remaining(overall_deadline))} remaining")

    write_predictions(groups, out_path)
    log(f"Safety write after Stage 2 — {format_mins(seconds_remaining(overall_deadline))} remaining")

    if time.time() > overall_deadline:
        log("No time remaining after Stage 2 — exiting with Stage 2 predictions")
        log(f"Total time: {format_mins(time.time() - start)}")
        return

    # ── Stage 3 ──────────────────────────────────────────────────────────────
    groups = absorb_singletons(
        groups,
        hashes, brightnesses,
        images,
        ABSORPTION_THRESHOLD,
        BRIGHT_THRESHOLD,
        BRIGHT_PHASH_ABSORPTION_THRESHOLD,
        normal_deadline,
        bright_deadline
    )
    log(f"After Stage 3: {len(groups)} groups — {format_mins(seconds_remaining(overall_deadline))} remaining")

    write_predictions(groups, out_path)
    log(f"Final write complete — {format_mins(seconds_remaining(overall_deadline))} remaining")

    elapsed = time.time() - start
    log(f"Total time: {elapsed:.1f}s ({format_mins(elapsed)})")

    # Uncomment this when needing to diagnose incorrect groupings. Set path to your manifest csv file to compare
    #MANIFEST_DIR = Path("/path/to/autohdr_large_10000/public_manifest.csv")
    #diagnose(groups, images, MANIFEST_DIR)


if __name__ == "__main__":
    main()