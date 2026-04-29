# code-challenge-solution
Showcasing solution for grouping HDR brackets

Explanation of solution stages, explained below how to run

## Prereqs before running

### Create python virtual envrionment
In this root of this repo, run
```
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Non-containerized run - Change solution file to point to your image folder
If running this solution directly on your machine (non-containerized run),
you need to set the INPUT_DIR varible in `solution-v18.py` 
with the path of your image folder, and OUTPUT_DIR to the folder where you want to store predictions.csv

### Containerized run - Build docker image
```
cd ~/path-to-root-of-this-repo
docker build --platform linux/amd64 -t my-solution:v1 .
```


## To Run
After completing prereqs:

### Directly from your machine
```
cd ~/path-to-root-of-this-repo
python solution-v18.py
```

### Containerized run
```
cd ~/path-to-root-of-this-repo
docker run --platform linux/amd64 \
  --network none \
  -v ~/path-to-image-folder:/input/images:ro \
  -v /tmp/autohdr-output:/output \
  my-solution:v1
```

## What this solution is doing

### Stage 1: Perceptual Hashing + Auto-tuned Clustering

Every image is resized to 64×64, histogram-equalised, and converted to a perceptual hash (phash). This gives a 64-bit fingerprint that captures the structural content of the image independent of brightness. Hashes are computed in parallel across the available CPU workers of the machine being ran with.

Before clustering, the pipeline tests thresholds from 6 to 14 bits and selects the one that produces a group count closest to the expected ratio of 3.6 images per group (This was the estimated average group size of the different datasets I was given. Tuning this might actually give more accurate results, but I haven't tried yet).

Images whose hashes fall within the chosen hamming distance threshold are merged into the same group using a Union-Find data structure.

### Stage 2: Two-tier DINOv2 Splitting

Stage 1 phashing intentionally merges aggressively since it's better to over-merge at this stage and correct later than to miss genuine matches. Stage 2 then breaks apart groups that are too large to be a single HDR bracket. (Kind of hacky, but works to get a more accurate score).

**Fast phash re-split:** Medium-sized groups (8–19 images) are first re-clustered using a stricter phash threshold. Groups that split cleanly are resolved immediately without needing DINOv2, this is to have a faster overall solution, with less images needing to be processed by DINOv2. Groups that resist splitting, like for example, the door-open vs door-closed scenes that look identical to phash, are moved to be processed by DINOv2. 

**DINOv2 semantic splitting:** Large groups (20+ images) and escalated medium groups are processed through DINOv2-small, a vision transformer that produces semantic embeddings. A combined similarity score is computed using both the CLS token (global scene understanding, 40% weight) and patch token comparisons (spatial detail, 60% weight), with patch weights biased towards regions where images differ most (this solves the door open vs door closed edge cases). Agglomerative clustering on the resulting distance matrix then splits groups into distinct sub-groups.

Groups are processed largest-first to maximise the impact of the time budget. A pre-flight time estimator measures inference speed on the first batch and uses that to skip batches that would exceed the stage deadline.

### Stage 3: Singleton & Bright Pair Absorption

After splitting, some images end up as singletons (groups of one), because they were too visually distinct from their bracket siblings to survive the strict splitting thresholds. These are most commonly the most overexposed frame in a bracket, which after histogram equalisation still looks different enough to be separated.

**Normal singleton absorption:** Non-bright singletons are compared against all group representatives using phash hamming distance and absorbed into the nearest group if within new threshold.

**Bright singleton absorption:** Overexposed singletons (mean brightness > 180) are handled differently. DINOv2 CLS embeddings are pre-computed for all bright singletons and one brightness-representative image per group in a single parallel pass. Each singleton is then compared against its top 30 phash candidates using DINOv2 CLS cosine similarity, and absorbed into the highest-scoring group above a 0.65 threshold. An early-exit optimisation stops checking candidates once a high-confidence match (>0.85) is found.

**Bright pair absorption:** This was recently added for extra accuracy. It was found that there were also groups of birght pairs that got split from their correct group. Groups of exactly two overexposed images are now also candidates for absorption. Both images must independently vote for the same target group and both must exceed the similarity threshold before the pair is absorbed.

The bright absorption is the edge case that I'm still stuck on. The problem I'm facing is that even with processing these images through DINOv2, some are getting higher similarity scores to incorrect groups compared to their correct group. The brightness in some of these images is 250+ meaning they don't have much information that signals similarity to their correct group.

### Dynamic Time Budgeting

The pipeline operates under a hard timeout. Rather than fixed time limits per stage, each stage after phashing receives a percentage of the remaining time after Stage 1 completes. This means the budget automatically adapts to however long phashing took on a given server. Safety writes after each stage ensure that the best available predictions are always on disk even if the container is killed mid-run. This was implemented due to not having stdout logs at my disposal. Having logs would have meant a more accurate assessment of the time taking at each stage of the pipeline. 

