from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances

from .models import PersonCluster, TrackResult, VideoResult


def cluster_tracks(
    videos: list[VideoResult],
    target_embedding: np.ndarray,
    distance_threshold: float = 0.6,
) -> list[PersonCluster]:
    track_data: list[tuple[str, int, np.ndarray, TrackResult]] = []
    
    for video in videos:
        video_path = video.video_path
        for track in video.tracks:
            if track.representative_embedding is not None:
                track_data.append((
                    video_path,
                    track.track_id,
                    track.representative_embedding,
                    track,
                ))
    
    if not track_data:
        return []
    
    embeddings = np.array([t[2] for t in track_data], dtype=np.float32)
    
    if len(embeddings) == 1:
        video_path, track_id, emb, track = track_data[0]
        sim_to_target = float(np.dot(emb, target_embedding))
        return [
            PersonCluster(
                cluster_id=0,
                track_ids=[(video_path, track_id)],
                representative_embedding=emb,
                best_thumbnail_path=track.thumbnail_path,
                is_target=track.is_target,
                mean_similarity_to_target=sim_to_target,
                total_appearances=len(track.segments),
                video_count=1,
                max_quality=track.max_quality,
            )
        ]
    
    distances = cosine_distances(embeddings)
    
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="precomputed",
        linkage="average",
    )
    cluster_labels = clustering.fit_predict(distances)
    
    clusters_dict: dict[int, list[int]] = {}
    for idx, label in enumerate(cluster_labels):
        if label not in clusters_dict:
            clusters_dict[label] = []
        clusters_dict[label].append(idx)
    
    clusters: list[PersonCluster] = []
    for cluster_id, indices in clusters_dict.items():
        cluster_embeddings = embeddings[indices]
        cluster_tracks = [track_data[i] for i in indices]
        
        track_ids = [(vp, tid) for vp, tid, _, _ in cluster_tracks]
        
        qualities = [t[3].max_quality for t in cluster_tracks]
        best_idx = indices[np.argmax(qualities)]
        best_track = track_data[best_idx][3]
        
        cluster_emb = np.mean(cluster_embeddings, axis=0)
        norm = np.linalg.norm(cluster_emb)
        if norm > 0:
            cluster_emb = cluster_emb / norm
        
        similarities = [float(np.dot(emb, target_embedding)) for _, _, emb, _ in cluster_tracks]
        mean_sim = float(np.mean(similarities))
        
        total_appearances = sum(len(t[3].segments) for t in cluster_tracks)
        video_set = set(vp for vp, _, _, _ in cluster_tracks)
        
        is_target = mean_sim > 0.55 or any(t[3].is_target for t in cluster_tracks)
        
        clusters.append(
            PersonCluster(
                cluster_id=cluster_id,
                track_ids=track_ids,
                representative_embedding=cluster_emb,
                best_thumbnail_path=best_track.thumbnail_path,
                is_target=is_target,
                mean_similarity_to_target=mean_sim,
                total_appearances=total_appearances,
                video_count=len(video_set),
                max_quality=best_track.max_quality,
            )
        )
    
    clusters.sort(key=lambda c: c.mean_similarity_to_target, reverse=True)
    
    for i, cluster in enumerate(clusters):
        cluster.cluster_id = i
    
    return clusters


def assign_cluster_ids_to_tracks(
    videos: list[VideoResult],
    clusters: list[PersonCluster],
) -> None:
    cluster_map: dict[tuple[str, int], int] = {}
    for cluster in clusters:
        for video_path, track_id in cluster.track_ids:
            cluster_map[(video_path, track_id)] = cluster.cluster_id
    
    for video in videos:
        for track in video.tracks:
            key = (video.video_path, track.track_id)
            if key in cluster_map:
                track.cluster_id = cluster_map[key]
