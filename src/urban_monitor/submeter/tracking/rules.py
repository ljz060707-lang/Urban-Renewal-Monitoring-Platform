"""Metric R4 matching, extracted without city inputs or dynamic work imports.

Constants preserve the inherited research matching protocol. No learned identity.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import geopandas as gpd
from ..application_contract import save as json_dump
SCIENTIFIC_STATUS = 'CANDIDATE_NOT_GROUND_TRUTH'
def safe_ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0

def compactness(geom: Polygon | MultiPolygon) -> float:
    p = float(geom.length)
    a = float(geom.area)
    return float(4.0 * math.pi * a / (p * p)) if p > 0 and a > 0 else 0.0

def geometry_hash(geom: Any) -> str:
    return hashlib.sha256(geom.wkb).hexdigest()

class RuleTracker:
    def __init__(self, epochs, output):
        self.blocks = ['APP']
        self.epochs = list(epochs)
        self.output = Path(output)
        self.r3_by_scene = {}
        self.scenes = {}

    def out_path(self, *parts):
        path = self.output.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _neighborhood_signature(geoms: list[Any], idx: int, max_neighbors: int = 5) -> tuple[np.ndarray, np.ndarray]:
        c = geoms[idx].centroid
        vals: list[tuple[float, float]] = []
        for j, g in enumerate(geoms):
            if j == idx:
                continue
            q = g.centroid
            dx = float(q.x - c.x)
            dy = float(q.y - c.y)
            d = math.hypot(dx, dy)
            if d <= 250.0:
                vals.append((d, math.atan2(dy, dx)))
        vals.sort(key=lambda x: x[0])
        vals = vals[:max_neighbors]
        distances = np.array([x[0] for x in vals], dtype=float)
        quadrants = np.array([0 if (-math.pi / 4 <= x[1] < math.pi / 4) else 1 if x[1] < 3 * math.pi / 4 else 2 if x[1] >= 3 * math.pi / 4 or x[1] < -3 * math.pi / 4 else 3 for x in vals], dtype=int)
        return distances, quadrants

    def _neighborhood_consistency(self, source_geoms: list[Any], target_geoms: list[Any], i: int, j: int) -> float:
        return self._signature_consistency(self._neighborhood_signature(source_geoms,i),self._neighborhood_signature(target_geoms,j))

    @staticmethod
    def _signature_consistency(first,second):
        d1,q1=first;d2,q2=second
        if len(d1) == 0 and len(d2) == 0:
            return 1.0
        k = min(len(d1), len(d2))
        dist_score = 0.0 if k == 0 else math.exp(-float(np.mean(np.abs(np.log((d1[:k] + 2.0) / (d2[:k] + 2.0))))))
        quad_score = 0.0
        if k:
            quad_score = float(np.mean(q1[:k] == q2[:k]))
        return float(0.7 * dist_score + 0.3 * quad_score)

    @staticmethod
    def _point_signature(points,tree,idx):
        x,y=points[idx];values=[]
        for j in sorted(tree.query_ball_point(points[idx],250.00000001)):
            if j==idx:continue
            dx=float(points[j][0]-x);dy=float(points[j][1]-y);distance=math.hypot(dx,dy)
            if distance<=250.0:values.append((distance,math.atan2(dy,dx)))
        values.sort(key=lambda v:v[0]);values=values[:5]
        distances=np.array([v[0] for v in values],dtype=float)
        quadrants=np.array([0 if (-math.pi/4<=v[1]<math.pi/4) else 1 if v[1]<3*math.pi/4 else 2 if v[1]>=3*math.pi/4 or v[1]<-3*math.pi/4 else 3 for v in values],dtype=int)
        return distances,quadrants

    def _edge_candidates(self, source: gpd.GeoDataFrame, target: gpd.GeoDataFrame, scene: Scene, from_date: str, to_date: str) -> list[dict[str, Any]]:
        source_geoms = list(source.geometry)
        target_geoms = list(target.geometry)
        if not source_geoms or not target_geoms:return []
        from scipy.spatial import cKDTree
        source_centroids=[g.centroid for g in source_geoms]
        target_centroids=[g.centroid for g in target_geoms]
        source_points=np.array([(c.x,c.y) for c in source_centroids]);target_points=np.array([(c.x,c.y) for c in target_centroids])
        source_tree=cKDTree(source_points);target_tree=cKDTree(target_points)
        source_ids=list(source.r3_object_id);target_ids=list(target.r3_object_id)
        source_signatures={};target_signatures={}
        # Coordinates already share an explicit metre CRS; no city latitude.
        sx = sy = 0.0
        uncertainty = float("inf")
        by_source={};by_target={}
        for i, a in enumerate(source_geoms):
            ca = source_centroids[i]
            # No admissible rule radius exceeds 180 m. Sort indices to retain
            # the historical tie order exactly, including equal-score edges.
            for j in sorted(target_tree.query_ball_point(source_points[i],180.00000001)):
                b=target_geoms[j]
                cb = target_centroids[j]
                dx = float(cb.x - ca.x - sx)
                dy = float(cb.y - ca.y - sy)
                dist = math.hypot(dx, dy)
                scale = max(8.0, math.sqrt(max(float(a.area), float(b.area))))
                radius = min(180.0, max(25.0, 2.5 * scale))
                if dist > radius:
                    continue
                inter = float(a.intersection(b).area)
                iou = safe_ratio(inter, float(a.union(b).area))
                area_ratio = min(float(a.area), float(b.area)) / max(float(a.area), float(b.area), 1e-9)
                shape_score = 1.0 - min(1.0, abs(compactness(a) - compactness(b)) * 4.0)
                if i not in source_signatures:source_signatures[i]=self._point_signature(source_points,source_tree,i)
                if j not in target_signatures:target_signatures[j]=self._point_signature(target_points,target_tree,j)
                neigh = self._signature_consistency(source_signatures[i],target_signatures[j])
                distance_score = math.exp(-dist / max(10.0, scale))
                # Give actual footprint overlap and the local landmark
                # ordering more weight than centroid distance alone.  This is
                # the protection against a nearby north/south neighbour
                # winning solely because its centroid is a few pixels closer.
                score = float(0.22 * distance_score + 0.30 * iou + 0.16 * area_ratio + 0.10 * shape_score + 0.22 * neigh)
                row = {
                        "source_index": i,
                        "target_index": j,
                        "source_object_id": source_ids[i],
                        "target_object_id": target_ids[j],
                        "distance_m": dist,
                        "iou": iou,
                        "area_ratio": area_ratio,
                        "shape_score": shape_score,
                        "local_neighborhood_consistency": neigh,
                        "alignment_uncertainty_px": uncertainty,
                        "score": score,
                    }
                if score>=.30:
                    for table,key in [(by_source,i),(by_target,j)]:
                        values=table.setdefault(key,[]);values.append(row)
                        values.sort(key=lambda x:x['score'],reverse=True)
                        del values[4:]
        # Keep the graph bounded.  All retained candidates are still emitted,
        # but distant/weak alternatives cannot turn every large component
        # into an artificial split/merge cloud.
        target_keep={id(row) for values in by_target.values() for row in values}
        rows=[row for values in by_source.values() for row in values if id(row) in target_keep]
        return sorted(rows,key=lambda row:(row['source_index'],row['target_index']))

    def run_tracking(self) -> None:  # noqa: C901
        all_objects: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        for block in self.blocks:
            date_gdfs = [self.r3_by_scene[(block, date)] for date in self.epochs]
            local_object_tracks: dict[str, str] = {}
            next_track = 1
            for date, gdf in zip(self.epochs, date_gdfs):
                for _, row in gdf.iterrows():
                    oid = str(row.r3_object_id)
                    if oid not in local_object_tracks:
                        local_object_tracks[oid] = f"TRK_R4_{block}_{next_track:06d}"
                        next_track += 1
                    all_objects.append(
                        {
                            "block_id": block,
                            "actual_date": date,
                            "r3_object_id": oid,
                            "source_object_id": row.source_object_id,
                            "area_m2": float(row.geometry.area),
                            "perimeter_m": float(row.geometry.length),
                            "geometry_hash": geometry_hash(row.geometry),
                            "centroid_x": float(row.geometry.centroid.x),
                            "centroid_y": float(row.geometry.centroid.y),
                            "instance_status": row.instance_status,
                            "track_id": local_object_tracks[oid],
                            "scientific_status": SCIENTIFIC_STATUS,
                        }
                    )
                if date == self.epochs[0]:
                    continue
                prev_date = self.epochs[self.epochs.index(date) - 1]
                prev = self.r3_by_scene[(block, prev_date)]
                curr = gdf
                candidates = self._edge_candidates(
                    prev,
                    curr,
                    self.scenes[(block, prev_date)],
                    prev_date,
                    date,
                )
                by_source: dict[int, list[dict[str, Any]]] = {}
                by_target: dict[int, list[dict[str, Any]]] = {}
                for edge in candidates:
                    by_source.setdefault(int(edge["source_index"]), []).append(edge)
                    by_target.setdefault(int(edge["target_index"]), []).append(edge)
                # R3 computed these before populating the dictionaries.  That
                # made every propagation lookup empty and silently disabled
                # temporal continuity.  This is the sole R4 change.
                source_best = {
                    index: max(values, key=lambda item: item["score"])
                    for index, values in by_source.items()
                }
                target_best = {
                    index: max(values, key=lambda item: item["score"])
                    for index, values in by_target.items()
                }
                for edge in candidates:
                    source_edges = by_source[edge["source_index"]]
                    target_edges = by_target[edge["target_index"]]
                    source_sorted = sorted(source_edges, key=lambda item: item["score"], reverse=True)
                    target_sorted = sorted(target_edges, key=lambda item: item["score"], reverse=True)
                    gap_source = source_sorted[0]["score"] - (source_sorted[1]["score"] if len(source_sorted) > 1 else 0.0)
                    gap_target = target_sorted[0]["score"] - (target_sorted[1]["score"] if len(target_sorted) > 1 else 0.0)
                    relation = "1_TO_1"
                    if len(source_edges) > 1 and len(target_edges) > 1:
                        relation = "AMBIGUOUS_SPLIT_MERGE"
                    elif len(source_edges) > 1:
                        relation = "1_TO_N"
                    elif len(target_edges) > 1:
                        relation = "N_TO_1"
                    conflict = bool(
                        edge["local_neighborhood_consistency"] < 0.45
                        and (gap_source < 0.08 or gap_target < 0.08)
                    )
                    if conflict:
                        relation = "IDENTITY_CONFLICT"
                    out_edge = dict(edge)
                    out_edge.update(
                        {
                            "block_id": block,
                            "from_date": prev_date,
                            "to_date": date,
                            "relation": relation,
                            "identity_conflict": conflict,
                            "candidate_count_from_source": len(source_edges),
                            "candidate_count_to_target": len(target_edges),
                            "score_gap_source": gap_source,
                            "score_gap_target": gap_target,
                            "mutual_best": bool(
                                source_best.get(edge["source_index"]) is edge
                                and target_best.get(edge["target_index"]) is edge
                            ),
                            "scientific_status": SCIENTIFIC_STATUS,
                        }
                    )
                    edges.append(out_edge)
                # Only a mutual, sufficiently supported link propagates an ID.
                # All other links remain in the explicit edge table.
                for edge in candidates:
                    mutual_best = (
                        source_best.get(edge["source_index"]) is edge
                        and target_best.get(edge["target_index"]) is edge
                    )
                    source_edges = by_source[edge["source_index"]]
                    decisive_geometry = (
                        edge["iou"] >= 0.15
                        and edge["local_neighborhood_consistency"] >= 0.45
                    )
                    decisive_margin = (
                        edge["score"]
                        - (
                            sorted(source_edges, key=lambda item: item["score"], reverse=True)[1]["score"]
                            if len(source_edges) > 1
                            else 0.0
                        )
                    ) >= 0.05
                    if not (mutual_best and edge["score"] >= 0.35 and (decisive_geometry or decisive_margin)):
                        continue
                    source_oid = str(prev.iloc[edge["source_index"]].r3_object_id)
                    target_oid = str(curr.iloc[edge["target_index"]].r3_object_id)
                    source_track = local_object_tracks.get(source_oid)
                    if source_track:
                        local_object_tracks[target_oid] = source_track
            for row in all_objects:
                if row["block_id"] == block:
                    row["track_id"] = local_object_tracks.get(row["r3_object_id"], row["track_id"])
        self.track_objects = pd.DataFrame(all_objects)
        self.track_edges = pd.DataFrame(edges)
        self.track_objects.to_csv(self.out_path("04_Tracking", "R4_TRACKING_OBJECTS.csv"), index=False, encoding="utf-8-sig")
        self.track_edges.to_csv(self.out_path("04_Tracking", "R4_TRACKING_EDGES.csv"), index=False, encoding="utf-8-sig")
        json_dump(
            self.out_path("04_Tracking", "TRACKING_RECEIPT.json"),
            {
                "status": "COMPLETED_R4_TRACKING_ONLY_CANDIDATE",
                "change_scope": "TRACKING_ONLY",
                "r3_propagation_order_bug_fixed": True,
                "mutual_best_required": True,
                "non_mutual_links_remain_explicit": True,
                "forced_nearest_neighbor_ids": False,
                "scientific_status": SCIENTIFIC_STATUS,
            },
        )
