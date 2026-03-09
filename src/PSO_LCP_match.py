import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import random

# ---- ユーティリティ ----
def load_point_cloud(filename):
    pcd = o3d.io.read_point_cloud(filename)
    return np.asarray(pcd.points)

def apply_transform(points, R, t):
    return (R @ points.T).T + t

def rotation_matrix_from_euler(angles):
    rx, ry, rz = angles
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx),  np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                   [0, 1, 0],
                   [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz),  np.cos(rz), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx

# ---- LCP評価関数 ----
def lcp_score(source, target, threshold=0.01):
    tree = cKDTree(target)
    dists, _ = tree.query(source, k=1)
    return np.sum(dists < threshold)

# ---- PSO用の評価関数 ----
def evaluate_pose(particle, source, target):
    angles = particle[:3]
    t = particle[3:6]
    R = rotation_matrix_from_euler(angles)
    transformed = apply_transform(source, R, t)
    score = lcp_score(transformed, target)
    return -score  # maximize LCP -> minimize negative

# ---- PSOアルゴリズム ----
def pso_match(source, target, n_particles=30, iterations=50):
    dim = 6
    w = 0.5
    c1 = c2 = 1.5
    bounds = np.array([[-np.pi, np.pi]]*3 + [[-1, 1]]*3)

    particles = np.random.uniform(bounds[:, 0], bounds[:, 1], (n_particles, dim))
    velocities = np.zeros((n_particles, dim))
    pbest = particles.copy()
    pbest_scores = np.array([evaluate_pose(p, source, target) for p in particles])
    gbest = pbest[np.argmin(pbest_scores)]
    gbest_score = min(pbest_scores)

    for i in range(iterations):
        for j in range(n_particles):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            velocities[j] = w * velocities[j] + c1 * r1 * (pbest[j] - particles[j]) + c2 * r2 * (gbest - particles[j])
            particles[j] += velocities[j]
            particles[j] = np.clip(particles[j], bounds[:, 0], bounds[:, 1])

            score = evaluate_pose(particles[j], source, target)
            if score < pbest_scores[j]:
                pbest[j] = particles[j]
                pbest_scores[j] = score
                if score < gbest_score:
                    gbest = particles[j]
                    gbest_score = score
        print(f"Iteration {i+1}, Best Score: {-gbest_score}")

    return gbest, -gbest_score

# ---- 実行部分 ----
if __name__ == "__main__":
    cad = load_point_cloud("cad_model.ply")
    scan = load_point_cloud("scan_data.ply")

    best_pose, best_score = pso_match(cad, scan)

    # 変換適用
    R = rotation_matrix_from_euler(best_pose[:3])
    t = best_pose[3:6]
    transformed = apply_transform(cad, R, t)

    # 可視化
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(transformed)
    pcd1.paint_uniform_color([1, 0, 0])

    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(scan)
    pcd2.paint_uniform_color([0, 1, 0])

    o3d.visualization.draw_geometries([pcd1, pcd2])
