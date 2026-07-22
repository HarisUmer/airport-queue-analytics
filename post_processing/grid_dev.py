import cv2
import numpy as np

def order_points_clockwise(pts):
    pts = np.array(pts, dtype="float32")
    # find centroid
    c = np.mean(pts, axis=0)
    # compute angle
    angles = np.arctan2(pts[:,1] - c[1], pts[:,0] - c[0])
    idx = np.argsort(angles)
    pts = pts[idx]
    # roll so smallest sum (top-left) is first
    s = pts.sum(axis=1)
    i0 = np.argmin(s)
    return np.roll(pts, -i0, axis=0)


def create_grid_on_quad(quad_pts, rows, cols):
    """
    Create a grid on an arbitrary quadrilateral via bilinear interpolation.
    quad_pts: list of 4 points in any order; will be ordered CW from top-left.
    rows, cols: number of rows and columns of cells.
    Returns: grid points array of shape ((rows+1)*(cols+1), 2)
    and cells as list of 4-index tuples into the points array.
    """
    # order
    tl, tr, br, bl = order_points_clockwise(quad_pts)

    # precompute u, v parameters
    grid_pts = []
    for i in range(rows+1):
        v = i / rows
        for j in range(cols+1):
            u = j / cols
            # bilinear interp
            top = tl * (1-u) + tr * u
            bottom = bl * (1-u) + br * u
            pt = top * (1-v) + bottom * v
            grid_pts.append((int(pt[0]), int(pt[1])))

    # construct cells by indices
    cells = []
    def idx(i, j): return i*(cols+1) + j
    for i in range(rows):
        for j in range(cols):
            cells.append((
                idx(i,j), idx(i,j+1), idx(i+1,j+1), idx(i+1,j)
            ))

    return np.array(grid_pts), cells


def visualize_grid(quad_pts, grid_pts, cells, rows, cols, out="grid.png"):
    # blank
    img = np.zeros((800,1200,3), dtype=np.uint8)
    # draw quad
    pts = np.array(order_points_clockwise(quad_pts), np.int32)
    cv2.polylines(img, [pts], True, (0,0,255),3)
    # draw grid

    for cell in cells:
        poly = np.array([grid_pts[i] for i in cell], np.int32)
        cv2.polylines(img, [poly], True, (255,255,255),1)
    # save
    cv2.imwrite(out, img)
    print(f"Saved {out}")


