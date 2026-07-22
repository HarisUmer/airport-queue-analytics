import cv2
import numpy as np
import json
from autodistill.detection import CaptionOntology
from autodistill_grounding_dino import GroundingDINO
from collections import defaultdict
import math
import csv
import sys
import supervision as sv

# Global variables
points = []
drawing = False
finished = False
QUEUE_AREA = []
total_time_spent = defaultdict(float)
queue_density_sum = defaultdict(float)
queue_frames = defaultdict(int)
has_bag = defaultdict(bool)
fps = None  # Will be initialized when we open the video
BAG_CLASS_ID = 1

def draw_queue_area_on_frame(video_path):
    """
    Interactive function to draw queue area on the first frame of the video.
    Returns the 4 points of the queue area.
    """
    global points, drawing, finished
    
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read video.")
        return None
    
    # Resize frame if needed
    width, height = frame.shape[1], frame.shape[0]
    if width > 640 or height > 480:
        frame = cv2.resize(frame, (640 * 2, 640), interpolation=cv2.INTER_LINEAR)
    
    # Create window and set mouse callback
    cv2.namedWindow("Draw Queue Area")
    cv2.setMouseCallback("Draw Queue Area", draw_polygon, frame.copy())
    
    print("Instructions:")
    print("1. Left click to add points (4 points needed)")
    print("2. Right click to finish drawing")
    print("3. Press 'r' to reset points")
    print("4. Press 'q' to quit")
    
    points = []
    drawing = False
    finished = False
    
    while True:
        display_frame = frame.copy()
        
        # Draw existing points
        for i, point in enumerate(points):
            cv2.circle(display_frame, point, 5, (0, 255, 0), -1)
            cv2.putText(display_frame, str(i+1), (point[0]+10, point[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw lines between points
        if len(points) > 1:
            for i in range(len(points) - 1):
                cv2.line(display_frame, points[i], points[i+1], (0, 255, 0), 2)
        
        # Close the polygon if we have 4 points
        if len(points) == 4:
            cv2.line(display_frame, points[-1], points[0], (0, 255, 0), 2)
            cv2.putText(display_frame, "Queue area complete! Press any key to continue", 
                       (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Draw Queue Area", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("Quitting...")
            break
        elif key == ord('r'):
            points = []
            drawing = False
            finished = False
            print("Points reset. Draw again...")
        elif (key != 255) and len(points) == 4:  # Any key pressed and we have 4 points
            break
        elif finished and len(points) == 4:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if len(points) == 4:
        print(f"Queue area points: {points}")
        return points
    else:
        print("Failed to draw queue area. Using default coordinates.")
        return [(567, 638), (286, 490), (861, 222), (1026, 280)]

# Function to calculate equally spaced points along a line
def divide_line(point1, point2, divisions):
    points = []
    for i in range(divisions + 1):
        t = i / divisions
        x = int(point1[0] + t * (point2[0] - point1[0]))
        y = int(point1[1] + t * (point2[1] - point1[1]))
        points.append((x, y))
    return points

def order_points_clockwise(pts):
    """
    Order points in clockwise order starting from top-left.
    Uses bilinear interpolation approach for better grid generation.
    """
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

def create_rectangular_grid(roi_points, rows, cols):
    """
    Create a rectangular grid within the ROI area using bilinear interpolation.
    roi_points should be 4 points defining a rectangle/quadrilateral.
    rows: number of rows in the grid
    cols: number of columns in the grid
    
    Returns a dictionary containing:
    - grid_cells: 2D matrix where each element contains the 4 corners of the grid cell
    - grid_points: array of all grid points
    - cells: list of cell indices
    """
    if len(roi_points) != 4:
        raise ValueError("ROI must have exactly 4 points (quadrilateral).")

    print(f"Creating {rows}x{cols} grid using bilinear interpolation...")
    print(f"Input points: {roi_points}")
    
    # Order points clockwise starting from top-left
    ordered_points = order_points_clockwise(roi_points)
    tl, tr, br, bl = ordered_points
    print(f"Ordered points: TL={tl}, TR={tr}, BR={br}, BL={bl}")

    # Create grid points using bilinear interpolation
    grid_points = []
    for i in range(rows + 1):
        v = i / rows
        for j in range(cols + 1):
            u = j / cols
            # Bilinear interpolation
            top = tl * (1-u) + tr * u
            bottom = bl * (1-u) + br * u
            pt = top * (1-v) + bottom * v
            grid_points.append((int(pt[0]), int(pt[1])))
    
    grid_points = np.array(grid_points)
    print(f"Created {len(grid_points)} grid points")

    # Construct cells by indices
    cells = []
    def idx(i, j): 
        return i * (cols + 1) + j
    
    for i in range(rows):
        for j in range(cols):
            cells.append((
                idx(i, j), idx(i, j+1), idx(i+1, j+1), idx(i+1, j)
            ))

    # Create structured grid_cells matrix
    grid_cells = []
    cell_id = 1
    
    print(f"Rectangular Grid Initialization ({rows}x{cols}):")
    for i in range(rows):
        row_cells = []
        for j in range(cols):
            # Get the four corners of each cell
            cell_indices = cells[i * cols + j]
            top_left = grid_points[cell_indices[0]]
            top_right = grid_points[cell_indices[1]]
            bottom_right = grid_points[cell_indices[2]]
            bottom_left = grid_points[cell_indices[3]]
            
            # Store cell information
            cell_info = {
                'cell_id': cell_id,
                'row': i,
                'col': j,
                'top_left': tuple(top_left),
                'top_right': tuple(top_right),
                'bottom_left': tuple(bottom_left),
                'bottom_right': tuple(bottom_right),
                'center': (
                    (top_left[0] + top_right[0] + bottom_left[0] + bottom_right[0]) // 4,
                    (top_left[1] + top_right[1] + bottom_left[1] + bottom_right[1]) // 4
                )
            }
            row_cells.append(cell_info)
            
            print(f"Cell ({i}, {j}) [ID:{cell_id}]: TL={top_left}, TR={top_right}, BL={bottom_left}, BR={bottom_right}")
            cell_id += 1
        grid_cells.append(row_cells)

    # Create vertical and horizontal lines for visualization
    vertical_lines = []
    for j in range(cols + 1):
        for i in range(rows):
            start_idx = idx(i, j)
            end_idx = idx(i + 1, j)
            vertical_lines.append([grid_points[start_idx], grid_points[end_idx]])

    horizontal_lines = []
    for i in range(rows + 1):
        for j in range(cols):
            start_idx = idx(i, j)
            end_idx = idx(i, j + 1)
            horizontal_lines.append([grid_points[start_idx], grid_points[end_idx]])

    return {
        'ordered_points': ordered_points.tolist(),
        'grid_points': grid_points,
        'cells': cells,
        'grid_cells': grid_cells,
        'vertical_lines': vertical_lines,
        'horizontal_lines': horizontal_lines,
        'rows': rows,
        'cols': cols
    }

def calculate_scaling_factors(frame, grid_info, real_area=4):
    """
    Calculate scaling factors for each cell in the grid using the grid_cells structure.
    """
    scaling_factors = []
    cell_points = []
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)  # Create a mask of the same size as the frame

    grid_cells = grid_info['grid_cells']
    rows = grid_info['rows']
    cols = grid_info['cols']

    for i in range(rows):
        for j in range(cols):
            cell_info = grid_cells[i][j]
            
            # Get corners from the cell info
            top_left = cell_info['top_left']
            top_right = cell_info['top_right']
            bottom_left = cell_info['bottom_left']
            bottom_right = cell_info['bottom_right']
            cell_id = cell_info['cell_id']

            # Define the polygon of the cell
            cell_polygon = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)

            # Create a mask for the cell
            mask[:] = 0
            cv2.fillPoly(mask, [cell_polygon], 255)

            # Count non-zero pixels in the mask
            pixel_count = cv2.countNonZero(mask)

            # Calculate the scaling factor
            scaling_factor = (real_area / pixel_count if pixel_count > 0 else 0) * 10
            scaling_factors.append({"cell_id": cell_id, "scaling_factor": scaling_factor})

            # Store cell points
            cell_points.append({
                "cell_id": cell_id,
                "top_left": top_left,
                "top_right": top_right,
                "bottom_left": bottom_left,
                "bottom_right": bottom_right
            })

            # Display the cell number and scaling factor on the frame
            cell_center = cell_info['center']
            cv2.putText(
                frame,
                f"ID:{cell_id}",
                (cell_center[0] - 20, cell_center[1] - 10),  # Offset for better visibility
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),  # Blue text for cell ID
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"S:{scaling_factor:.2f}",
                (cell_center[0] - 20, cell_center[1] + 10),  # Offset for better visibility
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),  # Yellow text for scaling factor
                1,
                cv2.LINE_AA,
            )

    return scaling_factors, cell_points

def get_cells_for_bbox(bbox, grid_info):
    """
    Check if a person's bounding box is inside any grid cell using the bilinear interpolation grid structure.
    Returns the cell coordinates (row, col) if found, None otherwise.
    """
    x1, y1, x2, y2 = bbox  # Unpack the bounding box coordinates

    bottom_center_x = int((x1 + x2) / 2)
    bottom_center_y = int(y2 - 20)  # Use the actual bottom y-coordinate
    cells = []

    print(f"Bounding Box Bottom Center: ({bottom_center_x}, {bottom_center_y})")

    grid_cells = grid_info['grid_cells']
    rows = grid_info['rows']
    cols = grid_info['cols']

    for i in range(rows):
        for j in range(cols):
            cell_info = grid_cells[i][j]
            
            # Get corners from the cell info
            top_left = cell_info['top_left']
            top_right = cell_info['top_right']
            bottom_left = cell_info['bottom_left']
            bottom_right = cell_info['bottom_right']

            # Build the cell polygon
            cell_polygon = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)

            # Check if bottom center is inside this cell
            if cv2.pointPolygonTest(cell_polygon, (bottom_center_x, bottom_center_y), False) >= 0:
                cells.append((i, j))
                print(f"Bottom Center ({bottom_center_x}, {bottom_center_y}) is in Cell ({i}, {j}) [ID:{cell_info['cell_id']}]")

    if not cells:
        print(f"Bottom Center ({bottom_center_x}, {bottom_center_y}) is not in any cell.")
        return None

    last_cell = cells[-1]
    print(f"Selected Cell: {last_cell}")
    return [last_cell]

# Function to handle drawing of polygon (ROI) - Using paste-2.txt logic
def draw_polygon(event, x, y, flags, param):
    global points, drawing, finished
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) == 0 or points[-1] != (x, y):
            points.append((x, y))
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        temp_image = param.copy()
        if len(points) > 0:
            cv2.polylines(temp_image, [np.array(points + [(x, y)])], isClosed=False, color=(0, 255, 0), thickness=2)
        cv2.imshow("Draw Queue Area", temp_image)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if len(points) == 0 or points[-1] != (x, y):
            points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(points) >= 2:
            cv2.polylines(param, [np.array(points)], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imshow("Draw Queue Area", param)
            finished = True

def order_points(pts):
    """
    Order points in the format: [top-left, top-right, bottom-right, bottom-left]
    Improved version that works better with arbitrary quadrilaterals.
    """
    if len(pts) != 4:
        raise ValueError("Exactly 4 points required for quadrilateral ROI")
    
    pts = np.array(pts, dtype="float32")
    
    # Calculate centroid
    centroid = np.mean(pts, axis=0)
    
    # Calculate angles from centroid to each point
    angles = []
    for point in pts:
        angle = np.arctan2(point[1] - centroid[1], point[0] - centroid[0])
        angles.append(angle)
    
    # Sort points by angle (clockwise order)
    sorted_indices = np.argsort(angles)
    ordered_pts = pts[sorted_indices]
    
    # Find the top-left point (minimum x + y)
    sums = ordered_pts[:, 0] + ordered_pts[:, 1]
    top_left_idx = np.argmin(sums)
    
    # Reorder to start from top-left
    reordered_pts = np.roll(ordered_pts, -top_left_idx, axis=0)
    
    print(f"Ordered points: TL={reordered_pts[0]}, TR={reordered_pts[1]}, BR={reordered_pts[2]}, BL={reordered_pts[3]}")
    return reordered_pts.tolist()

# Function to calculate Euclidean distance
def calculate_pixel_distance(point1, point2):
    return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

# Function to calculate real-world distance
def calculate_real_distance(pixel_distance, scaling_factor):
    return pixel_distance * scaling_factor

# Function to calculate bounding box distance
def calculate_bbox_distance(bbox1, bbox2):
    # Calculate centroids of the bounding boxes
    centroid1 = ((bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2)
    centroid2 = ((bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2)

    # Return the Euclidean distance between the centroids
    return calculate_pixel_distance(centroid1, centroid2)

def is_person_in_queue_grid(bbox, grid_info):
    """Check if a person is inside the queue area grid"""
    cells = get_cells_for_bbox(bbox, grid_info)
    return cells is not None

def process_video_and_track_trajectory(video_path, rows=2, cols=5, output_video_path=r"output_QueueingArea.avi"):
    global points, drawing, finished, QUEUE_AREA, fps
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        raise ValueError("Error: Unable to read video.")

    # 1) Draw ROI for queue area interactively on the first frame
    print("Drawing queue area on the first frame...")
    QUEUE_POINTS = [(335, 349), (908, 234), (1216, 284), (486, 481)]
    QUEUE_AREA = np.array(QUEUE_POINTS, dtype=np.int32)

    if len(QUEUE_POINTS) != 4:
        ordered_queue = QUEUE_POINTS[:4] if len(QUEUE_POINTS) > 4 else QUEUE_POINTS
        while len(ordered_queue) < 4:
            ordered_queue.append(ordered_queue[-1])  # Duplicate last point if needed
        print(f"Warning: Queue area had {len(QUEUE_POINTS)} points. Adjusted to 4 points.")
    else:
        ordered_queue = QUEUE_POINTS
    
    # Create rectangular grid on queue area
    grid_info = create_rectangular_grid(ordered_queue, rows, cols)
    
    # Save grid information for later use
    save_grid_info(grid_info, "queue_grid_info.json")

    # 4) Initialize model and tracker
    base_model = GroundingDINO(ontology=CaptionOntology({
        "person": "person",
        "suitcase": "bag", "luggage": "bag", "trolley": "bag",
        "baggage": "bag", "carry-on": "bag", "backpack": "bag",
        "handbag": "bag", "briefcase": "bag"
    }))

    # Initialize supervision ByteTracker
    tracker = sv.ByteTrack(lost_track_buffer= 300 , frame_rate = 60 , minimum_matching_threshold = 0.8, minimum_consecutive_frames = 20 ) 

    # 5) Reset capture so we process all frames
    cap.release()
    cap = cv2.VideoCapture(video_path)

    # 6) Set up output writer using original FPS and report properties
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / original_fps
    print(f"Video properties: {frame_count} frames, {original_fps:.2f} FPS, {duration:.2f} seconds")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, original_fps, (640 *2, 640))
    fps = original_fps
    frame_counter = 0

    # 7) Prepare tracking data structures
    person_trajectories = defaultdict(list)
    total_distance_traveled = defaultdict(float)
    total_time_spent = defaultdict(float)
    last_bbox = {}
    queue_density_sum = defaultdict(int)
    queue_frames = defaultdict(int)
    has_bag = defaultdict(bool)
    
    # Track which people are in queue area
    people_in_queue = set()

    # Calculate scaling factors for the frame
    _, first_frame = cap.read()
    if first_frame is not None:
        scaling_factors, _ = calculate_scaling_factors(first_frame, grid_info)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to first frame

    # 8) Process each frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        width , height = frame.shape[1], frame.shape[0]
        resized_frame  =0 
        if width > 640 or height > 480:
            resized_frame = cv2.resize(frame, (640 *2, 640), interpolation=cv2.INTER_LINEAR)
            frame = resized_frame
        if not ret:
            break
        frame_counter += 1
        if frame_counter % 100 == 0:
            print(f"Total Frame Processed : {frame_count} / {frame_counter}")
        
        # Draw rectangular grid on queue area
        for vline in grid_info['vertical_lines']:
            cv2.line(frame, vline[0], vline[1], (0, 0, 0), 1)
        for hline in grid_info['horizontal_lines']:
            cv2.line(frame, hline[0], hline[1], (0, 0, 0), 1)
            
        # Visualize grid cells with numbers and borders
        visualize_grid_cells(frame, grid_info, draw_cell_numbers=True, draw_cell_borders=True)
            
        # Draw queue area in red
        cv2.polylines(frame, [QUEUE_AREA], isClosed=True, color=(0, 0, 255), thickness=2)
        cv2.putText(frame, f"Queue Area + {rows}x{cols} Grid", (QUEUE_AREA[0][0], QUEUE_AREA[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Detect persons and bags using GroundingDINO
        detections = base_model.predict(frame)

        # Separate person and bag detections
        person_indices = []
        bag_indices = []
        for i, class_id in enumerate(detections.class_id):
            if class_id == 0:  # Person class (assuming 0 is person)
                person_indices.append(i)
            else:  # Bag classes
                bag_indices.append(i)

        # Prepare detections for ByteTracker (only persons)
        if person_indices:
            person_detections = sv.Detections(
                xyxy=detections.xyxy[person_indices],
                confidence=detections.confidence[person_indices],
                class_id=detections.class_id[person_indices]
            )
            # Update tracker with person detections
            tracked_detections = tracker.update_with_detections(person_detections)
            # Convert tracked detections to match original structure
            tracked_ids = tracked_detections.tracker_id
            tracked_boxes = tracked_detections.xyxy
        else:
            tracked_detections = sv.Detections.empty()
            tracked_ids = []
            tracked_boxes = []

        # Process bag detections
        bag_boxes = detections.xyxy[bag_indices] if bag_indices else np.array([])

        # 1) FIRST: identify people in queue area
        current_queue_count = 0
        currently_in_queue = set()
        
        for idx, (tid, bbox) in enumerate(zip(tracked_ids, tracked_boxes)):
            # Check if person is in queue area 
            in_queue = is_person_in_queue_grid(bbox, grid_info)
            
            # Update sets based on current position
            if in_queue:
                people_in_queue.add(tid)
                currently_in_queue.add(tid)
                current_queue_count += 1
        
        # 2) Draw ONLY people in queue area and their associated bags
        monitored_person_indices = []
        
        for idx, tid in enumerate(tracked_ids):
            if tid in people_in_queue:
                monitored_person_indices.append(idx)
        
        # Draw bounding boxes ONLY for people we are monitoring
        for idx in monitored_person_indices:
            tid = tracked_ids[idx]
            bbox = tracked_boxes[idx]
            x1, y1, x2, y2 = map(int, bbox)
            
            # Only draw if they are currently in queue
            if tid in currently_in_queue:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add ID label
                cv2.putText(frame, f"ID:{tid}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
                cv2.putText(frame, f"ID:{tid}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Display trajectory info
                cv2.putText(frame, f"Cells:{len(person_trajectories[tid])}", 
                            (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                cv2.putText(frame, f"Dist: {total_distance_traveled[tid]:.2f}m",
                            (x1, y1 - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                cv2.putText(frame, f"Time: {total_time_spent[tid]:.2f}s",
                            (x1, y1 - 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # 3) Update statistics for all monitored people
        for tid, bbox in zip(tracked_ids, tracked_boxes):
            if tid in people_in_queue:
                bx1, by1, bx2, by2 = map(int, bbox)
                bottom_center = ((bx1+bx2)//2, by2 - 20)
                
                # ensure we have a last_bbox entry for everyone
                last_bbox.setdefault(tid, bbox)
                
                # total time in scene
                total_time_spent[tid] += 1 / fps
                
                # queue density & frames (only if in queue area)
                if tid in currently_in_queue:
                    queue_density_sum[tid] += current_queue_count
                    queue_frames[tid] += 1
                
                    # trajectory & walking distance calculation FOR QUEUE AREA
                    cells = get_cells_for_bbox(bbox, grid_info)
                    if cells:
                        current_cell = cells[0]
                        if not person_trajectories[tid] or person_trajectories[tid][-1] != current_cell:
                            person_trajectories[tid].append(current_cell)
                            
                            # walking distance: pixel → real
                            if len(person_trajectories[tid]) > 1:
                                pix_dist = calculate_bbox_distance(last_bbox[tid], bbox)
                                # look up the scaling factor for this cell:
                                cell_id = current_cell[0]*cols + current_cell[1] + 1
                                sf = next((f["scaling_factor"] for f in scaling_factors if f["cell_id"] == cell_id), 1.0)
                                total_distance_traveled[tid] += calculate_real_distance(pix_dist, sf)
                
                # refresh last bbox for next frame
                last_bbox[tid] = bbox

        # 4) Associate bags with persons we're monitoring
        for idx in monitored_person_indices:
            tid = tracked_ids[idx]
            person_bbox = tracked_boxes[idx]
            
            person_center = ((person_bbox[0] + person_bbox[2]) / 2, (person_bbox[1] + person_bbox[3]) / 2)
            
            min_distance = float('inf')
            closest_bag = None
            
            for bag_box in bag_boxes:
                bag_center = ((bag_box[0] + bag_box[2]) / 2, (bag_box[1] + bag_box[3]) / 2)
                distance = calculate_pixel_distance(person_center, bag_center)
                
                # Consider association threshold based on person size
                person_width = person_bbox[2] - person_bbox[0]
                person_height = person_bbox[3] - person_bbox[1]
                max_distance = max(person_width, person_height) * 1.2  # Adjust threshold as needed
                
                if distance < min_distance and distance < max_distance:
                    min_distance = distance
                    closest_bag = bag_box
            
            if closest_bag is not None:
                has_bag[tid] = True
                
                # Draw the bag bounding box in a different color
                if tid in currently_in_queue:
                    bx1, by1, bx2, by2 = map(int, closest_bag)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                    cv2.putText(frame, f"Bag (ID:{tid})", (bx1, by1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Display current queue count
        cv2.putText(frame, f"Current Queue Count: {current_queue_count}",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Display total people being monitored in queue area
        cv2.putText(frame, f"People in Queue: {len(people_in_queue)}",
                    (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Write the frame to output video
        out.write(frame)

    # 9) Release resources and save CSV
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    with open("person_distances_QueueingArea.csv", "w", newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["PersonID", "DistanceTravelled(m)", "TimeSpent(s)", "AverageQueueDensity", "HasBag", "InQueue"])
    
        # Write data only for people who were in queue area
        for track_id in people_in_queue:
            distance = total_distance_traveled.get(track_id, 0)
            time_spent = total_time_spent.get(track_id, 0)
            avg_density = 0
            if queue_frames.get(track_id, 0) > 0:
                avg_density = queue_density_sum.get(track_id, 0) / queue_frames.get(track_id, 1)
        
            writer.writerow([
                track_id,
                distance,
                round(time_spent, 2),
                round(avg_density, 2),
                has_bag.get(track_id, False),
                True  # All people in this script are in queue
            ])

def visualize_grid_cells(frame, grid_info, draw_cell_numbers=True, draw_cell_borders=True):
    """
    Visualize the grid cells on the frame using the new bilinear interpolation grid structure.
    
    Args:
        frame: The frame to draw on
        grid_info: The grid information dictionary
        draw_cell_numbers: Whether to draw cell numbers
        draw_cell_borders: Whether to draw cell borders
    """
    grid_cells = grid_info['grid_cells']
    rows = grid_info['rows']
    cols = grid_info['cols']
    
    for i in range(rows):
        for j in range(cols):
            cell_info = grid_cells[i][j]
            
            # Get corners
            top_left = cell_info['top_left']
            top_right = cell_info['top_right']
            bottom_left = cell_info['bottom_left']
            bottom_right = cell_info['bottom_right']
            cell_id = cell_info['cell_id']
            center = cell_info['center']
            
            # Draw cell borders
            if draw_cell_borders:
                cell_polygon = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)
                cv2.polylines(frame, [cell_polygon], isClosed=True, color=(128, 128, 128), thickness=1)
            
            # Draw cell numbers
            if draw_cell_numbers:
                cv2.putText(
                    frame,
                    f"{cell_id}",
                    (center[0] - 15, center[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),  # White text
                    1,
                    cv2.LINE_AA,
                )

def get_cell_info(grid_info, row, col):
    """
    Get information about a specific cell in the grid.
    
    Args:
        grid_info: The grid information dictionary
        row: Row index
        col: Column index
    
    Returns:
        Cell information dictionary or None if invalid coordinates
    """
    if row < 0 or row >= grid_info['rows'] or col < 0 or col >= grid_info['cols']:
        return None
    return grid_info['grid_cells'][row][col]

def get_cell_by_id(grid_info, cell_id):
    """
    Get cell information by cell ID.
    
    Args:
        grid_info: The grid information dictionary
        cell_id: The cell ID to find
    
    Returns:
        Cell information dictionary or None if not found
    """
    for i in range(grid_info['rows']):
        for j in range(grid_info['cols']):
            if grid_info['grid_cells'][i][j]['cell_id'] == cell_id:
                return grid_info['grid_cells'][i][j]
    return None

def save_grid_info(grid_info, filename="grid_info.json"):
    """
    Save grid information to a JSON file for later use.
    
    Args:
        grid_info: The grid information dictionary
        filename: Output filename
    """
    # Convert numpy arrays to lists for JSON serialization
    grid_data = {
        'rows': grid_info['rows'],
        'cols': grid_info['cols'],
        'grid_cells': []
    }
    
    for i in range(grid_info['rows']):
        row_cells = []
        for j in range(grid_info['cols']):
            cell_info = grid_info['grid_cells'][i][j].copy()
            # Convert tuples to lists for JSON serialization
            cell_info['top_left'] = [int(x) for x in cell_info['top_left']]
            cell_info['top_right'] = [int(x) for x in cell_info['top_right']]
            cell_info['bottom_left'] = [int(x) for x in cell_info['bottom_left']]
            cell_info['bottom_right'] = [int(x) for x in cell_info['bottom_right']]
            cell_info['center'] = [int(x) for x in cell_info['center']]
            # Convert numpy int32 to regular int
            cell_info['cell_id'] = int(cell_info['cell_id'])
            cell_info['row'] = int(cell_info['row'])
            cell_info['col'] = int(cell_info['col'])
            row_cells.append(cell_info)
        grid_data['grid_cells'].append(row_cells)
    
    # Convert grid_points to regular list of lists of ints
    grid_data['grid_points'] = [[int(x), int(y)] for (x, y) in grid_info['grid_points']]
    
    # Convert ordered_points to regular list
    grid_data['ordered_points'] = [[int(x), int(y)] for (x, y) in grid_info['ordered_points']]
    
    with open(filename, 'w') as f:
        json.dump(grid_data, f, indent=2)
    
    print(f"Grid information saved to {filename}")

def load_grid_info(filename="grid_info.json"):
    """
    Load grid information from a JSON file.
    
    Args:
        filename: Input filename
    
    Returns:
        Grid information dictionary or None if file not found
    """
    try:
        with open(filename, 'r') as f:
            grid_data = json.load(f)
        
        # Convert lists back to tuples
        for i in range(grid_data['rows']):
            for j in range(grid_data['cols']):
                cell_info = grid_data['grid_cells'][i][j]
                cell_info['top_left'] = tuple(cell_info['top_left'])
                cell_info['top_right'] = tuple(cell_info['top_right'])
                cell_info['bottom_left'] = tuple(cell_info['bottom_left'])
                cell_info['bottom_right'] = tuple(cell_info['bottom_right'])
                cell_info['center'] = tuple(cell_info['center'])
        
        return grid_data
    except FileNotFoundError:
        print(f"Grid file {filename} not found.")
        return None

if __name__ == "__main__":
    rows = 2
    cols = 5
    video_path = r"test.mp4"  # Update this path to your video file
    process_video_and_track_trajectory(video_path, rows=rows, cols=cols)
