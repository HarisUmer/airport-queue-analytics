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
CHECKIN_AREA = []
total_time_spent = defaultdict(float)
queue_density_sum = defaultdict(float)
queue_frames = defaultdict(int)
has_bag = defaultdict(bool)
fps = None  # Will be initialized when we open the video
BAG_CLASS_ID = 1

# Function to calculate equally spaced points along a line
def divide_line(point1, point2, divisions):
    points = []
    for i in range(divisions + 1):
        t = i / divisions
        x = int(point1[0] + t * (point2[0] - point1[0]))
        y = int(point1[1] + t * (point2[1] - point1[1]))
        points.append((x, y))
    return points

def create_full_grid(roi_points, grid_divisions):
    if len(roi_points) != 4:
        raise ValueError("ROI must have exactly 4 points (quadrilateral).")

    AB = divide_line(roi_points[0], roi_points[1], grid_divisions)
    BC = divide_line(roi_points[1], roi_points[2], grid_divisions)
    CD = divide_line(roi_points[2], roi_points[3], grid_divisions)
    DA = divide_line(roi_points[3], roi_points[0], grid_divisions)

    vertical_lines = [[AB[i], CD[grid_divisions - i]] for i in range(len(AB))]
    horizontal_lines = [[DA[i], BC[grid_divisions - i]] for i in range(len(DA))]

    # Log each cell's coordinates for debugging
    print("Grid Initialization:")
    for i in range(grid_divisions):
        for j in range(grid_divisions):
            top_left = divide_line(vertical_lines[i][0], vertical_lines[i][1], grid_divisions)[j]
            bottom_right = divide_line(vertical_lines[i + 1][0], vertical_lines[i + 1][1], grid_divisions)[j + 1]
            print(f"Cell ({i}, {j}): Top-Left={top_left}, Bottom-Right={bottom_right}")

    return AB, BC, CD, DA, vertical_lines, horizontal_lines

def calculate_scaling_factors(frame, vertical_lines, horizontal_lines, grid_divisions, real_area=4):
    scaling_factors = []
    cell_points = []
    cell_id = 1
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)  # Create a mask of the same size as the frame

    for i in range(grid_divisions):
        for j in range(grid_divisions):
            # Calculate the corners of the cell
            top_left = divide_line(vertical_lines[i][0], vertical_lines[i][1], grid_divisions)[j]
            top_right = divide_line(vertical_lines[i + 1][0], vertical_lines[i + 1][1], grid_divisions)[j]
            bottom_left = divide_line(vertical_lines[i][0], vertical_lines[i][1], grid_divisions)[j + 1]
            bottom_right = divide_line(vertical_lines[i + 1][0], vertical_lines[i + 1][1], grid_divisions)[j + 1]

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
            cell_center = (
                (top_left[0] + top_right[0] + bottom_left[0] + bottom_right[0]) // 4,
                (top_left[1] + top_right[1] + bottom_left[1] + bottom_right[1]) // 4,
            )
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

            cell_id += 1

    return scaling_factors, cell_points

def get_cells_for_bbox(bbox, vertical_lines, horizontal_lines, grid_divisions):
    x1, y1, x2, y2 = bbox  # Unpack the bounding box coordinates

    bottom_center_x = int((x1 + x2) / 2)
    bottom_center_y = int(y2-20)  # Use the actual bottom y-coordinate
    cells = []

    print(f"Bounding Box Bottom Center: ({bottom_center_x}, {bottom_center_y})")

    for i in range(grid_divisions):
        for j in range(grid_divisions):
            # Calculate corners of the current grid cell
            top_left = divide_line(vertical_lines[i][0], vertical_lines[i][1], grid_divisions)[j]
            top_right = divide_line(vertical_lines[i + 1][0], vertical_lines[i + 1][1], grid_divisions)[j]
            bottom_left = divide_line(vertical_lines[i][0], vertical_lines[i][1], grid_divisions)[j + 1]
            bottom_right = divide_line(vertical_lines[i + 1][0], vertical_lines[i + 1][1], grid_divisions)[j + 1]

            # Build the cell polygon
            cell_polygon = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)

            # Check if bottom center is inside this cell
            if cv2.pointPolygonTest(cell_polygon, (bottom_center_x, bottom_center_y), False) >= 0:
                cells.append((i, j))
                print(f"Bottom Center ({bottom_center_x}, {bottom_center_y}) is in Cell ({i}, {j})")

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
        cv2.imshow("Draw ROI", temp_image)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if len(points) == 0 or points[-1] != (x, y):
            points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(points) >= 2:
            cv2.polylines(param, [np.array(points)], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.imshow("Draw ROI", param)
            finished = True

def order_points(pts):
    print(len(pts))
    if len(pts) != 4:
        raise ValueError("Exactly 4 points required for quadrilateral ROI")
    pts = np.array(pts)
    # Initialize rectangle points
    rect = np.zeros((4, 2), dtype="float32")
    # Top-left has smallest sum, bottom-right has largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    # Top-right has smallest difference, bottom-left has largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect.tolist()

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

def is_person_in_queue_grid(bbox, vertical_lines, horizontal_lines, grid_divisions):
    """Check if a person is inside the queue area grid"""
    cells = get_cells_for_bbox(bbox, vertical_lines, horizontal_lines, grid_divisions)
    return cells is not None

def is_person_in_checkin(bbox):
    """Check if a person is inside the check-in area"""
    x1, y1, x2, y2 = map(int, bbox)
    bottom_center = ((x1+x2)//2, y2 - 20)
    checkin_np = np.array(CHECKIN_AREA, dtype=np.int32)
    return cv2.pointPolygonTest(checkin_np, bottom_center, False) >= 0

def process_video_and_track_trajectory(video_path, grid_divisions=8, output_video_path=r"output_GroundDino.avi"):
    global points, drawing, finished, QUEUE_AREA, CHECKIN_AREA, fps
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        raise ValueError("Error: Unable to read video.")

    # 1) Draw ROI for queue area first - THIS WILL BE WHERE OUR GRID GOES

    QUEUE_POINTS = [(567, 638), (286, 490), (861, 222), (1026, 280)]
    QUEUE_AREA = np.array(QUEUE_POINTS, dtype=np.int32)
    CHECKIN_AREA = [(157, 407), (678, 202), (757, 231), (218, 497)]
    

    if len(QUEUE_POINTS) != 4:
        ordered_queue = QUEUE_POINTS[:4] if len(QUEUE_POINTS) > 4 else QUEUE_POINTS
        while len(ordered_queue) < 4:
            ordered_queue.append(ordered_queue[-1])  # Duplicate last point if needed
        print(f"Warning: Queue area had {len(QUEUE_POINTS)} points. Adjusted to 4 points.")
    else:
        ordered_queue = QUEUE_POINTS
    
    # Create grid on queue area
    AB, BC, CD, DA, vertical_lines, horizontal_lines = create_full_grid(ordered_queue, grid_divisions)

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
    
    # Track which people are in queue or check-in area
    people_in_queue = set()
    people_in_checkin = set()

    # Calculate scaling factors for the frame
    _, first_frame = cap.read()
    if first_frame is not None:
        scaling_factors, _ = calculate_scaling_factors(first_frame, vertical_lines, horizontal_lines, grid_divisions)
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
        # Draw grid on queue area
        for vline in vertical_lines:
            cv2.line(frame, vline[0], vline[1], (0, 0, 0), 1)
        for hline in horizontal_lines:
            cv2.line(frame, hline[0], hline[1], (0, 0, 0), 1)
            
        # Draw queue area in red
        cv2.polylines(frame, [QUEUE_AREA], isClosed=True, color=(0, 0, 255), thickness=2)
        cv2.putText(frame, "Queue Area + Grid", (QUEUE_AREA[0][0], QUEUE_AREA[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
        # Draw check-in area in blue
        checkin_np = np.array(CHECKIN_AREA, dtype=np.int32)
        cv2.polylines(frame, [checkin_np], isClosed=True, color=(255, 0, 0), thickness=2)
        cv2.putText(frame, "Check-in Area", (CHECKIN_AREA[0][0], CHECKIN_AREA[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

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

        # 1) FIRST: identify people in queue and check-in areas
        current_queue_count = 0
        currently_in_queue = set()
        currently_in_checkin = set()
        
        for idx, (tid, bbox) in enumerate(zip(tracked_ids, tracked_boxes)):
            # Check if person is in check-in area
            in_checkin = is_person_in_checkin(bbox)
            
            # Check if person is in queue area 
            in_queue = is_person_in_queue_grid(bbox, vertical_lines, horizontal_lines, grid_divisions)
            
            # Update sets based on current position
            if in_queue:
                people_in_queue.add(tid)
                currently_in_queue.add(tid)
                current_queue_count += 1
                
            if in_checkin:
                people_in_checkin.add(tid)
                currently_in_checkin.add(tid)
        
        # 2) Draw ONLY people in queue or check-in areas and their associated bags
        all_monitored_people = people_in_queue.union(people_in_checkin)
        monitored_person_indices = []
        
        for idx, tid in enumerate(tracked_ids):
            if tid in all_monitored_people:
                monitored_person_indices.append(idx)
        
        # Draw bounding boxes ONLY for people we are monitoring
        for idx in monitored_person_indices:
            tid = tracked_ids[idx]
            bbox = tracked_boxes[idx]
            x1, y1, x2, y2 = map(int, bbox)
            
            # Only draw if they are currently in queue or check-in
            if tid in currently_in_queue or tid in currently_in_checkin:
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
            if tid in all_monitored_people:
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
                
                    # MODIFIED: trajectory & walking distance calculation FOR QUEUE AREA
                    cells = get_cells_for_bbox(bbox, vertical_lines, horizontal_lines, grid_divisions)
                    if cells:
                        current_cell = cells[0]
                        if not person_trajectories[tid] or person_trajectories[tid][-1] != current_cell:
                            person_trajectories[tid].append(current_cell)
                            
                            # walking distance: pixel → real
                            if len(person_trajectories[tid]) > 1:
                                pix_dist = calculate_bbox_distance(last_bbox[tid], bbox)
                                # look up the scaling factor for this cell:
                                cell_id = current_cell[0]*grid_divisions + current_cell[1] + 1
                                sf = next((f["scaling_factor"] for f in scaling_factors if f["cell_id"] == cell_id), 1.0)
                                total_distance_traveled[tid] += 1
                
                # Calculate distance in check-in area too, but without cell-based tracking
                elif tid in currently_in_checkin:
                    # Simply calculate the distance between this frame and last frame
                    pix_dist = calculate_bbox_distance(last_bbox[tid], bbox)
                    # Use a default scaling factor for check-in area 
                    # (using the average of queue area scaling factors)
                    avg_sf = sum(item["scaling_factor"] for item in scaling_factors) / len(scaling_factors) if scaling_factors else 1.0
                    total_distance_traveled[tid] += calculate_real_distance(pix_dist, avg_sf)
                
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
                if tid in currently_in_queue or tid in currently_in_checkin:
                    bx1, by1, bx2, by2 = map(int, closest_bag)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
                    cv2.putText(frame, f"Bag (ID:{tid})", (bx1, by1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Display current queue count
        cv2.putText(frame, f"Current Queue Count: {current_queue_count}",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        # Display total people being monitored in each area
        cv2.putText(frame, f"People in Queue: {len(people_in_queue)}",
                    (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"People in Check-in: {len(people_in_checkin)}",
                    (50, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        # Write the frame to output video
        out.write(frame)
        
        # Write tracking results to CSV - continuously updated
        

    # 9) Release resources and save CSV
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    with open("person_distances_GroundDino.csv", "w", newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["PersonID", "DistanceTravelled(m)", "TimeSpent(s)", "AverageQueueDensity", "HasBag", "InQueue", "InCheckin"])
        
            # Combine sets to find all monitored people
            all_monitored_people = people_in_queue.union(people_in_checkin)
        
            # Write data only for people who were in queue or check-in area
            for track_id in all_monitored_people:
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
                    track_id in people_in_queue,
                    track_id in people_in_checkin
                ])
if __name__ == "__main__":
    grid_size = 4
    video_path = r"downloaded_video.mp4"
    process_video_and_track_trajectory(video_path, grid_divisions=grid_size)