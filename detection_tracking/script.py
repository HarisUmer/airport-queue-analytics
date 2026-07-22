import cv2
import torch
from ultralytics import YOLO
import numpy as np
from collections import defaultdict
import argparse

def process_video(input_path, output_path, conf_threshold=0.3):
    """
    Process video for person and bag detection/tracking using YOLOv8.
    
    Args:
        input_path (str): Path to input video
        output_path (str): Path to save output video
        conf_threshold (float): Confidence threshold for detections
    """
    # Load YOLO model for object detection
    model = YOLO('yolo11s.pt')  # Using YOLOv8s for object detection
    
    # Initialize video capture
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Error: Could not open video file")
    
    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    
    # Classes of interest
    person_class = 0  # Class ID for 'person'
    bag_classes = [24, 25, 26, 27, 28, 29]  # Class IDs for bags
    
    # Tracking dictionaries with frame history
    person_tracks = defaultdict(lambda: {'frames': [], 'last_seen': 0})
    bag_tracks = defaultdict(lambda: {'frames': [], 'last_seen': 0})
    
    # Colors for visualization
    person_color = (0, 255, 0)  # Green for persons
    bag_color = (255, 0, 0)     # Blue for bags
    
    frame_count = 0
    current_frame_persons = set()
    current_frame_bags = set()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
            
        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}")
        
        current_frame_persons.clear()
        current_frame_bags.clear()
            
        # Run YOLOv8 tracking on the frame
        results = model.track(
            frame,
            persist=True,  # Enable tracking persistence
            classes=[person_class] + bag_classes,
            conf=conf_threshold,
            verbose=False,
            tracker="bytetrack.yaml"  # Explicitly use ByteTrack
        )
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id
            confidences = results[0].boxes.conf.cpu()
            class_ids = results[0].boxes.cls.int().cpu().tolist()
            
            if track_ids is not None:
                track_ids = track_ids.int().cpu().tolist()
                
                # Process each detection
                for i in range(len(boxes)):
                    track_id = track_ids[i]
                    class_id = class_ids[i]
                    confidence = confidences[i]
                    x, y, w, h = boxes[i]
                    
                    # Convert to top-left, bottom-right coordinates
                    x1 = int(x - w/2)
                    y1 = int(y - h/2)
                    x2 = int(x + w/2)
                    y2 = int(y + h/2)
                    
                    # Update tracking based on class
                    if class_id == person_class:
                        color = person_color
                        current_frame_persons.add(track_id)
                        person_tracks[track_id]['frames'].append(frame_count)
                        person_tracks[track_id]['last_seen'] = frame_count
                    elif class_id in bag_classes:
                        color = bag_color
                        current_frame_bags.add(track_id)
                        bag_tracks[track_id]['frames'].append(frame_count)
                        bag_tracks[track_id]['last_seen'] = frame_count
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw ID and confidence
                    label = f"ID:{track_id} {confidence:.2f}"
                    cv2.putText(frame, label, (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Add count information to frame
        cv2.putText(frame, f"Current Persons: {len(current_frame_persons)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, person_color, 2)
        cv2.putText(frame, f"Current Bags: {len(current_frame_bags)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, bag_color, 2)
        cv2.putText(frame, f"Total Unique Persons: {len(person_tracks)}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, person_color, 2)
        cv2.putText(frame, f"Total Unique Bags: {len(bag_tracks)}", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, bag_color, 2)
        
        # Write frame to output video
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    
    # Generate tracking statistics
    person_stats = {
        'total_unique': len(person_tracks),
        'avg_track_length': np.mean([len(v['frames']) for v in person_tracks.values()]),
        'max_track_length': max(len(v['frames']) for v in person_tracks.values()),
        'min_track_length': min(len(v['frames']) for v in person_tracks.values())
    }
    
    bag_stats = {
        'total_unique': len(bag_tracks),
        'avg_track_length': np.mean([len(v['frames']) for v in bag_tracks.values()]),
        'max_track_length': max(len(v['frames']) for v in bag_tracks.values()),
        'min_track_length': min(len(v['frames']) for v in bag_tracks.values())
    }
    
    return person_stats, bag_stats

if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser(description="Process a video for person and bag detection.")
    parser.add_argument("input_video", type=str, help="Path to the input video file")
    args = parser.parse_args()

    input_path = args.input_video
    output_path = input_path.rsplit('.', 1)[0] + "_tracked.mp4"

    try:
        # Process video and get statistics
        person_stats, bag_stats = process_video(input_path, output_path, conf_threshold=0.3)
        
        print("\nProcessing complete!")
        print(f"Output video saved to: {output_path}")
        print("\nPerson Statistics:")
        print(f"Total unique persons tracked: {person_stats['total_unique']}")
        print(f"Average track length: {person_stats['avg_track_length']:.2f} frames")
        print(f"Maximum track length: {person_stats['max_track_length']} frames")
        print(f"Minimum track length: {person_stats['min_track_length']} frames")
        
        print("\nBag Statistics:")
        print(f"Total unique bags tracked: {bag_stats['total_unique']}")
        print(f"Average track length: {bag_stats['avg_track_length']:.2f} frames")
        print(f"Maximum track length: {bag_stats['max_track_length']} frames")
        print(f"Minimum track length: {bag_stats['min_track_length']} frames")
        
    except Exception as e:
        print(f"Error occurred: {str(e)}")
