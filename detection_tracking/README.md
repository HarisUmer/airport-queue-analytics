# Airport Passanger Analysis

## Overview
This project processes video files to detect and track persons and bags using YOLOv11. The results are saved as a new video with bounding boxes and tracking statistics.

## Features
- Detect and track persons and bags in the input video.
- Annotate the video with bounding boxes and tracking information.
- Save the processed video in the same directory as the input.

## Detection and Tracking Details
This implementation represents the initial version of the Airport Passenger Tracking system. It currently focuses on:

1. **Detection**: 
   - Model: YOLOv11s (chosen after testing various detection models as per the [reference sheet](https://docs.google.com/spreadsheets/d/1CzcBuJTev1Er8jklh9HkTozo2g4m9y290LilXQ83m5c/edit?usp=sharing)).
   - Features: Detects persons and multiple types of bags with high accuracy in close-to-medium ranges.

2. **Tracking**:
   - Tracker: ByteTrack (selected for its balance between real-time performance and tracking continuity).
   - Features: Tracks detected objects with ID assignment and handles moderate occlusions effectively.

### Known Limitations
- Struggles with extreme crowd density and distant objects.
- Detection accuracy for smaller items (e.g., backpacks) and oblique angles is limited.
- No advanced occlusion handling in this version.

## Setup Instructions

### Prerequisites
Ensure you have Python 3.10+ installed.

### Installation
1. Clone the repository or download the script.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage
Run the script using the following command:
```bash
python script.py <input_video_path>
```

- Replace `<input_video_path>` with the path to your video file.
- The output video will be saved in the same directory as the input file with `_tracked` appended to its name.

### Alternative Execution
Use the provided bash script for automation:
```bash
./bash.sh <input_video_path>
```

## Example
Input:
```bash
python video_processing.py video/input.mp4
```

Output:
- Processed video saved as `video/input_tracked.mp4`.
- Statistics printed to the console.

## Dependencies
- OpenCV
- Ultralytics
- Torch
- NumPy

## Reference
The current implementation is part of a broader pipeline aiming to:
- Accurately calculate queue and check-in times.
- Measure distances traveled by passengers.
- Analyze queue density dynamically.

Future versions will incorporate:
- Enhanced post-processing for queue metrics and density calculations.
- Comprehensive output generation, including structured CSV/Excel data and real-time visualization.

For a detailed breakdown of detection models and trackers tried, refer to the [Google Sheet](https://docs.google.com/spreadsheets/d/1CzcBuJTev1Er8jklh9HkTozo2g4m9y290LilXQ83m5c/edit?usp=sharing).