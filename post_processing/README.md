## Airport Passenger Tracking and Queue Analysis 


## **Introduction**  
This project is a comprehensive solution for tracking passengers and analyzing queue dynamics in airports. It incorporates cutting-edge detection and tracking technologies combined with robust post-processing logic to extract actionable insights, such as time spent in different areas, distances traveled, queue density, and luggage association. 

---

## **Features**

### **1. Detection**
- **Model**: YOLOv11s (a pretrained object detection model).  
- **Purpose**: Detects passengers and bags in real-time.

### **2. Tracking**
- **Algorithm**: ByteTrack.  
- **Purpose**: Maintains robust identity tracking of detected passengers and their bags, even in occluded or high-density scenarios.

### **3. Post-Processing Features**
#### **Dynamic ROI Calibration**
- Users can interactively define Queueing and Check-in Areas by drawing ROIs on the first frame of the video.  
- These ROIs are dynamically saved and used for the analysis.  

#### **Time Spent in Queue and Check-in Areas**
- The time spent by each passenger in the defined Queueing and Check-in Areas is calculated.  

#### **Distance Traveled**
- Each passenger’s movement is tracked, and the distance they travel is calculated in meters.  
- The screen is divided into **close**, **mid**, and **far** regions to account for perspective distortions.  

#### **Baggage Association**
- Each detected bag is checked for proximity to passengers.  
- Bags within a threshold distance are associated with the closest passenger.  

#### **Queue Density**
- Real-time queue density is calculated for the Queueing Area in terms of **passengers/m²**.  
- An average queue density experienced by each passenger during their queue time is also recorded.

#### **Outputs**
- **Annotated Video**: The output video contains bounding boxes and overlays showing IDs, bag association, queue density, and time metrics.  
- **CSV File**: The CSV file contains detailed metrics for each passenger, including:
  - **Queue Time**
  - **Check-in Time**
  - **Queue Distance**
  - **Check-in Distance**
  - **Total Distance**
  - **Average Queue Density**
  - **Baggage Association**

---

## **Installation**

### **Dependencies**
The following dependencies are required:
- `numpy`
- `opencv-python`
- `torch`
- `ultralytics`

### **Setup**

1. Clone or download the repository.
2. Navigate to the project directory and run the following command to install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## **Usage**

### **Running the Code**
1. Open a terminal and navigate to the project directory.
2. Run the script by providing the path to your video file:
   ```bash
   python3 script.py
   ```
3. Follow the prompts:
   - **Give the path of the video**
   - **Define ROIs**: Use the interactive tool to draw the Queueing and Check-in Areas on the first frame.
   - **Processing**: The script will process the video, generate an annotated output video, and create a detailed CSV file.

### **Input**
- **Video**: Provide a video file in `.mp4` or similar formats.

### **Output**
- **Annotated Video**: The processed video file will be saved in the same directory as the input video, with `_output.mp4` appended to the name.  
- **CSV File**: A CSV file with metrics for all tracked passengers will be saved in the same directory as the input video, with `_output.csv` appended to the name.

---

## **Example**
### **Input**
- Video file: `airport_footage.mp4`

### **Run Command**
```bash
python3 script.py
```

### **Output**
- Annotated video: `airport_footage_output.mp4`
- CSV file: `airport_footage_output.csv`

---
