#!/usr/bin/env python3
"""
Comprehensive test of the bilinear interpolation grid system.
"""

import cv2
import numpy as np
from Queue_Calcualtion import (
    create_rectangular_grid, 
    visualize_grid_cells, 
    get_cells_for_bbox,
    get_cell_info,
    get_cell_by_id,
    save_grid_info,
    load_grid_info
)

def test_complete_grid_system():
    """Test the complete grid system"""
    print("=== Testing Complete Bilinear Interpolation Grid System ===")
    
    # Test with your queue points
    queue_points = [(335, 349), (908, 234), (1216, 284), (486, 481)]
    rows, cols = 2, 5
    
    print(f"1. Creating {rows}x{cols} grid...")
    grid_info = create_rectangular_grid(queue_points, rows, cols)
    
    print(f"\n2. Testing grid access functions...")
    
    # Test get_cell_info
    cell_0_0 = get_cell_info(grid_info, 0, 0)
    if cell_0_0:
        print(f"   Cell [0][0]: ID={cell_0_0['cell_id']}, Center={cell_0_0['center']}")
    
    # Test get_cell_by_id
    cell_5 = get_cell_by_id(grid_info, 5)
    if cell_5:
        print(f"   Cell ID 5: Row={cell_5['row']}, Col={cell_5['col']}")
    
    print(f"\n3. Testing bbox detection...")
    
    # Test with a sample bounding box
    test_bbox = [400, 300, 500, 400]  # x1, y1, x2, y2
    cells = get_cells_for_bbox(test_bbox, grid_info)
    if cells:
        print(f"   Test bbox {test_bbox} is in cells: {cells}")
    else:
        print(f"   Test bbox {test_bbox} is not in any cell")
    
    print(f"\n4. Testing grid visualization...")
    
    # Create visualization
    img = np.zeros((800, 1200, 3), dtype=np.uint8)
    
    # Draw the original quadrilateral
    points = np.array(grid_info['ordered_points'], dtype=np.int32)
    cv2.polylines(img, [points], isClosed=True, color=(0, 0, 255), thickness=3)
    
    # Visualize the grid
    visualize_grid_cells(img, grid_info, draw_cell_numbers=True, draw_cell_borders=True)
    
    # Add title
    cv2.putText(img, f"Complete Grid Test: {rows}x{cols}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save the visualization
    cv2.imwrite("complete_grid_test.png", img)
    print("   Complete grid test visualization saved as 'complete_grid_test.png'")
    
    print(f"\n5. Testing grid persistence...")
    
    # Save grid
    save_grid_info(grid_info, "test_bilinear_grid.json")
    
    # Load grid
    loaded_grid = load_grid_info("test_bilinear_grid.json")
    if loaded_grid:
        print("   Grid saved and loaded successfully!")
        print(f"   Loaded grid: {loaded_grid['rows']}x{loaded_grid['cols']}")
    
    print(f"\n6. Grid statistics:")
    print(f"   Total cells: {rows * cols}")
    print(f"   Grid points: {len(grid_info['grid_points'])}")
    print(f"   Vertical lines: {len(grid_info['vertical_lines'])}")
    print(f"   Horizontal lines: {len(grid_info['horizontal_lines'])}")
    
    print(f"\n7. Sample cell information:")
    for i in range(min(3, rows)):
        for j in range(min(3, cols)):
            cell = grid_info['grid_cells'][i][j]
            print(f"   Cell [{i}][{j}]: ID={cell['cell_id']}, Center={cell['center']}")
    
    return grid_info

if __name__ == "__main__":
    grid_info = test_complete_grid_system()
    print("\n=== Complete Grid System Test Completed Successfully! ===") 