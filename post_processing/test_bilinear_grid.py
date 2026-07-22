#!/usr/bin/env python3
"""
Test the new bilinear interpolation grid creation.
"""

import cv2
import numpy as np
from Queue_Calcualtion import create_rectangular_grid, visualize_grid_cells

def test_bilinear_grid():
    """Test the bilinear interpolation grid creation"""
    print("Testing bilinear interpolation grid creation...")
    
    # Test with your queue points
    queue_points = [(335, 349), (908, 234), (1216, 284), (486, 481)]
    rows, cols = 2, 5
    
    # Create grid using bilinear interpolation
    grid_info = create_rectangular_grid(queue_points, rows, cols)
    
    # Create visualization
    img = np.zeros((800, 1200, 3), dtype=np.uint8)
    
    # Draw the original quadrilateral
    points = np.array(grid_info['ordered_points'], dtype=np.int32)
    cv2.polylines(img, [points], isClosed=True, color=(0, 0, 255), thickness=3)
    
    # Visualize the grid
    visualize_grid_cells(img, grid_info, draw_cell_numbers=True, draw_cell_borders=True)
    
    # Add title
    cv2.putText(img, f"Bilinear Grid: {rows}x{cols}", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save the visualization
    cv2.imwrite("bilinear_grid_test.png", img)
    print("Bilinear grid test visualization saved as 'bilinear_grid_test.png'")
    
    # Print grid information
    print(f"\nGrid created successfully!")
    print(f"Grid structure: {rows}x{cols} = {rows*cols} cells")
    print(f"Grid points: {len(grid_info['grid_points'])} points")
    print(f"Grid cells matrix shape: {len(grid_info['grid_cells'])}x{len(grid_info['grid_cells'][0])}")
    
    # Test accessing a few cells
    print(f"\nSample cell access:")
    cell_0_0 = grid_info['grid_cells'][0][0]
    print(f"Cell [0][0]: ID={cell_0_0['cell_id']}, Center={cell_0_0['center']}")
    print(f"  Corners: TL={cell_0_0['top_left']}, TR={cell_0_0['top_right']}")
    print(f"           BL={cell_0_0['bottom_left']}, BR={cell_0_0['bottom_right']}")
    
    cell_1_2 = grid_info['grid_cells'][1][2]
    print(f"Cell [1][2]: ID={cell_1_2['cell_id']}, Center={cell_1_2['center']}")
    
    # Test grid points
    print(f"\nGrid points sample:")
    for i in range(min(5, len(grid_info['grid_points']))):
        print(f"Point {i}: {grid_info['grid_points'][i]}")
    
    return grid_info

if __name__ == "__main__":
    grid_info = test_bilinear_grid()
    print("\nBilinear grid test completed successfully!") 