import sys
import vtk

def main():
    # 1. Read the command-line argument for the isovalue
    if len(sys.argv) < 2:
        print("Usage: python part1_isocontour.py <isovalue>")
        return
    
    try:
        isovalue = float(sys.argv[1])
    except ValueError:
        print("Error: Isovalue must be a valid float.")
        return

    # Explicitly print descriptive info as mandated by instructions
    print(f"Target Isovalue Parameter: {isovalue}")
    print("Initiating 2D Isocontour Extraction Pipeline...")

    # 2. Load the 2D uniform grid data file using VTK 
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName("Isabel_2D.vti") 
    reader.Update()
    
    data = reader.GetOutput()
    dims = data.GetDimensions() 
    scalars = data.GetPointData().GetScalars() 

    # 3. Create global VTK structural containers to assemble the final polydata geometry
    points = vtk.vtkPoints()
    cell_array = vtk.vtkCellArray()

    # Helper utility to resolve 1D index positions on a uniform 2D grid layout
    def get_point_index(i, j):
        return j * dims[0] + i

    # 4. Traverse each individual grid cell element systematically
    for j in range(dims[1] - 1):
        for i in range(dims[0] - 1):
            
            # 5. Extract cell corner references arranged in strict counterclockwise (CCW) order
            idx0 = get_point_index(i, j)         # Vertex 0: Bottom-Left
            idx1 = get_point_index(i + 1, j)     # Vertex 1: Bottom-Right
            idx2 = get_point_index(i + 1, j + 1) # Vertex 2: Top-Right
            idx3 = get_point_index(i, j + 1)     # Vertex 3: Top-Left

            # Extract underlying spatial point coordinates (X, Y, Z)
            p0 = data.GetPoint(idx0)
            p1 = data.GetPoint(idx1)
            p2 = data.GetPoint(idx2)
            p3 = data.GetPoint(idx3)

            # Retrieve scalar attribute fields (Pressure values)
            v0 = scalars.GetTuple1(idx0)
            v1 = scalars.GetTuple1(idx1)
            v2 = scalars.GetTuple1(idx2)
            v3 = scalars.GetTuple1(idx3)

            # Define cell edges in counterclockwise order starting directly from the bottom boundary
            edges = [
                (idx0, idx1, p0, p1, v0, v1), # Edge 0: Bottom edge
                (idx1, idx2, p1, p2, v1, v2), # Edge 1: Right edge
                (idx2, idx3, p2, p3, v2, v3), # Edge 2: Top edge
                (idx3, idx0, p3, p0, v3, v0)  # Edge 3: Left edge
            ]

            cell_intersections = []

            # 6. Execute Linear Interpolation with strict start-vertex ownership
            for edge in edges:
                va, vb = edge[4], edge[5]
                pa, pb = edge[2], edge[3]
                
                # Each edge checks its start vertex 'va'. If the isovalue lies 
                # strictly between va and vb, calculate the fractional interpolation point.
                # This mathematically guarantees zero missed crossings and zero double-counting.
                if va == isovalue:
                    cell_intersections.append(pa)
                elif (va < isovalue < vb) or (va > isovalue > vb):
                    t = (isovalue - va) / (vb - va)
                    x = pa[0] + t * (pb[0] - pa[0])
                    y = pa[1] + t * (pb[1] - pa[1])
                    z = pa[2] + t * (pb[2] - pa[2])
                    cell_intersections.append((x, y, z))

            # 7. Connect extracted intersection fragments sequentially based on CCW paths.
            # Unambiguous cells yield 2 points. Ambiguous cells yield 4 points.
            # Sequential connectivity pairs them seamlessly without case tables or lookups.
            if len(cell_intersections) >= 2:
                for idx in range(0, len(cell_intersections) - 1, 2):
                    pt_id1 = points.InsertNextPoint(cell_intersections[idx])
                    pt_id2 = points.InsertNextPoint(cell_intersections[idx + 1])
                    
                    line = vtk.vtkLine()
                    line.GetPointIds().SetId(0, pt_id1)
                    line.GetPointIds().SetId(1, pt_id2)
                    cell_array.InsertNextCell(line)

    # 8. Package global structures and write to a VTK PolyData file format (*.vtp)
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(points)
    polydata.SetLines(cell_array)

    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName("extracted_contour.vtp")
    writer.SetInputData(polydata)
    writer.Write()
    
    print("Contour extraction complete. Output saved successfully as: 'extracted_contour.vtp'")

if __name__ == "__main__":
    main()