package com.example;

/**
 * Matrix.java
 *
 * Represents a 2D matrix. Supports lightweight submatrix views (no data copy)
 * via an offset mechanism — this is crucial for zero-copy block decomposition.
 */
public class Matrix {

    // Backing data array shared between views
    private final double[][] data;

    // Offsets within the backing array (used for submatrix views)
    private final int rowOffset;
    private final int colOffset;

    // Logical dimensions of this matrix (or view)
    public final int rows;
    public final int cols;

    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------

    /** Creates a new zero-filled matrix of given dimensions. */
    public Matrix(int rows, int cols) {
        this.data      = new double[rows][cols];
        this.rowOffset = 0;
        this.colOffset = 0;
        this.rows      = rows;
        this.cols      = cols;
    }

    /** Wraps an existing 2D array without copying. */
    public Matrix(double[][] data) {
        this.data      = data;
        this.rowOffset = 0;
        this.colOffset = 0;
        this.rows      = data.length;
        this.cols      = data[0].length;
    }

    /** Private constructor used internally for submatrix views. */
    private Matrix(double[][] data, int rowOffset, int colOffset, int rows, int cols) {
        this.data      = data;
        this.rowOffset = rowOffset;
        this.colOffset = colOffset;
        this.rows      = rows;
        this.cols      = cols;
    }

    // -------------------------------------------------------------------------
    // Element access
    // -------------------------------------------------------------------------

    /** Returns element at logical position (r, c). */
    public double get(int r, int c) {
        return data[rowOffset + r][colOffset + c];
    }

    /** Sets element at logical position (r, c). */
    public void set(int r, int c, double val) {
        data[rowOffset + r][colOffset + c] = val;
    }

    // -------------------------------------------------------------------------
    // Submatrix view (zero-copy block decomposition)
    // -------------------------------------------------------------------------

    /**
     * Returns a lightweight VIEW into a rectangular subregion of this matrix.
     * No data is copied — reads/writes to the view go directly to the backing array.
     *
     * @param rowStart  starting row index (inclusive, relative to this view)
     * @param colStart  starting column index (inclusive, relative to this view)
     * @param numRows   number of rows in the subview
     * @param numCols   number of columns in the subview
     */
    public Matrix subView(int rowStart, int colStart, int numRows, int numCols) {
        return new Matrix(
            data,
            rowOffset + rowStart,
            colOffset + colStart,
            numRows,
            numCols
        );
    }

    // -------------------------------------------------------------------------
    // Utilities
    // -------------------------------------------------------------------------

    /** Creates a full deep copy of this matrix (new backing array). */
    public Matrix copy() {
        Matrix result = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result.set(i, j, get(i, j));
        return result;
    }

    /** Pretty-prints the matrix with fixed-width columns. */
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                sb.append(String.format("%8.2f", get(i, j)));
            }
            sb.append("\n");
        }
        return sb.toString();
    }
}
