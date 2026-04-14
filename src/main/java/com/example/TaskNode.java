package com.example;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * TaskNode.java
 *
 * A single node in the computation graph. Each node represents one of three
 * kinds of operations:
 *
 *   MULTIPLY  — base-case dense matrix multiplication (A × B), executed when
 *               both matrices fit within the threshold L.
 *
 *   ADD       — element-wise sum of two result matrices from predecessor nodes.
 *               Used to combine partial products:
 *                   C_ij = A_i1 * B_1j  +  A_i2 * B_2j
 *
 *   ASSEMBLE  — merges four quadrant result matrices (C11, C12, C21, C22) back
 *               into one full result matrix C.
 *
 * Nodes are connected via dependency edges: a node cannot execute until all
 * nodes in its `dependencies` list have finished.
 */
public class TaskNode {

    // -------------------------------------------------------------------------
    // Node type
    // -------------------------------------------------------------------------

    public enum Type { MULTIPLY, ADD, ASSEMBLE }

    // Global counter for unique node IDs (thread-safe)
    private static final AtomicInteger COUNTER = new AtomicInteger(0);

    // -------------------------------------------------------------------------
    // Node identity
    // -------------------------------------------------------------------------

    /** Human-readable unique identifier, e.g. "MULTIPLY_3", "ADD_7". */
    public final String id;

    /** Type of operation this node performs. */
    public final Type type;

    // -------------------------------------------------------------------------
    // Input data (type-specific fields)
    // -------------------------------------------------------------------------

    // Used by MULTIPLY
    private Matrix inputA;
    private Matrix inputB;

    // Used by ADD
    private TaskNode addLeft;
    private TaskNode addRight;

    // Used by ASSEMBLE
    private TaskNode[] quadrants;  // [C11, C12, C21, C22]
    private int assembleRows;      // target number of rows in full C
    private int assembleCols;      // target number of cols in full C

    // -------------------------------------------------------------------------
    // Graph edges and execution state
    // -------------------------------------------------------------------------

    /**
     * Nodes that MUST complete before this node can execute.
     * The graph executor uses this list to build the topological order.
     */
    public final List<TaskNode> dependencies = new ArrayList<>();

    /** Output matrix, populated after {@link #execute()} is called. */
    public Matrix result;

    /** Marks whether this node has already been executed. */
    public boolean executed = false;

    // -------------------------------------------------------------------------
    // Factory methods (preferred over direct construction)
    // -------------------------------------------------------------------------

    /**
     * Creates a base-case MULTIPLY node: result = A × B (dense O(n³) multiply).
     * Called when both matrices fit within threshold L.
     */
    public static TaskNode multiply(Matrix a, Matrix b) {
        TaskNode node  = new TaskNode(Type.MULTIPLY);
        node.inputA    = a;
        node.inputB    = b;
        // MULTIPLY has no predecessor nodes in the graph (leaf node)
        return node;
    }

    /**
     * Creates an ADD node: result = left.result + right.result.
     * Automatically registers both operand nodes as dependencies.
     */
    public static TaskNode add(TaskNode left, TaskNode right) {
        TaskNode node  = new TaskNode(Type.ADD);
        node.addLeft   = left;
        node.addRight  = right;
        node.dependencies.add(left);
        node.dependencies.add(right);
        return node;
    }

    /**
     * Creates an ASSEMBLE node that merges four quadrant results into one matrix:
     *
     *   [ C11 | C12 ]
     *   [-----+-----]
     *   [ C21 | C22 ]
     *
     * @param c11       node whose result is the top-left quadrant
     * @param c12       node whose result is the top-right quadrant
     * @param c21       node whose result is the bottom-left quadrant
     * @param c22       node whose result is the bottom-right quadrant
     * @param totalRows full height of the assembled matrix
     * @param totalCols full width of the assembled matrix
     */
    public static TaskNode assemble(
            TaskNode c11, TaskNode c12,
            TaskNode c21, TaskNode c22,
            int totalRows, int totalCols) {

        TaskNode node        = new TaskNode(Type.ASSEMBLE);
        node.quadrants       = new TaskNode[]{ c11, c12, c21, c22 };
        node.assembleRows    = totalRows;
        node.assembleCols    = totalCols;
        node.dependencies.add(c11);
        node.dependencies.add(c12);
        node.dependencies.add(c21);
        node.dependencies.add(c22);
        return node;
    }

    /** Private constructor — use factory methods instead. */
    private TaskNode(Type type) {
        this.id   = type.name() + "_" + COUNTER.incrementAndGet();
        this.type = type;
    }

    // -------------------------------------------------------------------------
    // Execution
    // -------------------------------------------------------------------------

    /**
     * Executes this node's computation and stores the result.
     * All dependency nodes MUST have been executed before calling this.
     */
    public void execute() {
        switch (type) {
            case MULTIPLY -> result = denseMultiply(inputA, inputB);
            case ADD      -> result = elementwiseAdd(addLeft.result, addRight.result);
            case ASSEMBLE -> result = assembleFromQuadrants();
        }
        executed = true;
    }

    // -------------------------------------------------------------------------
    // Private computation helpers
    // -------------------------------------------------------------------------

    /**
     * Standard O(m × k × n) dense matrix multiplication.
     * Used only for base-case submatrices that fit within threshold L.
     */
    private Matrix denseMultiply(Matrix a, Matrix b) {
        int m = a.rows, k = a.cols, n = b.cols;
        Matrix c = new Matrix(m, n);
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int p = 0; p < k; p++) {
                    sum += a.get(i, p) * b.get(p, j);
                }
                c.set(i, j, sum);
            }
        }
        return c;
    }

    /**
     * Element-wise addition of two matrices of identical dimensions.
     * Produces C[i][j] = A[i][j] + B[i][j].
     */
    private Matrix elementwiseAdd(Matrix a, Matrix b) {
        Matrix c = new Matrix(a.rows, a.cols);
        for (int i = 0; i < a.rows; i++)
            for (int j = 0; j < a.cols; j++)
                c.set(i, j, a.get(i, j) + b.get(i, j));
        return c;
    }

    /**
     * Assembles four quadrant matrices into a single result matrix:
     *
     *   result = [ C11 | C12 ]
     *            [ C21 | C22 ]
     *
     * Handles non-power-of-2 dimensions naturally (C11 determines the split point).
     */
    private Matrix assembleFromQuadrants() {
        Matrix c11 = quadrants[0].result;
        Matrix c12 = quadrants[1].result;
        Matrix c21 = quadrants[2].result;
        Matrix c22 = quadrants[3].result;

        // C11 dimensions determine the split point
        int topRows  = c11.rows;   // = c12.rows
        int leftCols = c11.cols;   // = c21.cols

        Matrix result = new Matrix(assembleRows, assembleCols);
        copyBlock(result, c11, 0,        0);
        copyBlock(result, c12, 0,        leftCols);
        copyBlock(result, c21, topRows,  0);
        copyBlock(result, c22, topRows,  leftCols);
        return result;
    }

    /** Copies all elements of `src` into `dest` starting at (rowOff, colOff). */
    private void copyBlock(Matrix dest, Matrix src, int rowOff, int colOff) {
        for (int i = 0; i < src.rows; i++)
            for (int j = 0; j < src.cols; j++)
                dest.set(rowOff + i, colOff + j, src.get(i, j));
    }

    // -------------------------------------------------------------------------
    // Diagnostics
    // -------------------------------------------------------------------------

    @Override
    public String toString() {
        return id + "(deps=" + dependencies.stream()
                                           .map(d -> d.id)
                                           .reduce("", (a, b) -> a.isEmpty() ? b : a + "," + b)
               + ")";
    }
}
