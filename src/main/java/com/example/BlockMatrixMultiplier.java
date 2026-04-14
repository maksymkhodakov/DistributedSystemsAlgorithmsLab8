package com.example;

/**
 * BlockMatrixMultiplier.java
 *
 * Recursively decomposes matrix multiplication C = A × B into a computation
 * graph of smaller tasks by splitting A and B into 2×2 block partitions:
 *
 *       ┌ A11 │ A12 ┐       ┌ B11 │ B12 ┐       ┌ C11 │ C12 ┐
 *   A = │─────┼─────│   B = │─────┼─────│   C = │─────┼─────│
 *       └ A21 │ A22 ┘       └ B21 │ B22 ┘       └ C21 │ C22 ┘
 *
 * where each Cij is computed as:
 *   C11 = A11×B11 + A12×B21
 *   C12 = A11×B12 + A12×B22
 *   C21 = A21×B11 + A22×B21
 *   C22 = A21×B12 + A22×B22
 *
 * Recursion terminates when all three dimensions (m, k, n) of a sub-problem
 * are at or below the threshold L — at that point a leaf MULTIPLY node is
 * created for the base-case dense multiply.
 *
 * The resulting graph is a DAG that can be executed in topological order by
 * {@link ComputationGraph}.
 *
 * Graph structure per recursion level (one 2×2 decomposition step):
 *
 *   MUL(A11,B11)  MUL(A12,B21)           MUL(A11,B12)  MUL(A12,B22)
 *         \            /                         \            /
 *          ADD → C11                              ADD → C12
 *                 \                                     /
 *   MUL(A21,B11)  MUL(A22,B21)   ...       MUL(A21,B12)  MUL(A22,B22)
 *         \            /                         \            /
 *          ADD → C21                              ADD → C22
 *                  \__________  ASSEMBLE  _________/
 *                                  ↓
 *                                  C
 */
public class BlockMatrixMultiplier {

    /**
     * Maximum dimension (rows or cols) that a submatrix may have before being
     * split further. A module at a processing node can handle matrices of size
     * at most L × L.
     */
    private final int threshold;

    /** The computation graph being built. Shared across all recursive calls. */
    private final ComputationGraph graph;

    /**
     * Constructs a multiplier with the given block threshold L.
     *
     * @param threshold maximum submatrix dimension handled by a single module.
     *                  Must be ≥ 1.
     */
    public BlockMatrixMultiplier(int threshold) {
        if (threshold < 1) throw new IllegalArgumentException("Threshold must be >= 1");
        this.threshold = threshold;
        this.graph     = new ComputationGraph();
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------

    /**
     * Full pipeline: builds the computation graph for C = A × B, executes it,
     * and returns the result matrix.
     *
     * @param a left-hand matrix (m × k)
     * @param b right-hand matrix (k × n)
     * @return  result matrix C (m × n)
     * @throws IllegalArgumentException if inner dimensions don't match
     */
    public Matrix multiply(Matrix a, Matrix b) {
        validateDimensions(a, b);
        TaskNode root = buildGraph(a, b);
        graph.execute();
        return root.result;
    }

    /**
     * Builds the computation graph for C = A × B without executing it.
     * Call {@link #getGraph()}.execute() separately when ready.
     *
     * @return the root node whose {@code result} will hold C after execution.
     */
    public TaskNode buildGraph(Matrix a, Matrix b) {
        validateDimensions(a, b);
        return buildRecursive(a, b);
    }

    /** Returns the computation graph (for inspection or manual execution). */
    public ComputationGraph getGraph() {
        return graph;
    }

    // -------------------------------------------------------------------------
    // Core recursive graph builder
    // -------------------------------------------------------------------------

    /**
     * Recursively builds a sub-graph for the multiplication of submatrices A and B.
     *
     * BASE CASE (all dims ≤ threshold):
     *   Creates a single MULTIPLY leaf node. No further decomposition.
     *
     * RECURSIVE CASE (at least one dim > threshold):
     *   1. Splits A into quadrants A11, A12, A21, A22 (submatrix views, no copy).
     *   2. Splits B into quadrants B11, B12, B21, B22 (submatrix views, no copy).
     *   3. Recursively builds sub-graphs for the 8 required partial products.
     *   4. Creates ADD nodes to combine partial products into each Cij.
     *   5. Creates one ASSEMBLE node to merge [C11,C12,C21,C22] into C.
     *
     * @param a submatrix of A (m × k)
     * @param b submatrix of B (k × n)
     * @return  the root node of the sub-graph (MULTIPLY or ASSEMBLE)
     */
    private TaskNode buildRecursive(Matrix a, Matrix b) {

        // ── BASE CASE ─────────────────────────────────────────────────────────
        // All three dimensions fit within threshold L: this sub-problem can be
        // handled directly by a single processing module.
        if (a.rows <= threshold && a.cols <= threshold && b.cols <= threshold) {
            TaskNode leaf = TaskNode.multiply(a, b);
            graph.addNode(leaf);
            return leaf;
        }

        // ── RECURSIVE CASE ────────────────────────────────────────────────────
        // Compute split points (integer division; second half absorbs remainder)
        int aRowHalf = a.rows / 2;
        int aColHalf = a.cols / 2;  // also = b.rows / 2 (inner dimension)
        int bColHalf = b.cols / 2;

        int aRow2 = a.rows - aRowHalf;   // rows in bottom half of A
        int aCol2 = a.cols - aColHalf;   // cols in right half of A = rows in bottom half of B
        int bCol2 = b.cols - bColHalf;   // cols in right half of B

        // ── Partition A into 2×2 blocks (submatrix views — zero copy) ─────────
        Matrix a11 = a.subView(0,        0,        aRowHalf, aColHalf);
        Matrix a12 = a.subView(0,        aColHalf, aRowHalf, aCol2);
        Matrix a21 = a.subView(aRowHalf, 0,        aRow2,    aColHalf);
        Matrix a22 = a.subView(aRowHalf, aColHalf, aRow2,    aCol2);

        // ── Partition B into 2×2 blocks (submatrix views — zero copy) ─────────
        Matrix b11 = b.subView(0,        0,        aColHalf, bColHalf);
        Matrix b12 = b.subView(0,        bColHalf, aColHalf, bCol2);
        Matrix b21 = b.subView(aColHalf, 0,        aCol2,    bColHalf);
        Matrix b22 = b.subView(aColHalf, bColHalf, aCol2,    bCol2);

        // ── Build sub-graphs for 8 partial products ───────────────────────────
        // Each of these calls either hits the base case (leaf node) or
        // recurses further, building deeper sub-graphs.

        // Partial products needed for C11 = A11×B11 + A12×B21
        TaskNode mul_c11_1 = buildRecursive(a11, b11);
        TaskNode mul_c11_2 = buildRecursive(a12, b21);

        // Partial products needed for C12 = A11×B12 + A12×B22
        TaskNode mul_c12_1 = buildRecursive(a11, b12);
        TaskNode mul_c12_2 = buildRecursive(a12, b22);

        // Partial products needed for C21 = A21×B11 + A22×B21
        TaskNode mul_c21_1 = buildRecursive(a21, b11);
        TaskNode mul_c21_2 = buildRecursive(a22, b21);

        // Partial products needed for C22 = A21×B12 + A22×B22
        TaskNode mul_c22_1 = buildRecursive(a21, b12);
        TaskNode mul_c22_2 = buildRecursive(a22, b22);

        // ── Create ADD nodes (combine partial products into Cij blocks) ────────
        TaskNode c11 = TaskNode.add(mul_c11_1, mul_c11_2);  // C11 = A11×B11 + A12×B21
        TaskNode c12 = TaskNode.add(mul_c12_1, mul_c12_2);  // C12 = A11×B12 + A12×B22
        TaskNode c21 = TaskNode.add(mul_c21_1, mul_c21_2);  // C21 = A21×B11 + A22×B21
        TaskNode c22 = TaskNode.add(mul_c22_1, mul_c22_2);  // C22 = A21×B12 + A22×B22

        graph.addNode(c11);
        graph.addNode(c12);
        graph.addNode(c21);
        graph.addNode(c22);

        // ── Create ASSEMBLE node (merge four quadrants into full C) ────────────
        TaskNode assemble = TaskNode.assemble(c11, c12, c21, c22, a.rows, b.cols);
        graph.addNode(assemble);

        return assemble;
    }

    // -------------------------------------------------------------------------
    // Validation
    // -------------------------------------------------------------------------

    private void validateDimensions(Matrix a, Matrix b) {
        if (a.cols != b.rows) {
            throw new IllegalArgumentException(
                "Incompatible matrix dimensions: A is " + a.rows + "×" + a.cols
                + " but B is " + b.rows + "×" + b.cols
                + " (A.cols must equal B.rows)"
            );
        }
    }
}
