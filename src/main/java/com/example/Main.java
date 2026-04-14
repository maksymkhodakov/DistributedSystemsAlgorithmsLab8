package com.example;

import java.util.Random;

/**
 * Main.java
 *
 * Test suite for the graph-based block matrix multiplier.
 *
 * Tests cover:
 *   1. Small 4×4 matrices, threshold L=2 (manual verification)
 *   2. Power-of-2 sizes: 8×8 with L=2
 *   3. Non-power-of-2 sizes: 5×5, 6×4 with L=2
 *   4. Threshold equals matrix size (single MULTIPLY leaf — no splitting)
 *   5. Non-square matrices: (3×5) × (5×4)
 *   6. Large matrices: 32×32 and 64×64 with L=4, verified against naive multiply
 *   7. Graph structure inspection: node counts at different thresholds
 */
public class Main {

    public static void main(String[] args) {
        test1_small4x4();
        test2_8x8_powerOf2();
        test3_nonPowerOf2_5x5();
        test4_thresholdEqualsSize();
        test5_nonSquare();
        test6_large32x32();
        test7_graphStructure();

        System.out.println("\n✅  All tests passed.");
    }

    // =========================================================================
    // Test 1 — Small 4×4 matrices, threshold L=2 (with matrix print)
    // =========================================================================
    static void test1_small4x4() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 1: 4×4 matrices, threshold L=2");
        System.out.println("══════════════════════════════════════════");

        double[][] dataA = {
            {1, 2, 3, 4},
            {5, 6, 7, 8},
            {9, 10, 11, 12},
            {13, 14, 15, 16}
        };
        double[][] dataB = {
            {1, 0, 0, 1},
            {0, 1, 0, 1},
            {0, 0, 1, 1},
            {1, 1, 1, 1}
        };

        Matrix A = new Matrix(dataA);
        Matrix B = new Matrix(dataB);

        System.out.println("A =");
        System.out.print(A);
        System.out.println("B =");
        System.out.print(B);

        Matrix expected = naiveMultiply(A, B);
        System.out.println("Expected C = A×B:");
        System.out.print(expected);

        BlockMatrixMultiplier mult = new BlockMatrixMultiplier(2);
        Matrix C = mult.multiply(A, B);
        System.out.println("Graph result C:");
        System.out.print(C);

        System.out.println("Graph nodes: " + mult.getGraph().size());
        mult.getGraph().printGraph();

        assertCorrect("Test 1", C, expected);
    }

    // =========================================================================
    // Test 2 — 8×8 power-of-2, threshold L=2
    // =========================================================================
    static void test2_8x8_powerOf2() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 2: 8×8 matrices, threshold L=2");
        System.out.println("══════════════════════════════════════════");

        Matrix A = randomMatrix(8, 8, 1);
        Matrix B = randomMatrix(8, 8, 2);
        Matrix expected = naiveMultiply(A, B);

        BlockMatrixMultiplier mult = new BlockMatrixMultiplier(2);
        Matrix C = mult.multiply(A, B);

        System.out.println("Graph nodes: " + mult.getGraph().size());
        assertCorrect("Test 2", C, expected);
    }

    // =========================================================================
    // Test 3 — Non-power-of-2 matrices (5×5, then 6×5 × 5×7)
    // =========================================================================
    static void test3_nonPowerOf2_5x5() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 3: Non-power-of-2 (5×5, 6×5 × 5×7)");
        System.out.println("══════════════════════════════════════════");

        // 5×5
        Matrix A5 = randomMatrix(5, 5, 10);
        Matrix B5 = randomMatrix(5, 5, 11);
        assertCorrect("Test 3a (5×5)",
            new BlockMatrixMultiplier(2).multiply(A5, B5),
            naiveMultiply(A5, B5));

        // 6×5 × 5×7 (non-square, non-power-of-2)
        Matrix A6 = randomMatrix(6, 5, 20);
        Matrix B7 = randomMatrix(5, 7, 21);
        assertCorrect("Test 3b (6×5 × 5×7)",
            new BlockMatrixMultiplier(2).multiply(A6, B7),
            naiveMultiply(A6, B7));

        System.out.println("  → Both passed.");
    }

    // =========================================================================
    // Test 4 — Threshold equals matrix size (should produce a single MULTIPLY node)
    // =========================================================================
    static void test4_thresholdEqualsSize() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 4: threshold = matrix size (no split)");
        System.out.println("══════════════════════════════════════════");

        Matrix A = randomMatrix(4, 4, 30);
        Matrix B = randomMatrix(4, 4, 31);

        BlockMatrixMultiplier mult = new BlockMatrixMultiplier(4);  // L=4, matrix is 4×4
        Matrix C = mult.multiply(A, B);

        System.out.println("Graph nodes: " + mult.getGraph().size() + " (expected 1)");
        if (mult.getGraph().size() != 1) {
            throw new AssertionError("Expected exactly 1 node, got " + mult.getGraph().size());
        }
        assertCorrect("Test 4", C, naiveMultiply(A, B));
    }

    // =========================================================================
    // Test 5 — Rectangular non-square matrices: 3×5 × 5×4
    // =========================================================================
    static void test5_nonSquare() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 5: Non-square (3×5) × (5×4), L=2");
        System.out.println("══════════════════════════════════════════");

        Matrix A = randomMatrix(3, 5, 40);
        Matrix B = randomMatrix(5, 4, 41);
        Matrix expected = naiveMultiply(A, B);

        BlockMatrixMultiplier mult = new BlockMatrixMultiplier(2);
        Matrix C = mult.multiply(A, B);

        System.out.println("Graph nodes: " + mult.getGraph().size());
        assertCorrect("Test 5", C, expected);
    }

    // =========================================================================
    // Test 6 — Large matrices 32×32 and 64×64 with L=4
    // =========================================================================
    static void test6_large32x32() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 6: Large matrices (32×32, 64×64), L=4");
        System.out.println("══════════════════════════════════════════");

        // 32×32
        Matrix A32 = randomMatrix(32, 32, 50);
        Matrix B32 = randomMatrix(32, 32, 51);
        BlockMatrixMultiplier mult32 = new BlockMatrixMultiplier(4);
        Matrix C32 = mult32.multiply(A32, B32);
        System.out.println("32×32 graph nodes: " + mult32.getGraph().size());
        assertCorrect("Test 6a (32×32)", C32, naiveMultiply(A32, B32));

        // 64×64
        Matrix A64 = randomMatrix(64, 64, 60);
        Matrix B64 = randomMatrix(64, 64, 61);
        BlockMatrixMultiplier mult64 = new BlockMatrixMultiplier(4);
        Matrix C64 = mult64.multiply(A64, B64);
        System.out.println("64×64 graph nodes: " + mult64.getGraph().size());
        assertCorrect("Test 6b (64×64)", C64, naiveMultiply(A64, B64));
    }

    // =========================================================================
    // Test 7 — Graph structure: verify node counts grow as expected
    // =========================================================================
    static void test7_graphStructure() {
        System.out.println("\n══════════════════════════════════════════");
        System.out.println("  Test 7: Graph structure analysis");
        System.out.println("══════════════════════════════════════════");

        int[] sizes     = {2, 4, 8, 16};
        int[] thresholds = {1, 2, 4};

        System.out.printf("%-8s %-12s %-12s%n", "Size", "Threshold", "Nodes");
        System.out.println("─".repeat(34));

        for (int size : sizes) {
            for (int L : thresholds) {
                if (L >= size) continue; // would produce single-node graph
                Matrix A = randomMatrix(size, size, 99);
                Matrix B = randomMatrix(size, size, 100);
                BlockMatrixMultiplier mult = new BlockMatrixMultiplier(L);
                mult.buildGraph(A, B);  // build only, don't execute
                System.out.printf("%-8d %-12d %-12d%n", size, L, mult.getGraph().size());
            }
        }
    }

    // =========================================================================
    // Helpers
    // =========================================================================

    /** Naive O(m×k×n) matrix multiply — used as ground truth for verification. */
    static Matrix naiveMultiply(Matrix a, Matrix b) {
        int m = a.rows, k = a.cols, n = b.cols;
        Matrix c = new Matrix(m, n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int p = 0; p < k; p++)
                    sum += a.get(i, p) * b.get(p, j);
                c.set(i, j, sum);
            }
        return c;
    }

    /** Generates a deterministic random matrix (seeded for reproducibility). */
    static Matrix randomMatrix(int rows, int cols, long seed) {
        Random rand = new Random(seed);
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m.set(i, j, rand.nextInt(10));
        return m;
    }

    /** Checks element-wise equality within floating-point tolerance. */
    static boolean matricesEqual(Matrix a, Matrix b, double eps) {
        if (a.rows != b.rows || a.cols != b.cols) return false;
        for (int i = 0; i < a.rows; i++)
            for (int j = 0; j < a.cols; j++)
                if (Math.abs(a.get(i, j) - b.get(i, j)) > eps) return false;
        return true;
    }

    static void assertCorrect(String label, Matrix actual, Matrix expected) {
        if (matricesEqual(actual, expected, 1e-9)) {
            System.out.println("  ✔ " + label + ": PASSED");
        } else {
            System.out.println("  ✘ " + label + ": FAILED");
            System.out.println("  Expected:\n" + expected);
            System.out.println("  Actual:\n"   + actual);
            throw new AssertionError(label + " failed: result mismatch");
        }
    }
}
