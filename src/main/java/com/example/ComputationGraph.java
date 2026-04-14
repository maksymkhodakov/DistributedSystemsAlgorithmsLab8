package com.example;

import java.util.*;

/**
 * ComputationGraph.java
 *
 * A directed acyclic graph (DAG) of {@link TaskNode}s.
 *
 * Nodes are added as the recursive graph-builder traverses the matrix
 * decomposition tree. The graph is then executed via Kahn's algorithm:
 * a BFS-based topological sort that processes nodes in dependency order.
 *
 * Execution order guarantee:
 *   For every edge (A → B) meaning "B depends on A",
 *   node A is always executed before node B.
 *
 * Cycle detection:
 *   If the graph contains a cycle, an exception is thrown after execution
 *   because not all nodes will be reachable.
 */
public class ComputationGraph {

    /** All nodes in the graph, in insertion order (roughly topological). */
    private final List<TaskNode> nodes = new ArrayList<>();

    // -------------------------------------------------------------------------
    // Graph construction
    // -------------------------------------------------------------------------

    /**
     * Registers a node in the graph.
     * Must be called for every node produced by the graph builder.
     */
    public void addNode(TaskNode node) {
        nodes.add(node);
    }

    /** Returns the total number of nodes in the graph. */
    public int size() {
        return nodes.size();
    }

    // -------------------------------------------------------------------------
    // Graph execution (Kahn's algorithm)
    // -------------------------------------------------------------------------

    /**
     * Executes all nodes in topological order using Kahn's BFS algorithm:
     *
     *  1. Compute in-degree for every node (number of unresolved dependencies).
     *  2. Seed a ready-queue with all zero-in-degree nodes (leaves = MULTIPLY).
     *  3. Process the queue: execute each ready node, then decrement the
     *     in-degree of its dependents. When a dependent reaches in-degree 0,
     *     it joins the ready queue.
     *
     * This naturally expresses the data-flow constraints of the block
     * matrix multiplication:
     *   - MULTIPLY nodes are leaves (no deps) → execute first.
     *   - ADD nodes depend on two MULTIPLY/ADD nodes → execute after both.
     *   - ASSEMBLE nodes depend on four ADD nodes → execute last per level.
     *
     * @throws IllegalStateException if a cycle is detected in the graph.
     */
    public void execute() {
        // Step 1: build in-degree map and reverse-edge map (node → its consumers)
        Map<TaskNode, Integer>        inDegree   = new HashMap<>();
        Map<TaskNode, List<TaskNode>> consumers  = new HashMap<>();

        for (TaskNode node : nodes) {
            inDegree.put(node, node.dependencies.size());
            consumers.put(node, new ArrayList<>());
        }

        // For each node, register itself as a consumer of each dependency
        for (TaskNode node : nodes) {
            for (TaskNode dep : node.dependencies) {
                consumers.get(dep).add(node);
            }
        }

        // Step 2: seed the queue with all ready (zero-dependency) nodes
        Queue<TaskNode> ready = new ArrayDeque<>();
        for (TaskNode node : nodes) {
            if (inDegree.get(node) == 0) {
                ready.add(node);
            }
        }

        // Step 3: process the ready queue
        int executedCount = 0;
        while (!ready.isEmpty()) {
            TaskNode current = ready.poll();

            // Execute the node (its deps are guaranteed to be done)
            current.execute();
            executedCount++;

            // Notify consumers: decrement their in-degree
            for (TaskNode consumer : consumers.get(current)) {
                int remaining = inDegree.get(consumer) - 1;
                inDegree.put(consumer, remaining);
                if (remaining == 0) {
                    ready.add(consumer);   // consumer is now ready
                }
            }
        }

        // Cycle detection: if some nodes were never reached, there's a cycle
        if (executedCount != nodes.size()) {
            throw new IllegalStateException(
                "Cycle detected in computation graph! Executed " + executedCount
                + " of " + nodes.size() + " nodes."
            );
        }
    }

    // -------------------------------------------------------------------------
    // Diagnostics
    // -------------------------------------------------------------------------

    /**
     * Prints a human-readable representation of the graph:
     * each node with its type and its dependency list.
     */
    public void printGraph() {
        System.out.println("╔══════════════════════════════════════════╗");
        System.out.println("║          Computation Graph               ║");
        System.out.println("╠══════════════════════════════════════════╣");

        // Group by type for clarity
        long multiply = nodes.stream().filter(n -> n.type == TaskNode.Type.MULTIPLY).count();
        long add      = nodes.stream().filter(n -> n.type == TaskNode.Type.ADD).count();
        long assemble = nodes.stream().filter(n -> n.type == TaskNode.Type.ASSEMBLE).count();

        System.out.printf("║  MULTIPLY: %-4d ADD: %-4d ASSEMBLE: %-4d║%n",
                          multiply, add, assemble);
        System.out.println("╠══════════════════════════════════════════╣");

        for (TaskNode node : nodes) {
            String deps = node.dependencies.isEmpty()
                ? "none"
                : node.dependencies.stream()
                                   .map(d -> d.id)
                                   .reduce((a, b) -> a + ", " + b)
                                   .orElse("");
            System.out.printf("║  %-18s ← [%s]%n", node.id, deps);
        }
        System.out.println("╚══════════════════════════════════════════╝");
    }
}
