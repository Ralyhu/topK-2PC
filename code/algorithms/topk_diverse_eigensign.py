from algorithms.subroutines.commons import *
from scipy.sparse import diags
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm

def topk_diverse_eigensign(signed_graph, k, lambd=1.0, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []
    N = signed_graph.number_of_nodes

    maskA = signed_graph.get_adjacency_matrix().copy() # adjacency matrix of the remaining graph

    nodes_occurrence = np.ones(N)

    for _ in range(k):
        # initialize the solution as empty
        solution_x = None
        solution_objective_function = np.finfo(float).min
        solution_threshold = None

        # build sparse diagonal B from occurrences
        B = diags(nodes_occurrence, offsets=0, shape=(N, N), format='csc')
        # get the eigenvector corresponding to the maximum eigenvalue
        maximum_eigenvector = np.squeeze(eigsh(maskA, k=1, which='LA', M=B)[1])

        #print("All in range? ", np.all((maximum_eigenvector >= -1) & (maximum_eigenvector <= 1)))

        # get the thresholds from the eigenvector
        #thresholds = {int(np.abs(element) * 1000) / 1000.0 for element in maximum_eigenvector}
        thresholds = set((np.abs(maximum_eigenvector) * 1000).astype(int) / 1000.0)

        # compute x for all the values of the threshold
        for threshold in thresholds:
            #x = np.array([np.sign(element) if np.abs(element) >= threshold else 0 for element in maximum_eigenvector])
            x = np.sign(maximum_eigenvector, where=np.abs(maximum_eigenvector)>=threshold, out=np.zeros_like(maximum_eigenvector))

            # update the solution if needed
            objective_function = evaluate_generalized_objective_function(signed_graph, x, B)
            if objective_function > solution_objective_function:
                solution_x = x
                solution_objective_function = objective_function
                solution_threshold = threshold
        #print("polarity: ", evaluate_objective_function(signed_graph, solution_x))
        #print("objective_function: ", solution_objective_function)
        # build the solution
        solution = build_solution(solution_x)
        if solution:
            idx = np.fromiter(solution, dtype=int)
            nodes_occurrence[idx] += lambd

        solutions_topK.append(solution_x)
        solutions_topK_objective_function.append(solution_objective_function)
        thresholds_topK.append(solution_threshold)

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK
