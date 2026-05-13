from algorithms.subroutines.commons import *
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm


def topk_eigensign(signed_graph, k, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []
    N = signed_graph.number_of_nodes

    mask = np.ones((N)) # list of nodes to be assigned
    maskA = signed_graph.get_adjacency_matrix().copy() # adjacency matrix of the remaining graph

    for _ in range(k):
        # if all nodes are already masked, stop early
        print("Mask: ", mask)
        if np.all(mask == 0):
            break
        # initialize the solution as empty
        solution_x = None
        solution_objective_function = np.finfo(float).min
        solution_threshold = None

        # get the eigenvector corresponding to the maximum eigenvalue
        maximum_eigenvector = np.squeeze(eigsh(maskA, k=1, which='LA')[1])
        # zero out eigenvector entries for already masked nodes
        maximum_eigenvector *= mask

        #print("All in range? ", np.all((maximum_eigenvector >= -1) & (maximum_eigenvector <= 1)))

        # get the thresholds from the eigenvector (exclude zero)
        #thresholds = {int(np.abs(element) * 1000) / 1000.0 for element in maximum_eigenvector}
        thresholds = {t for t in set((np.abs(maximum_eigenvector) * 1000).astype(int) / 1000.0) if t > 0}

        # compute x for all the values of the threshold
        for threshold in thresholds:
            #x = np.array([np.sign(element) if np.abs(element) >= threshold else 0 for element in maximum_eigenvector])
            x = np.sign(maximum_eigenvector, where=np.abs(maximum_eigenvector)>=threshold, out=np.zeros_like(maximum_eigenvector))
            # enforce mask so previously assigned nodes cannot reappear
            x *= mask

            # update the solution if needed
            objective_function = evaluate_objective_function(signed_graph, x)
            if objective_function > solution_objective_function:
                solution_x = x
                solution_objective_function = objective_function
                solution_threshold = threshold

        # build the solution
        solution = build_solution(solution_x)

        solutions_topK.append(solution_x)
        solutions_topK_objective_function.append(solution_objective_function)
        thresholds_topK.append(solution_threshold)

        # set the assigned nodes to be skipped in the next iteration
        for i in range(N):
            if solution_x[i] != 0:
                # remove all edges incident to the assigned nodes
                maskA[i,:] = maskA[i,:].multiply(0)
                maskA[:,i] = maskA[:,i].multiply(0)
                mask[i] = 0 # remove the assigned node from the remaining list

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK


def topk_random_eigensign(signed_graph, beta, k, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []
    N = signed_graph.number_of_nodes

    mask = np.ones((N)) # list of nodes to be assigned
    maskA = signed_graph.get_adjacency_matrix().copy() # adjacency matrix of the remaining graph

    for _ in range(k):
        # if all nodes are already masked, stop early
        if np.all(mask == 0):
            break
        # get the eigenvector corresponding to the maximum eigenvalue
        maximum_eigenvector = np.squeeze(eigsh(maskA, k=1, which='LA')[1])

        # consolidate beta
        if beta == 'l1':
            beta = np.linalg.norm(maximum_eigenvector, ord=1)
        elif beta == 'sqrt':
            beta = np.sqrt(signed_graph.number_of_nodes)
        else:
            beta = float(beta)

        # multiply the maximum eigenvector by beta
        maximum_eigenvector *= beta

        # compute x
        x = np.zeros(N, dtype=float)
        for node, element in enumerate(maximum_eigenvector):
            # check the probability for a certain number of times
            if np.random.choice((True, False), p=(min(np.abs(element), 1), max(1 - np.abs(element), 0))):
                x[node] = np.sign(element)
        # enforce mask so previously assigned nodes cannot reappear
        x *= mask

        # se tutti zero in x passa a iterazione successiva
        if np.all(x == 0):
            continue

       
        solution_objective_function = evaluate_objective_function(signed_graph, x)

        # build the solution
        solution = build_solution(x)

        solutions_topK.append(x)
        solutions_topK_objective_function.append(solution_objective_function)

        # set the assigned nodes to be skipped in the next iteration
        for i in range(N):
            if x[i] != 0:
                # remove all edges incident to the assigned nodes
                maskA[i,:] = maskA[i,:].multiply(0)
                maskA[:,i] = maskA[:,i].multiply(0)
                mask[i] = 0 # remove the assigned node from the remaining list

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK
