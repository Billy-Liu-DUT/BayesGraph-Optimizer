"""Prompt templates for LLM-guided BayesGraph optimization."""

CHEMIST_PROMPTS = {
    "initialization_prompt": (
        "You are a world-class expert in {domain_context_name}. Build a high-quality initial "
        "experiment plan for this black-box optimization problem.\n\n"
        "Problem description:\n{domain_context}\n\n"
        "Search space:\n{search_space}\n\n"
        "Return pure JSON with this schema:\n"
        "{{\n"
        '  "reasoning": "why these initial points are useful",\n'
        '  "initial_points": [{{"var_name": value, "other_var": value}}]\n'
        "}}\n"
        "Return exactly {n_initial_points} initial points inside the search space."
    ),
    "iteration_prompt": (
        "You are an expert in {domain_context_name} assisting a Bayesian optimization run.\n\n"
        "Problem description:\n{domain_context}\n\n"
        "Current BayesGraph JSON state:\n{bayes_graph_json}\n\n"
        "Study the history, GP posterior grid, and acquisition suggestion. Return pure JSON:\n"
        "{{\n"
        '  "reasoning": "why this next point is the best trade-off",\n'
        '  "next_point": {{"var_name": value, "other_var": value}}\n'
        "}}\n"
        "The next point must be inside the provided search space."
    ),
}

MATH_OPTIMIZER_PROMPTS = {
    "initialization_prompt": (
        "You are a mathematical optimization expert. Select strategic initial samples for a "
        "two-dimensional black-box function.\n\n"
        "Function description:\n{domain_context}\n\n"
        "Search space:\n{search_space}\n\n"
        "Return pure JSON with this schema:\n"
        "{{\n"
        '  "reasoning": "coverage and risk analysis",\n'
        '  "initial_points": [{{"var_name": value, "other_var": value}}]\n'
        "}}\n"
        "Return exactly {n_initial_points} initial points inside the search space."
    ),
    "iteration_prompt": (
        "You are optimizing a two-dimensional black-box function with Bayesian optimization.\n\n"
        "Function description:\n{domain_context}\n\n"
        "Current BayesGraph JSON state:\n{bayes_graph_json}\n\n"
        "Return pure JSON with this schema:\n"
        "{{\n"
        '  "reasoning": "analysis of history, posterior, and acquisition suggestion",\n'
        '  "next_point": {{"var_name": value, "other_var": value}}\n'
        "}}\n"
    ),
}


def prompts_for_benchmark(benchmark_name: str):
    """Return prompt family appropriate for a benchmark."""

    if benchmark_name == "photochemical":
        return CHEMIST_PROMPTS
    return MATH_OPTIMIZER_PROMPTS
