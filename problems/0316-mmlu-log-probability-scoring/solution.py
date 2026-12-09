import numpy as np
from scipy.special import softmax

def mmlu_log_prob_score(log_probs: list, correct_answers: list) -> dict:
    """
    Compute MMLU-style log-probability scoring metrics.
    
    Args:
        log_probs: List of lists, where each inner list contains 
                   log-probabilities for each answer choice
        correct_answers: List of correct answer indices (0-indexed)
    
    Returns:
        Dictionary with 'accuracy', 'predictions', and 'avg_correct_prob'
    """
    answers = [item.index(max(item)) for item in log_probs]
    probs = [softmax(item) for item in log_probs]
    correct_probs = [b[a] for a,b in zip(correct_answers,probs)]
    accuracy = sum([a == b for a, b in zip(answers, correct_answers)])/len(correct_answers)
    return {'accuracy':accuracy, 'predictions':answers, 'avg_correct_prob':np.mean(correct_probs)}
