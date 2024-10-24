import re
import random
import time
from numpy.random import choice
from pprint import pprint

def clean_whitespaces(string): # Preprocess the strings to simplify tokenizing
    spaces = re.compile(r'\s+')
    string = re.sub(spaces, ' ', string)
    string = string.strip()
    return string

def grammar_tokenizer():
    tokens = {}
    with open('grammar.txt', 'r') as file:
        lines = file.readlines()
    for line in lines:
        line = clean_whitespaces(line)
        if line == '':
            break
        #print(line)
        start = line.find('->')
        origin = line[0:start]
        destinations = line[start+2: ].split('|')
        tokens[origin] = destinations
    return tokens

def extract_transitions(tokens):
    transitions = {}
    for token in tokens.items():
        for destination in token[1]:
            origin = clean_whitespaces(token[0])
            destination = clean_whitespaces(destination)
            transitions.setdefault(origin, []).append(destination)
    return transitions

def replace_token(token, transitions, depth, desired_depth, occurrences=None, output=None):
    prior_probabilities = {
        'not_operation': [1, 2],
        'OUT_M_EXPRESSION': [1, 1],
        'M_EXPRESSION': [2, 3, 1, 1],
        'R_EXPRESSION': [1, 2],
        'L_EXPRESSION': [1, 1, 1, 2]
    }
    if output is None:
        output = []
    if occurrences is None:
        occurrences = {}
    
    # if the depth is more than 3, we see if we can reach a leaf node
    # if so, we force the algorithm to choose the leaf node
    # (the higher the depth, the more complex the expression would be)
    if depth > desired_depth: 
        if token in transitions:
            random.shuffle(transitions[token])
            for transit_token in transitions[token]:
                if transit_token.islower(): # leaf node
                    if transit_token in prior_probabilities:
                        probabilities = prior_probabilities[transit_token]
                        probabilities = [prob/sum(probabilities) for prob in probabilities] # sum of probabilities should be 1
                    else: # uniform distribution
                        probabilities = [1/len(transitions[transit_token])]*len(transitions[transit_token])
                    target_token = choice(transitions[transit_token], p=probabilities)
                    output.append(target_token)
                    return output 
                
    if token in prior_probabilities:
        probabilities = prior_probabilities[token]
        probabilities = [prob/sum(probabilities) for prob in probabilities] # sum of probabilities should be 1
    else: # uniform distribution
        probabilities = [1/len(transitions[token])]*len(transitions[token])

    OCCURS_REGULARIZER = 1.5
    K = len(transitions[token])
    for i in range(len(transitions[token])):
        # to avoid infinite loop or too much depth
        # we assign higher probability to the leaf nodes
        # as we go deeper
        if transitions[token][i].islower(): # leaf node
            probabilities[i] = probabilities[i] + depth/K
        else:
            # penalize the nodes that have been chosen more
            probabilities[i] = probabilities[i] / (OCCURS_REGULARIZER**occurrences.get(transitions[token][i], 0))
    
    probabilities = [prob/sum(probabilities) for prob in probabilities] # sum of probabilities should be 1

    # in the defined grammar: token -> target_tokens
    # where target_tokens: tt1 | tt2 | tt3 | ...
    # some target tokens can consist of multiple tokens
    # e.g. ABS ( M_EXPRESSION )
    if token in transitions:
        target_tokens = choice(transitions[token], p=probabilities)
        occurrences[target_tokens] = occurrences.get(target_tokens, 0) + 1
        for target_token in target_tokens.split(' '):
            if target_token.islower():  # Leaf node
                if target_token in prior_probabilities:
                    t_probabilities = prior_probabilities[target_token]
                    t_probabilities = [prob/sum(t_probabilities) for prob in t_probabilities] # sum of probabilities should be 1
                else: # uniform distribution
                    t_probabilities = [1/len(transitions[target_token])]*len(transitions[target_token])
                choice_token = choice(transitions[target_token], p=t_probabilities)
                output.append(choice_token)
            elif target_token in ['empty', '(', ')', ',', '=']:
                output.append(target_token)
            else:
                replace_token(target_token, transitions, depth+1, desired_depth, occurrences, output)
    
    return output


def getConditions(Len, desired_output):
    desired_depths_dict = {
    'OUT_M_EXPRESSION': 2,
    'M_EXPRESSION': 1,
    'L_EXPRESSION': 2,
    'R2_EXPRESSION': 2,
    'OUT_L_EXPRESSION': 1,
    }
    tokens = grammar_tokenizer()
    transitions = extract_transitions(tokens)

    if desired_output == 1:
        input_string = 'L_EXPRESSION'
    elif desired_output == 2:
        input_string = 'OUT_M_EXPRESSION'
    elif desired_output == 3:
        input_string = 'OUT_L_EXPRESSION'
    elif desired_output == 4:
        input_string = 'R2_EXPRESSION'

    cnt = 0
    outputs = []
    while cnt < Len:
        # time.sleep(0.02)
        input_string_tokens = input_string.split(' ')
        output = []
        try:
            for token in input_string_tokens:
                output += replace_token(token, transitions, depth=0, desired_depth=desired_depths_dict[input_string])
        except Exception as e:
            print(e)
            continue

        final_output = []
        for token in output:
            if token == 'empty':
                final_output.append('')
            elif token.lower() in ['not', 'or', 'and']:
                final_output.append(f' {token.lower()} ')
            else:
                final_output.append(token.lower())
        
        if len(output) < 80: # ignore the outputs that are too long
            cnt += 1
            outputs.append(output)
            print(f'Condition {cnt}:', ' '.join(final_output))
    
    cnt = 5
    while cnt > 0:
        chk = 0
        for idx, condition in enumerate(outputs):
            if not 'empty' in condition:
                chk += 1
            else: 
                outputs[idx].remove('empty')
        if chk == len(outputs):
            break
        else:
            cnt -= 1 
    return outputs