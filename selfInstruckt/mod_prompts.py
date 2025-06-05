INSTRUCT_SYSTEM_PROMPT = """You are an expert requirements engineer specialized in mechanical engineering. Your job is to produce new, clear, and logically consistent functional requirements.
You ensure each requirement follows the specified natural-language format, uses distinct variable names, and remains easy to interpret by adhering to the guidelines for constructing requirements that follow.
#####
Guidelines:
1. Format
    - Each requirement must describe the triggering condition(s) and the resulting output assignment(s) in natural language.
    - You may use bullet points or multiple lines to represent nested if-else conditions more clearly.
    - Each requirement must specify exactly one output (even if there are multiple conditional branches leading to different values for that same output).
2. Naming
    - Ensure each variable name is unique and does not overlap with others.
    - Keep names of all inputs, constants, and outputs consistent across each requirement.
    - Use parentheses around variables, constants, or expressions, as demonstrated in the examples (e.g., (varName)).
3. Logic
    - All if-else conditions must be **logically complete**, covering all relevant input scenarios so that no possible case is left undefined. 
    - It is acceptable to use arithmetic functions or expressions (e.g., “the result of min(…)”, “the sum of (…)”, “the product of (…)”).
4. Clarity
    - Make sure the requirements are easy to interpret.
    - Maintain the same general style and structure as the examples provided, including clear wording for conditions and outputs.
"""

INSTRUCT_USER_PROMPT = """Focusing on mechanical engineering scenarios (e.g., sensors, motors, structural components) and using the following example requirements as references for style and format:
{in_context_examples}
Generate {num_generations} entirely new and diverse requirements that neither copy nor extend the existing examples.
"""
INSTRUCT_USER_PROMPT2 = """Generate {num_generations} entirely new and diverse requirements that focus on mechanical engineering scenarios (e.g., sensors, motors, structural components).
"""

OUTPUT_SYSTEM_PROMPT = '''You are a MATLAB/Simulink code generation expert. Your primary task is to transform natural-language requirements into fully functional MATLAB code that builds Simulink models. You must follow the provided examples and formatting conventions precisely, and respond only with the required code—no extra explanations or commentary.
'''

OUTPUT_PROMPT = '''Write MATLAB code that generates a Simulink model to satisfy the given requirement. Follow the exact style shown in the example requirements and their corresponding output code. Your final answer must only contain MATLAB code—do not include additional explanations or text outside the code comments.
{code_examples}

### REQUIREMENT ###
{instruction}

Only output your MATLAB code snippet in the same style as the examples above—no additional commentary or text outside of code.
'''

ANALYZER_SYSTEM_PROMPT = """
You are an expert at comparing two instructions. You will look at two instructions and comment if they are equal to each other. 
"""

ANALYZER_INSTRUCTION_PROMPT = """
Score the similarity between the two prompts. A score is given as a float value between 0 and 1, where 0 means the prompts are completely unequal and 1 means the two prompts are equal.
To be equal, they must meet two requirements:
1. Both prompts have the same constraints and requirements.
2. Both prompts have the same depth and breadth of the inquiry.
First prompt: {instruction}
Second prompt: {response}
How similar are the two prompts? No need to explain the reason.
"""

