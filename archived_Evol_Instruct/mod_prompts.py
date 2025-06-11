from enum import Enum

class Mutation(Enum):
    ADD_CONSTRAINTS = f"""Add a few more constraints or requirements to #Given Instruction#, and create a **New Instruction**"""
    INCREASE_REASONING = f"""Rewrite #Given Prompt# to make it slightly more complicated, and create a **New Instruction**"""
    CONCRETIZE =  f"""Make #Given Prompt# slightly more concrete, and create a **New Instruction**"""

EVOLVE_PROMPT = """
You are an Instruction Rewriter that rewrites the given #Instruction# into a more complex version.
Please follow the steps below to rewrite the given "#Instruction#" into a more complex version:

- {methods}

#Instruction#: {instruction}

REMEMBER that you are generating a more complex version of the instruction (or question), NOT answering #Instruction#. Follow the variable naming convention as in the #Instruction# as closely as possible. The ##New Instruction## should only add 10 to 20 words to the #Instruction#. Write only the ##New Instruction##, no need to add any heading.
"""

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


INSTRUCT_PROMPT = """
### Instruction ### 
Your task is to generate requirements describing a function.
- The requirements are written in a standard form and describe the value of an output based on inputs and constants. 
- Ensure the generated instructions follow the same format as the examples.
- Ensure all variable names in the instruction are distinct from each other. 
- Ensure the consistency of the names of the quantities throughout the instruction.
- Each requirement can only have one output.
- Make sure the instruction can be easily interpreted.
- Conditions enclosed within () brackets without additional information are always Boolean conditions, for example: '(varA)' implies the condition that value varA is true. Similarly '(!varA)' implies varA is False.
- Ensure if-else conditions are accurately defined. 
- Generate completely new  and diverse requirements related to mechanical engineering.

### EXAMPLES ###
{in_context_examples}

####################
Generate {num_generations} new requirements.
"""