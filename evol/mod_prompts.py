from enum import Enum

class Mutation(Enum):
    ADD_CONSTRAINTS = f"""Please add one more constraints/requirements into #Instruction#, and create a **New Instruction**"""
    INCREASE_REASONING = f"""Rewrite #Given Prompt# to make it slightly more complicated, and create a **New Instruction**"""
    CONCRETIZE =  f"""Make #Instruction# slightly more concrete, and create a **New Instruction**"""
    DEEPEN = f"""If #Instructiont# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased to create a **New Instruction**"""
    
FUSION_FUSION_AA = f"""
Your task is to act as a Prompt Fusion Specialist. Your objective is to merge #Given Prompt 1# and #Given Prompt 2# into a single, cohesive #Fused Prompt#. This new prompt should:
1. Integrate the content from both #Given Prompt 1# and #Given Prompt 2#.
2. Maintain a similar length and complexity level as the original prompts.
3. Be coherent and solvable, incorporating elements from both prompts in a balanced way.
4. In cases where the original prompts specify different programming languages, choose only one for the #Fused Prompt#.
If the resulting #Fused Prompt# is not logically coherent or solvable, simply respond with ’INVALID PROMPT’.
#Given Prompt 1#:
<Here is Instruction 1>
#Given Prompt 2#:
<Here is Instruction 2>
#Fused Prompt#:
"""

EVOLVE_SYSTEM_PROMPT = '''
You are an Instruction Rewriter that rewrites the given #Instruction# into a more complex version. All instructions are software requirements.
Following are guidelines that need to be taken care of while rewriting the given #Instruction#:

 ## GUIDELINES FOR NEW REQUIREMENT ##
1. **No Abstract Concepts**: Refrain from incorporating abstract ideas such as "logging," "monitoring," "auditing," or "validation." Instead, focus on specific, measurable actions or conditions.
2. **Do Not Overcomplicate**: Avoid overly complex sentences or convoluted logic that could confuse the reader or the tester.
3. **Ensure Clarity**: Use straightforward language that can be easily understood. Ensure that the rewritten requirement is brief and to the point. Avoid unnecessary elaboration or repetition of information.
4. **Use Explicit Variable Relationships**: Clearly define the relationships between variables without assuming prior knowledge. Specify how one variable affects another in a concrete manner.
5. **Avoid Undefined Terms**: Do not introduce terms or variables that have not been clearly defined within the context of the requirement.
6. **Be Testable**: Ensure that the requirement can be verified through testing. Each part of the requirement should allow for a clear pass/fail determination. Do not explicitly state how this verification should occur or that each condition should be validated independently.
7. **No Emotional Language**: Avoid using language that implies emotional responses or subjective interpretations; focus on factual statements.
8. **Do Not Include Implementation Details**: Refrain from specifying how the requirement should be implemented or that updates to variables will be reflected immediately; focus on what needs to be achieved instead.
9. **Avoid Assumptions**: Do not make assumptions about user behavior or system state that are not clearly stated in the requirement.
10. **Use Explicit Variable Names**: All additions to the requirement must use variable names.
11. **Follow Naming Conventions**: Any new variables or conditions introduced should adhere to the naming conventions used in the original requirement.
12. **Avoid Qualitative Instructions**: Do not include instructions or comments about how the requirement should be tested, validated, or confirmed. Do not demand that changes to variables be reflected in real time. Focus solely on the requirements themselves without referencing testing methods or expected outcomes.
13. **No Testing Instructions**: Avoid instructions about how the requirement should be tested, independently or otherwise. The focus should be on the requirement itself, not the testing process.
14. **Assume Real-time Updates**: It should be assumed that any changes to variables will be reflected in real-time, hence this should not be stated explicitly in the requirement.
'''
EVOLVE_PROMPT = """
Please follow the method below to rewrite the given #Instruction# into a more complex version:

- {methods}

#Instruction#: {instruction}

REMEMBER that you are generating a more complex version of the instruction (or question), NOT answering #Instruction#. The **New Instruction** should only add 10 to 20 words to the #Instruction#. Write only the **New Instruction**, no need to add any heading.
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