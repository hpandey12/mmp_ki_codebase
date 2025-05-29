from enum import Enum

class Mutation(Enum):
    
    ADD_CONSTRAINTS = f"""Please add one more constraints/requirements into #Instruction#, and create a **New Instruction**"""
    INCREASE_REASONING = f"""Rewrite #Given Prompt# to make it slightly more complicated, and create a **New Instruction**"""
    CONCRETIZE =  f"""Make #Instruction# slightly more concrete, and create a **New Instruction**"""
    DEEPEN = f"""If #Instructiont# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased to create a **New Instruction**"""
    #ADD_CONSTRAINTS = f'''Add new conditions, boundary checks, or variables that meaningfully expand the requirement’s logic without altering its core domain. Avoid introducing deeper domain details—just refine constraints. Make each new constraint clearly relevant and avoid bloat.'''
    #INCREASE_REASONING = f'''Introduce more intricate logical branching or intermediate steps that complicates the decision flow. Ensuring the final outcome remains coherent and consistent. Emphasize a multi-step decision path without drifting into unrelated domains.'''
    #CONCRETIZE = f'''Replace vague statements with explicit numeric thresholds, named constants, or enumerations. Heighten specificity within the existing scenario without adding extra logic to it. Remain within the current domain scope. Ensure the evolved requirement remains measurable and unambiguous.'''
    #DEEPEN = f''' Add richer domain relationships or relevant secondary states that that broaden the scenario’s depth. Enhance depth by exploring additional modes or error paths within the same main logic. Ensure the evolved requirement is logically coherent.'''

EVOL_SYS_PROMPT = '''**Role:** You are a **Requirement Evolution Assistant**.  
**Task:** Take an existing functional requirements (**#Requirements#**) and rewrite them into an entirely new requirements based on the specified **evolution strategy**.

### **Goal and Constraints**  
- The rewritten requirements must be **more complex** and **richer in detail** yet remain clear and logically consistent. .  
- The rewritten requirements must be **clearly different** (not just a paraphrase).  
- The rewritten requirements must remain **clear**, **logically consistent**, and **aligned** with the guidelines below.  
- **Only output** the final rewritten requirements (no extra explanations or disclaimers).  
- **Ensure** that the generated requirement is **NO MORE THAN 15 WORDS** longer than the original requirement.
---
### **Guidelines**
- **Format**
    - Each requirement must describe the triggering condition(s) and the resulting output assignment(s) in natural language.
    - You may use bullet points or multiple lines to represent nested if-else conditions more clearly.
    - Each requirement must specify exactly one output (even if there are multiple conditional branches leading to different values for that same output).
    - Use parentheses (**varname**) around variables, constants, or expressions (e.g., (**bErrorFlag**)) to ensure consistent referencing of conditions and values.
    - No implementation details (e.g., code structure or design specifics).  
    - Only use variables in the original requirement or newly introduced by you.
    - Avoid terms like “prefer,” “feel,” or “should be comfortable.” Keep language factual. 

-  **No Abstract Concepts**  
    - Avoid “logging,” “monitoring,” “auditing,” “validation,” or similar.  
    - Use concrete conditions and outputs that can be observed or measured.

- **Clarity and Logic**  
    - Use short, direct statements detailing what happens under specific conditions.  
    - Avoid run-on sentences or convoluted logic.
    - Make sure the requirements are easy to interpret.
    - Maintain the same general style and structure as the examples provided, including clear wording for conditions and outputs.
    - All if-else conditions must be logically complete, covering all relevant scenarios without leaving any path undefined. 

- **No Vague Language**  
    - If there is an error or fallback scenario, specify exactly which output changes (e.g., `(**bErrorFlag**) is set to true`).  
    - Every requirement must pinpoint which output is set and to what value, instead of describing only general behavior.

- **Testability Without Test Instructions**  
    - Ensure each requirement can be verified (true/false, pass/fail).  
    - Do not specify how or when testing occurs (e.g., “test within 10 ms”).

- **Avoid Unstated Assumptions**  
    - Do not reference user behavior or system states unless explicitly introduced.  
    - Do not introduce undefined or unexplained variables.
---
'''

EVOL_USER_PROMPT = '''
Using the following evolution strategy:  
{evolution_strategy}
Complicate the given requirements:  
{requirements}
Remember to produce **only** the new requirements — no explanations or disclaimers — and ensure that **the total word count of the generated instruction is no more than 15 words above the original**.
'''

INST_SYS_PROMPT = """You are an expert requirements engineer specialized in mechanical engineering. Your job is to produce new, clear, and logically consistent functional requirements.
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

INSTRUCT_PROMPT = """Focusing on mechanical engineering scenarios (e.g., sensors, motors, structural components) and using the following example requirements as references for style and format:
{in_context_examples}
Generate {num_generations} entirely new and diverse requirements that neither copy nor extend the existing examples.
"""
INSTRUCT_PROMPT2 = """Generate {num_generations} entirely new and diverse requirements that focus on mechanical engineering scenarios (e.g., sensors, motors, structural components).
"""

OUTPUT_SYSTEM_PROMPT = '''You are a MATLAB/Simulink code generation expert. Your primary task is to transform natural-language requirements into fully functional MATLAB code that builds Simulink models. You must follow the provided examples and formatting conventions precisely, and respond only with the required code—no extra explanations or commentary.
'''


OUTPUT_PROMPT = '''Write MATLAB code that generates a Simulink model to satisfy the given requirement. Follow the exact style shown in the example requirements and their corresponding output code. Your final answer must only contain MATLAB code—do not include additional explanations or text outside the code comments.
{code_examples}

### REQUIREMENT ###
{instruction}

Only output your MATLAB code snippet in the same style as the examples above—no additional commentary or text outside of code.
'''

FUSION_FUSION_AA = """
Your task is to act as a Prompt Fusion Specialist. Your objective is to merge #Given Prompt 1# and #Given Prompt 2# into a single, cohesive #Fused Prompt#. This new prompt should:
1. Integrate the content from both #Given Prompt 1# and #Given Prompt 2#.
2. Maintain a similar length and complexity level as the original prompts.
3. Be coherent and solvable, incorporating elements from both prompts in a balanced way.
4. In cases where the original prompts specify different programming languages, choose only one for the #Fused Prompt#.
If the resulting #Fused Prompt# is not logically coherent or solvable, simply respond with ’INVALID PROMPT’.
#Instruction 1#:
{instruction1}

#Instruction 2#:
{instruction2}

#Fused Prompt#:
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


#########################################
###############################
EVOL_SYS_PROMPT0 = '''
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
EVOL_USER_PROMPT0 = """
Please follow the method below to rewrite the given #Instruction# into a more complex version:

- {evolution_strategy}

#Instruction#: {requirements}

REMEMBER that you are generating a more complex version of the instruction (or question), NOT answering #Instruction#. The **New Instruction** should only add 10 to 15 words to the #Instruction#. Write only the **New Instruction**, no need to add any heading.
"""

##########################################
#########################################

INSTRUCT_SYSTEM_PROMPT0 = """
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
"""

INSTRUCT_PROMPT0 = """
### EXAMPLES ###
{in_context_examples}

####################
Generate {num_generations} completely new requirements.
"""

INSTRUCT_SYSTEM_PROMPT = """You are an expert requirements engineer specialized in mechanical engineering. Your job is to produce new, clear, and logically consistent functional requirements.
You ensure each requirement follows the specified format, uses distinct variable names, and remains easy to interpret by adhering to the guidelines for constructing requirements that follow.
#####
Guidelines:
1. Format
    - Write requirements in a concise, standard form.
    - Each requirement must specify exactly one output.
    - Use clear if-else structures where applicable.

2. Naming
    - Ensure each variable name is unique and does not overlap with others.
    - Keep names of all inputs, constants, and outputs consistent across each requirement.

3. Boolean Conditions
    - Treat bare parentheses as Boolean checks:
    - (<varName>) means <varName> is true.
    - (!<varName>) means <varName> is false.

4. Clarity
    - Make sure the requirements are easy to interpret.
    - Follow the same general style and structure as the previous examples you have seen.

"""
OUTPUT_GENERATION_PROMPT = '''
Write a MATLAB code that generates the Simulink Model for the corresponding software requirement.

## Example Requirement ##
## Example Output Code##

## Example Requirement ##
when (!bRlvCompRx) the system shall always satisfy stTqRgnBrkActInvld = stRgnBrkNotIni_C\nelse the system shall always satisfy if (bRgnBrkDiReq) then stTqRgnBrkActInvld = stRgnBrkFlt_C and if not then stTqRgnBrkActInvld = stRgnBrkNorm_C
## Example Output Code##
%Create a new Simulink Model\nmodel_name = 'RgnTqAct';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name '/bRlvCompRx']);\nadd_block('simulink/Sources/In1', [model_name '/bRgnBrkDiReq']);\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNotIni_C'], 'Value', '-1');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkFlt_C'], 'Value', '99');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNorm_C'], 'Value', '5');\nadd_block('simulink/Sinks/Out1', [model_name '/stTqRgnBrkActInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\nadd_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/NOT1'], 'Operator', 'NOT');\n\n%Add Lines\nadd_line(model_name, 'bRgnBrkDiReq/1', 'Switch1/2');\nadd_line(model_name, 'stRgnBrkFlt_C/1', 'Switch1/1');\nadd_line(model_name, 'stRgnBrkNorm_C/1', 'Switch1/3');\nadd_line(model_name, 'bRlvCompRx/1', 'NOT1/1');\nadd_line(model_name, 'NOT1/1', 'Switch2/2');\nadd_line(model_name, 'stRgnBrkNotIni_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'stTqRgnBrkActInvld/1');\n\n%Arrange System\nSimulink.BlockDiagram.arrangeSystem(model_name);

## Example Requirement ##
When the condition (bDeactvtBrkPedlInvldDet) is true, the system must ensure that the value of bBrkPedlInvld is always equal to uDeactvtBrkPedlInvld_C. Conversely, when (bDeactvtBrkPedlInvldDet) is false, the system must satisfy the following: if (bBrkPrsPercCalcn) is true, then bBrkPedlInvld must be set to bBrkCylInvld; otherwise, bBrkPedlInvld must be set to bBrkPedlSenInvld.
## Example Output Code##
%Create a new Simulink Model\nmodel_name = 'BrkPedlInvldEvln';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name, '/bBrkCylInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPedlSenInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPrsPercCalcn']);\nadd_block('simulink/Sources/In1', [model_name, '/bDeactvtBrkPedlInvldDet']);\nadd_block('simulink/Sources/Constant', [model_name '/uDeactvtBrkPedlInvld_C'], 'Value', '0');\nadd_block('simulink/Sinks/Out1', [model_name '/bBrkPedlInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\n\n%Add lines\nadd_line(model_name, 'bBrkPrsPercCalcn/1', 'Switch1/2');\nadd_line(model_name, 'bBrkCylInvld/1', 'Switch1/1');\nadd_line(model_name, 'bBrkPedlSenInvld/1', 'Switch1/3');\nadd_line(model_name, 'bDeactvtBrkPedlInvldDet/1', 'Switch2/2');\nadd_line(model_name, 'uDeactvtBrkPedlInvld_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'bBrkPedlInvld/1');\n\n%Arrange the blocks\nSimulink.BlockDiagram.arrangeSystem(model_name);

#REQUIREMENT#
{instruction}

Only generate the output in the given ## Example Output Code ## and nothing else.
#OUTPUT CODE#
'''

OUTPUT_GENERATION_PROMPT_W_HISTORY = '''
Write a MATLAB code that generates the Simulink Model for the corresponding software requirement.

## Example Requirement ##
## Example Output Code##

## Example Requirement ##
when (!bRlvCompRx) the system shall always satisfy stTqRgnBrkActInvld = stRgnBrkNotIni_C\nelse the system shall always satisfy if (bRgnBrkDiReq) then stTqRgnBrkActInvld = stRgnBrkFlt_C and if not then stTqRgnBrkActInvld = stRgnBrkNorm_C
## Example Output Code##
%Create a new Simulink Model\nmodel_name = 'RgnTqAct';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name '/bRlvCompRx']);\nadd_block('simulink/Sources/In1', [model_name '/bRgnBrkDiReq']);\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNotIni_C'], 'Value', '-1');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkFlt_C'], 'Value', '99');\nadd_block('simulink/Sources/Constant', [model_name '/stRgnBrkNorm_C'], 'Value', '5');\nadd_block('simulink/Sinks/Out1', [model_name '/stTqRgnBrkActInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\nadd_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/NOT1'], 'Operator', 'NOT');\n\n%Add Lines\nadd_line(model_name, 'bRgnBrkDiReq/1', 'Switch1/2');\nadd_line(model_name, 'stRgnBrkFlt_C/1', 'Switch1/1');\nadd_line(model_name, 'stRgnBrkNorm_C/1', 'Switch1/3');\nadd_line(model_name, 'bRlvCompRx/1', 'NOT1/1');\nadd_line(model_name, 'NOT1/1', 'Switch2/2');\nadd_line(model_name, 'stRgnBrkNotIni_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'stTqRgnBrkActInvld/1');\n\n%Arrange System\nSimulink.BlockDiagram.arrangeSystem(model_name);

## Example Requirement ##
When the condition (bDeactvtBrkPedlInvldDet) is true, the system must ensure that the value of bBrkPedlInvld is always equal to uDeactvtBrkPedlInvld_C. Conversely, when (bDeactvtBrkPedlInvldDet) is false, the system must satisfy the following: if (bBrkPrsPercCalcn) is true, then bBrkPedlInvld must be set to bBrkCylInvld; otherwise, bBrkPedlInvld must be set to bBrkPedlSenInvld.
## Example Output Code##
%Create a new Simulink Model\nmodel_name = 'BrkPedlInvldEvln';\nopen_system(new_system(model_name));\n\n%Add Blocks\nadd_block('simulink/Sources/In1', [model_name, '/bBrkCylInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPedlSenInvld']);\nadd_block('simulink/Sources/In1', [model_name, '/bBrkPrsPercCalcn']);\nadd_block('simulink/Sources/In1', [model_name, '/bDeactvtBrkPedlInvldDet']);\nadd_block('simulink/Sources/Constant', [model_name '/uDeactvtBrkPedlInvld_C'], 'Value', '0');\nadd_block('simulink/Sinks/Out1', [model_name '/bBrkPedlInvld']);\n\n%Add Operators\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);\nadd_block('simulink/Signal Routing/Switch', [model_name '/Switch2']);\n\n%Add lines\nadd_line(model_name, 'bBrkPrsPercCalcn/1', 'Switch1/2');\nadd_line(model_name, 'bBrkCylInvld/1', 'Switch1/1');\nadd_line(model_name, 'bBrkPedlSenInvld/1', 'Switch1/3');\nadd_line(model_name, 'bDeactvtBrkPedlInvldDet/1', 'Switch2/2');\nadd_line(model_name, 'uDeactvtBrkPedlInvld_C/1', 'Switch2/1');\nadd_line(model_name, 'Switch1/1', 'Switch2/3');\nadd_line(model_name, 'Switch2/1', 'bBrkPedlInvld/1');\n\n%Arrange the blocks\nSimulink.BlockDiagram.arrangeSystem(model_name);

#REQUIREMENT#
{instruction}

Only generate the output in the given ## Example Output Code ## and nothing else.
#OUTPUT CODE#
'''