from enum import Enum

class Mutation(Enum):
    ADD_CONSTRAINTS = f"""Please add one more constraints/requirements into #Instruction#, and create a **New Instruction**"""
    INCREASE_REASONING = f"""Rewrite #Given Prompt# to make it slightly more complicated, and create a **New Instruction**"""
    CONCRETIZE =  f"""Make #Instruction# slightly more concrete, and create a **New Instruction**"""
    DEEPEN = f"""If #Instructiont# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased to create a **New Instruction**"""
    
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

OUTPUT_GENERATION_PROMPT = '''
Write a MATLAB code that generates the Simulink Model for the corresponding software requirement.

## Example Requirement ##
the system shall always ensure if ((((stDoorOpen)==(stDoorClosed_C))&((stWindowOpen)==(stWindowClosed_C)))|(((stDoorOpen)==(stDoorLocked_C))&((stWindowOpen)==(stWindowLocked_C)))) then (bLockEngaged) else (!bLockEngaged)
## Example Output Code##
% Create a new Simulink Model\nmodelName = 'LockSystemModel';\nopen_system(new_system(modelName));\n\n% Add blocks to the model\nadd_block('built-in/Constant', [modelName '/stDoorOpen'], 'Value', '0');\nadd_block('built-in/Constant', [modelName '/stWindowOpen'], 'Value', '0');\nadd_block('built-in/Constant', [modelName '/stDoorClosed_C'], 'Value', '1');\nadd_block('built-in/Constant', [modelName '/stWindowClosed_C'], 'Value', '1');\nadd_block('built-in/Constant', [modelName '/stDoorLocked_C'], 'Value', '2');\nadd_block('built-in/Constant', [modelName '/stWindowLocked_C'], 'Value', '2');\n\n% Add a logical block to evaluate the conditions\nadd_block('built-in/LogicalOperator', [modelName '/LogicalOperator'], 'Operator', 'Or');\n\n% Add blocks to represent the conditions\nadd_block('built-in/RelationalOperator', [modelName '/CheckDoorClosed'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckWindowClosed'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckDoorLocked'], 'Operator', '==');\nadd_block('built-in/RelationalOperator', [modelName '/CheckWindowLocked'], 'Operator', '==');\n\n% Connect blocks for the first part of the condition\nadd_line(modelName, 'stDoorOpen/1', 'CheckDoorClosed/1'); % stDoorOpen == stDoorClosed_C\nadd_line(modelName, 'stDoorClosed_C/1', 'CheckDoorClosed/2');\nadd_line(modelName, 'stWindowOpen/1', 'CheckWindowClosed/1'); % stWindowOpen == stWindowClosed_C\nadd_line(modelName, 'stWindowClosed_C/1', 'CheckWindowClosed/2');\n\n% Create second logical operation for locked conditions\nadd_line(modelName, 'stDoorOpen/1', 'CheckDoorLocked/1'); % stDoorOpen == stDoorLocked_C\nadd_line(modelName, 'stDoorLocked_C/1', 'CheckDoorLocked/2');\nadd_line(modelName, 'stWindowOpen/1', 'CheckWindowLocked/1'); % stWindowOpen == stWindowLocked_C\nadd_line(modelName, 'stWindowLocked_C/1', 'CheckWindowLocked/2');\n\n% Connect from conditions to the logical operator\nadd_line(modelName, 'CheckDoorClosed/1', 'LogicalOperator/1'); % First condition\nadd_line(modelName, 'CheckWindowClosed/1', 'LogicalOperator/1'); % Second condition\nadd_line(modelName, 'CheckDoorLocked/1', 'LogicalOperator/2'); % Third condition\nadd_line(modelName, 'CheckWindowLocked/1', 'LogicalOperator/2'); % Fourth condition\n\n% Add a NOT block to produce !bLockEngaged\nadd_block('built-in/LogicalOperator', [modelName '/NotBlock'], 'Operator', 'Not');\nadd_line(modelName, 'LogicalOperator/1', 'NotBlock/1');\n\n% Add a final logical operator to handle engagement signal\nadd_block('built-in/LogicalOperator', [modelName '/FinalLockEngagement'], 'Operator', 'Or');\nadd_line(modelName, 'LogicalOperator/1', 'FinalLockEngagement/1'); % bLockEngaged condition\nadd_line(modelName, 'NotBlock/1', 'FinalLockEngagement/2'); % !bLockEngaged condition\n\n% Add output block for bLockEngaged\nadd_block('built-in/Out1', [modelName '/bLockEngaged']);\nadd_line(modelName, 'FinalLockEngagement/1', 'bLockEngaged/1');\n\n% Save the model\nsave_system(modelName);\nclose_system(modelName);"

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