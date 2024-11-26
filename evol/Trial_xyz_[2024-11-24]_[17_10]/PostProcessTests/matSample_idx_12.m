%{
#### Instruction ####
if (bEngStartEna_C) the system shall always satisfy if ((stEngMode)==(stEngModeNorm_C)) then stEngStart = stEngMode
else the system shall always satisfy stEngStart = stEngModeDef_C
%}
% Create a new Simulink Model
model_name = 'EngStartControl';
open_system(new_system(model_name));

% Add Blocks
add_block('simulink/Sources/In1', [model_name '/stEngMode']);
add_block('simulink/Sources/Constant', [model_name '/stEngModeNorm_C'], 'Value', '1');
add_block('simulink/Sources/Constant', [model_name '/stEngModeDef_C'], 'Value', '0');
add_block('simulink/Sources/In1', [model_name '/bEngStartEna_C']);
add_block('simulink/Sinks/Out1', [model_name '/stEngStart']);

% Add Operators
add_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);
add_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/AND1'], 'Operator', 'AND');

% Add Lines
add_line(model_name, 'bEngStartEna_C/1', 'Switch1/2');
add_line(model_name, 'stEngModeNorm_C/1', 'AND1/2');
add_line(model_name, 'stEngMode/1', 'AND1/1');
add_line(model_name, 'Switch1/1', 'stEngStart/1');
add_line(model_name, 'AND1/1', 'Switch1/1');

% Arrange the blocks
Simulink.BlockDiagram.arrangeSystem