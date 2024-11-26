%{
#### Instruction ####
the system shall always satisfy if ((pHydrPressure)-(pHydrThd_C))>=(pHydrMinPress) then (stHydrPressureOk)
%}
% Create a new Simulink Model
model_name = 'HydraulicPressureCheck';
open_system(new_system(model_name));

% Add Blocks
add_block('simulink/Sources/In1', [model_name '/pHydrPressure']);
add_block('simulink/Sources/Constant', [model_name '/pHydrThd_C'], 'Value', '10'); % Example threshold value
add_block('simulink/Sources/In1', [model_name '/pHydrMinPress']);
add_block('simulink/Sinks/Out1', [model_name '/stHydrPressureOk']);

% Add Operators
add_block('simulink/Logic and Bit Operations/Relational Operator', [model_name '/RelationalOperator'], 'Operator', '>=');

% Add Lines
add_line(model_name, 'pHydrPressure/1', 'RelationalOperator/1');
add_line(model_name, 'pHydrThd_C/1', 'RelationalOperator/2');
add_line(model_name, 'pHydrMinPress/1', 'RelationalOperator/2');
add_line(model_name, 'RelationalOperator/1', 'stHydrPressureOk/1');

% Arrange the blocks
Simulink.BlockDiagram.arrangeSystem