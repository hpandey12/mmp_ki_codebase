%{
#### Instruction ####
the system shall always satisfy if ((vRotBelt)-(vRotBeltThd_C))<=(vMaxBelt) then (stBeltSpeedNormal)
%}
% Create a new Simulink Model
model_name = 'BeltSpeedControl';
open_system(new_system(model_name));

% Add Blocks
add_block('simulink/Sources/In1', [model_name '/vRotBelt']);
add_block('simulink/Sources/Constant', [model_name '/vRotBeltThd_C'], 'Value', '0');
add_block('simulink/Sources/Constant', [model_name '/vMaxBelt'], 'Value', '100'); % Example value for vMaxBelt
add_block('simulink/Sinks/Out1', [model_name '/stBeltSpeedNormal']);

% Add Operators
add_block('simulink/Math Operations/Subtract', [model_name '/Subtract']);
add_block('simulink/Logic and Bit Operations/Relational Operator', [model_name '/RelationalOperator']);

% Add Lines
add_line(model_name, 'vRotBelt/1', 'Subtract/1');
add_line(model_name, 'vRotBeltThd_C/1', 'Subtract/2');
add_line(model_name, 'Subtract/1', 'RelationalOperator/1');
add_line(model_name, 'vMaxBelt/1', 'RelationalOperator/2');
add_line(model_name, 'RelationalOperator/1', 'stBeltSpeedNormal/1');

% Arrange System
Simulink.BlockDiagram.arrangeSystem