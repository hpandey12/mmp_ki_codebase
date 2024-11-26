%{
#### Instruction ####
if ((fLoadSensor1Sig < 50) & (fLoadSensor2Sig > 100)) then the system shall always satisfy (bLoadWarning = true) to indicate a critical load condition; otherwise, the system shall always satisfy (bLoadWarning = false) to indicate a normal operating state.
%}
% Create a new Simulink Model
model_name = 'LoadWarningSystem';
open_system(new_system(model_name));

% Add Blocks
add_block('simulink/Sources/In1', [model_name '/fLoadSensor1Sig']);
add_block('simulink/Sources/In1', [model_name '/fLoadSensor2Sig']);
add_block('simulink/Sources/Constant', [model_name '/True'], 'Value', '1');
add_block('simulink/Sources/Constant', [model_name '/False'], 'Value', '0');
add_block('simulink/Sinks/Out1', [model_name '/bLoadWarning']);

% Add Operators
add_block('simulink/Logic and Bit Operations/Logical Operator', [model_name '/AND1'], 'Operator', 'AND');
add_block('simulink/Signal Routing/Switch', [model_name '/Switch1']);

% Add lines for conditions
add_line(model_name, 'fLoadSensor1Sig/1', 'AND1/1');
add_line(model_name, 'fLoadSensor2Sig/1', 'AND1/2');
add_line(model_name, 'AND1/1', 'Switch1/1'); % True condition
add_line(model_name, 'False/1', 'Switch1/2'); % False condition
add_line(model_name, 'Switch1/1', 'bLoadWarning/1');

% Add lines for setting the switch conditions
add_line(model_name, 'True/1', 'Switch1/3'); % True condition output

% Arrange the blocks
Simulink.BlockDiagram.arrangeSystem